import tempfile
import unittest
from pathlib import Path

from support import tiny_model
from ultra_inference_optimization import ceiling, gguf


class GgufTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = Path(self.d.name) / "m.gguf"

    def tearDown(self):
        self.d.cleanup()

    def test_reads_header_and_hybrid_layers(self):
        tiny_model(self.path)
        g = gguf.read_gguf(str(self.path))
        self.assertEqual(g.arch, "tiny")
        self.assertEqual((g.n_layer, g.n_embd), (4, 64))
        self.assertEqual(g.head_counts, [8] * 4)
        self.assertEqual(g.kv_head_counts, [2] * 4)
        self.assertEqual(g.attention_layers, [1, 3])
        self.assertEqual(g.head_dims, (8, 8))
        self.assertEqual(g.file_size, self.path.stat().st_size)
        by = {t.name: t.nbytes for t in g.tensors}
        self.assertEqual(by["token_embd.weight"], 1024)
        self.assertEqual(by["blk.1.attn_k.weight"], 128)
        self.assertEqual(g.metadata["tokenizer.ggml.tokens"], ["a", "b"])

    def test_non_hybrid_all_layers(self):
        tiny_model(self.path, hybrid=False)
        self.assertEqual(gguf.read_gguf(str(self.path)).attention_layers, [0, 1, 2, 3])

    def test_fused_qkv_linear_attention_with_ssm_state_keeps_no_kv(self):
        # Real hybrid layout: linear-attention layers carry a fused attn_qkv beside ssm_* state; only the full
        # attention layers keep KV. The first version counted every layer as KV (65 vs 17), a 3.8x KV error.
        from support import write_gguf
        F32 = 0
        meta = {"general.architecture": "hy", "hy.block_count": 4, "hy.embedding_length": 64, "hy.attention.head_count": 8,
                "hy.attention.head_count_kv": 2}
        tensors = []
        for i in range(4):
            if i % 2 == 0:
                tensors += [(f"blk.{i}.attn_qkv.weight", [64, 192], F32, 64), (f"blk.{i}.ssm_a", [16], F32, 64)]
            else:
                tensors += [(f"blk.{i}.attn_k.weight", [64, 16], F32, 64), (f"blk.{i}.attn_q.weight", [64, 64], F32, 64)]
        write_gguf(self.path, meta, tensors)
        self.assertEqual(gguf.read_gguf(str(self.path)).attention_layers, [1, 3])

    def test_recurrent_layers_flag_list_wins(self):
        from support import write_gguf
        meta = {"general.architecture": "hy", "hy.block_count": 4, "hy.embedding_length": 64, "hy.attention.head_count": 8,
                "hy.attention.recurrent_layers": [True, True, True, False]}
        write_gguf(self.path, meta, [(f"blk.{i}.attn_qkv.weight", [64, 192], 0, 64) for i in range(4)])
        self.assertEqual(gguf.read_gguf(str(self.path)).attention_layers, [3])

    def test_builtin_mtp_draft_is_counted_per_draft_step(self):
        from support import write_gguf
        meta = {"general.architecture": "hy", "hy.block_count": 2, "hy.embedding_length": 64, "hy.attention.head_count": 8}
        tensors = [("blk.0.attn_k.weight", [64, 16], 0, 1024), ("blk.1.attn_k.weight", [64, 16], 0, 1024),
                   ("blk.1.nextn.eh_proj.weight", [64, 64], 0, 512), ("output.weight", [64, 64], 0, 320)]
        write_gguf(self.path, meta, tensors)
        g = gguf.read_gguf(str(self.path))
        self.assertEqual(g.draft_layer_bytes, 1536)  # the whole nextn block (its attn_k plus the nextn projection)
        self.assertEqual(g.output_head_bytes, 320)
        w, _p, _n = ceiling.active_weight_bytes(g)
        self.assertEqual(g.attention_layers, [0])  # built-in draft block 1 is excluded from target attention layers
        self.assertEqual(w, 1024 + 320)  # entire draft block 1 is excluded from per-token target weights

    def test_bad_magic_and_truncated(self):
        self.path.write_bytes(b"NOPE" + b"\0" * 40)
        with self.assertRaises(Exception) as c:
            gguf.read_gguf(str(self.path))
        self.assertEqual(c.exception.cause, "gguf-bad-magic")
        tiny_model(self.path)
        self.path.write_bytes(self.path.read_bytes()[:60])
        with self.assertRaises(Exception) as c:
            gguf.read_gguf(str(self.path))
        self.assertEqual(c.exception.cause, "gguf-truncated")


class CeilingTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = Path(self.d.name) / "m.gguf"

    def tearDown(self):
        self.d.cleanup()

    def test_kv_and_decode_arithmetic(self):
        tiny_model(self.path)
        g = gguf.read_gguf(str(self.path))
        # 2 attention layers x 2 kv heads x (8+8) x 2 bytes
        self.assertEqual(ceiling.kv_bytes_per_token(g), 128)
        self.assertEqual(ceiling.kv_bytes_per_token(g, "q8_0"), 2 * 2 * 16 * 34 / 32)
        w, params, _ = ceiling.active_weight_bytes(g)
        # token_embd skipped (output.weight present): 1024 + 4*512 + 4*512 + 2*128
        self.assertEqual(w, 1024 + 2048 + 2048 + 256)
        c = ceiling.compute(g, 10.0, ctx=1000, cap_bytes=g.file_size + 128 * 1000 * 5.5)
        self.assertAlmostEqual(c["decodeTokS"]["weightsOnly"], 10e9 / w)
        self.assertAlmostEqual(c["decodeTokS"]["atCtx"], 10e9 / (w + 128 * 1000))
        self.assertEqual(c["maxSequencesUnderCap"], 5)
        self.assertEqual(c["kvBytesPerToken"], 128)
        self.assertIsNone(c["prefillTokS"])
        self.assertTrue(any("decode at ctx 1000" in a for a in c["arithmetic"]))

    def test_speculative_accepted_length(self):
        self.assertAlmostEqual(ceiling.accepted_length(0.5, 3), 1.875)
        self.assertEqual(ceiling.accepted_length(1.0, 4), 5.0)
        tiny_model(self.path)
        g = gguf.read_gguf(str(self.path))
        c = ceiling.compute(g, 10.0, ctx=0, draft_accept=0.5, draft_n=3)
        w = c["decodeTokS"]["bytesPerToken"]
        self.assertAlmostEqual(c["decodeTokS"]["speculative"], 10e9 / w * 1.875)

    def test_moe_reads_active_experts_only(self):
        tiny_model(self.path, moe=True)
        g = gguf.read_gguf(str(self.path))
        w, _p, notes = ceiling.active_weight_bytes(g)
        self.assertEqual(w, 1024 + 2048 + 2048 + 256 + 4096 * 2 / 8)
        self.assertTrue(notes)

    def test_prefill_with_tflops(self):
        tiny_model(self.path)
        g = gguf.read_gguf(str(self.path))
        c = ceiling.compute(g, 10.0, ctx=100, tflops=1.0)
        self.assertGreater(c["prefillTokS"], 0)



class ModernArchitectureCeilingTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = Path(self.d.name) / "m.gguf"
        self.draft_path = Path(self.d.name) / "d.gguf"

    def tearDown(self):
        self.d.cleanup()

    def test_draft_block_excluded_from_recurrent_flags_and_lookup_table_excluded(self):
        from support import write_gguf
        meta = {
            "general.architecture": "hy",
            "hy.block_count": 5,
            "hy.embedding_length": 64,
            "hy.attention.head_count": 8,
            "hy.attention.head_count_kv": 2,
            "hy.attention.recurrent_layers": [True, True, True, False, False],
            "hy.nextn_predict_layers": 1,
        }
        tensors = [
            ("blk.3.attn_k.weight", [64, 16], 0, 1024),
            ("blk.4.attn_k.weight", [64, 16], 0, 1024),
            ("blk.4.nextn.eh_proj.weight", [64, 64], 0, 512),
            ("per_layer_token_embd.weight", [1024, 64], 0, 65536),
            ("output.weight", [64, 64], 0, 320),
        ]
        write_gguf(self.path, meta, tensors)
        g = gguf.read_gguf(str(self.path))
        self.assertEqual(g.attention_layers, [3])
        w, _p, notes = ceiling.active_weight_bytes(g)
        self.assertEqual(w, 1024 + 320)
        self.assertTrue(any("lookup table" in n for n in notes))

    def test_asymmetric_kv_types_and_f8_e4m3(self):
        tiny_model(self.path)
        g = gguf.read_gguf(str(self.path))
        # 2 attention layers, 2 kv heads, key=8, val=8 -> 32 elems K + 32 elems V
        kv_f8 = ceiling.kv_bytes_per_token(g, "f8_e4m3")
        self.assertAlmostEqual(kv_f8, 2 * 2 * (8 + 8) * 1.0)
        kv_asym = ceiling.kv_bytes_per_token(g, "q8_0", "q4_0")
        self.assertAlmostEqual(kv_asym, 2 * 2 * (8 * (34 / 32) + 8 * (18 / 32)))

    def test_block_draft_speculative_uses_single_draft_pass(self):
        from support import write_gguf
        tiny_model(self.path)
        write_gguf(self.draft_path, {
            "general.architecture": "blkdraft",
            "blkdraft.block_count": 2,
            "blkdraft.embedding_length": 64,
            "blkdraft.attention.head_count": 4,
            "blkdraft.block_size": 8,
        }, [("blk.0.attn_q.weight", [64, 64], 0, 2048), ("output.weight", [64, 64], 0, 512)])
        g = gguf.read_gguf(str(self.path))
        d = gguf.read_gguf(str(self.draft_path))
        self.assertEqual(d.draft_block_size, 8)
        c_block = ceiling.compute(g, 100.0, ctx=16, draft_accept=0.6, draft_n=6, draft_gguf=d)
        c_serial = ceiling.compute(g, 100.0, ctx=16, draft_accept=0.6, draft_n=6, draft_gguf=d, draft_mode="serial")
        self.assertGreater(c_block["decodeTokS"]["speculative"], c_serial["decodeTokS"]["speculative"])
        self.assertTrue(any("1 block-draft pass" in a for a in c_block["arithmetic"]))


class RobustnessRegressionTests(unittest.TestCase):
    def test_decide_rejects_incomplete_prompt_coverage(self):
        from ultra_inference_optimization import experiment
        from ultra_inference_optimization.stats import Tagged
        ctrl = {"decode": Tagged([100.0, 100.0, 100.0, 100.0], tags=[(0, 0), (0, 1), (1, 0), (1, 1)])}
        cand = {"decode": Tagged([120.0, 120.0], tags=[(0, 0), (1, 0)])}  # dropped prompt 1!
        d = experiment.decide([ctrl, ctrl], cand, [("decode", True)])
        self.assertEqual(d["verdict"], "invalid")
        self.assertFalse(d["accept"])

    def test_needle_no_worse_rejects_failed_transport(self):
        from ultra_inference_optimization import gates
        base = {"passed": False, "score": 0.0, "trials": [{"ok": True, "exact": False}]}
        cand = {"passed": False, "score": 0.0, "trials": [{"ok": False, "exact": False, "error": "timeout"}]}
        self.assertFalse(gates.needle_no_worse(cand, base))

    def test_spec_off_drops_all_dependent_flags_and_block_size_caps_lengths(self):
        from support import write_gguf
        from ultra_inference_optimization.engines import llamacpp
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d) / "draft.gguf"
            write_gguf(dp, {
                "general.architecture": "blkdraft",
                "blkdraft.block_count": 2,
                "blkdraft.embedding_length": 64,
                "blkdraft.attention.head_count": 4,
                "blkdraft.block_size": 8,
            }, [("blk.0.attn_q.weight", [64, 64], 0, 2048)])
            baseline = [
                "--model-draft", str(dp), "--spec-type", "draft-block",
                "--spec-draft-n-max", "6", "--spec-busy-max", "2",
                "--spec-draft-backend-sampling", "-t", "6",
            ]
            help_text = "--spec-draft-n-max --spec-draft-p-min --spec-busy-max --spec-draft-backend-sampling --cache-ram --cache-idle-slots --no-cache-idle-slots --poll -t -tb -b -ub -fa -ctk -ctv -np --mlock"
            levers = {lv.name: lv for lv in llamacpp.catalog(help_text, baseline, {"perfCores": 6, "effCores": 4})}
            spec_lv = levers["speculative-draft-length"]
            lengths = [v.label for v in spec_lv.variants]
            self.assertIn("--spec-draft-n-max 7", lengths)
            self.assertNotIn("--spec-draft-n-max 8", lengths)
            self.assertNotIn("--spec-draft-n-max 16", lengths)
            off_v = next(v for v in spec_lv.variants if v.label == "speculation off")
            stripped = off_v.apply(baseline)
            self.assertEqual(stripped, ["-t", "6"])
            self.assertIn("speculative-busy-limit", levers)
            self.assertIn("cache-idle-slots", levers)
            self.assertIn("cpu-poll", levers)

    def test_decide_rejects_partial_round_coverage(self):
        from ultra_inference_optimization import experiment
        from ultra_inference_optimization.stats import Tagged
        ctrl = {"decode": Tagged([100.0, 100.0, 100.0, 100.0], tags=[(0, 0), (0, 1), (1, 0), (1, 1)])}
        cand = {"decode": Tagged([125.0, 125.0, 125.0], tags=[(0, 0), (0, 1), (1, 0)])}  # round 1 dropped prompt 1
        d = experiment.decide([ctrl, ctrl], cand, [("decode", True)])
        self.assertEqual(d["verdict"], "invalid")
        self.assertFalse(d["accept"])

    def test_needle_no_worse_rejects_zero_candidate_when_baseline_had_transport_failure(self):
        from ultra_inference_optimization import gates
        base = {"passed": False, "score": 0.0, "trials": [{"ok": False, "exact": False, "error": "timeout"}]}
        cand = {"passed": False, "score": 0.0, "trials": [{"ok": True, "exact": False}]}
        self.assertFalse(gates.needle_no_worse(cand, base))

    def test_kv_types_default_v_independently_to_f16(self):
        from ultra_inference_optimization.tune import Tuner
        self.assertEqual(Tuner._kv_types(["-ctk", "q8_0"]), ("q8_0", "f16"))
        self.assertEqual(Tuner._kv_types(["-ctk", "q8_0", "-ctv", "q4_0"]), ("q8_0", "q4_0"))

    def test_lookup_only_shard_ceiling_handles_spec_and_tflops_without_crash(self):
        from support import write_gguf
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shard2.gguf"
            write_gguf(p, {
                "general.architecture": "hy",
                "hy.block_count": 0,
                "hy.embedding_length": 64,
                "hy.attention.head_count": 0,
            }, [("per_layer_token_embd.weight", [1024, 64], 0, 65536)])
            g = gguf.read_gguf(str(p))
            c = ceiling.compute(g, 100.0, ctx=16, draft_accept=0.5, draft_n=4, tflops=10.0)
            self.assertIsNone(c["decodeTokS"]["speculative"])
            self.assertIsNone(c["prefillTokS"])

    def test_spec_off_strips_draft_hf_device_and_threads(self):
        from ultra_inference_optimization.engines import llamacpp
        baseline = [
            "--spec-draft-hf", "owner/draft", "--spec-draft-device", "GPU0",
            "--spec-draft-threads", "4", "--spec-draft-cpu-moe", "-t", "6",
        ]
        help_text = "--spec-draft-n-max -t -tb -b -ub -fa -ctk -ctv -np --mlock"
        levers = {lv.name: lv for lv in llamacpp.catalog(help_text, baseline, {"perfCores": 6, "effCores": 4})}
        off_v = next(v for v in levers["speculative-draft-length"].variants if v.label == "speculation off")
        self.assertEqual(off_v.apply(baseline), ["-t", "6"])


if __name__ == "__main__":
    unittest.main()
