"""The language-model code. Needs PyTorch (skipped without it); the tokenizer tests also need `tokenizers`."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
try:
    import tokenizers  # noqa: F401
    HAVE_TOK = True
except ImportError:
    HAVE_TOK = False

from tinymoe.lm.config import PRESETS, ModelConfig, param_count


class ConfigTests(unittest.TestCase):
    def test_48m_preset_is_about_48_million(self):
        n = param_count(PRESETS["48m"])
        self.assertTrue(47_000_000 < n < 49_000_000, n)

    def test_bad_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_heads=3)
        with self.assertRaises(ValueError):
            ModelConfig(d_model=90, n_heads=2)   # head size 45 is odd


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class ModelTests(unittest.TestCase):
    def setUp(self):
        from tinymoe.lm.model import GPT
        self.cfg = PRESETS["tiny"]
        torch.manual_seed(0)
        self.m = GPT(self.cfg)

    def test_param_count_matches_formula_for_every_preset(self):
        from tinymoe.lm.model import GPT
        for name in ("tiny", "12m", "24m"):
            c = PRESETS[name]
            self.assertEqual(GPT(c).n_params(), param_count(c), name)

    def test_forward_shapes_and_loss_at_init_is_near_log_vocab(self):
        import math
        x = torch.randint(0, self.cfg.vocab, (3, 20))
        y = torch.randint(0, self.cfg.vocab, (3, 20))   # unrelated targets (tied embeddings can "see" their own input)
        logits, loss = self.m(x, y)
        self.assertEqual(tuple(logits.shape), (3, 20, self.cfg.vocab))
        self.assertAlmostEqual(float(loss), math.log(self.cfg.vocab), delta=0.5)

    def test_causal_future_tokens_do_not_change_earlier_logits(self):
        self.m.eval()
        x = torch.randint(0, self.cfg.vocab, (1, 16))
        y = x.clone()
        y[0, 10:] = (y[0, 10:] + 1) % self.cfg.vocab
        a, _ = self.m(x)
        b, _ = self.m(y)
        self.assertTrue(torch.allclose(a[0, :10], b[0, :10], atol=1e-5))
        self.assertFalse(torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5))

    def test_rotary_scores_depend_only_on_relative_position(self):
        from tinymoe.lm.model import apply_rope, rope_tables
        cos, sin = rope_tables(8, 64, 10000.0)
        self.assertEqual(tuple(cos.shape), (64, 8))
        q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

        def score(pq, pk):
            qq = apply_rope(q.expand(1, 1, pq + 1, 8), cos, sin)[:, :, pq]
            kk = apply_rope(k.expand(1, 1, pk + 1, 8), cos, sin)[:, :, pk]
            return float((qq * kk).sum())
        self.assertAlmostEqual(score(5, 2), score(25, 22), places=4)
        self.assertNotAlmostEqual(score(5, 2), score(5, 4), places=3)

    def test_it_can_overfit_one_batch(self):
        x = torch.randint(0, self.cfg.vocab, (4, 32))
        opt = torch.optim.AdamW(self.m.parameters(), lr=3e-3)
        first = None
        for _ in range(60):
            _, loss = self.m(x[:, :-1], x[:, 1:])
            first = first if first is not None else float(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()
        self.assertLess(float(loss), first * 0.5)

    def test_greedy_generation_is_deterministic(self):
        self.m.eval()
        p = torch.randint(0, self.cfg.vocab, (1, 5))
        a = self.m.generate(p, 8)
        b = self.m.generate(p, 8)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape[1], 13)


@unittest.skipUnless(HAVE_TORCH and HAVE_TOK, "needs PyTorch and tokenizers")
class PipelineTests(unittest.TestCase):
    TEXT = "\n".join(f"Once upon a time there was a little dog called Max number {i}. He liked to run and play.\n<|endoftext|>"
                     for i in range(400))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "t.txt").write_text(self.TEXT, encoding="utf-8")
        (self.dir / "v.txt").write_text(self.TEXT[:4000] + "\n<|endoftext|>\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def prep(self):
        from tinymoe.lm import prepare
        prepare.main(["--text", str(self.dir / "t.txt"), "--val-text", str(self.dir / "v.txt"),
                      "--out", str(self.dir / "data"), "--vocab", "512", "--tok-mb", "1"])

    def test_tokenizer_round_trip_and_special_tokens(self):
        from tinymoe.lm.tokenizer import EOS, PAD, load_tokenizer
        self.prep()
        tok = load_tokenizer(self.dir / "data" / "tokenizer.json")
        self.assertEqual((tok.token_to_id(PAD), tok.token_to_id(EOS)), (0, 1))
        s = "Once upon a time, café Dutch: één kat."
        self.assertEqual(tok.decode(tok.encode(s).ids), s)

    def test_windows_are_stable_and_shifted_by_one(self):
        from tinymoe.lm.data import Windows
        self.prep()
        w = Windows(self.dir / "data" / "train.bin", 32)
        x, y = w.batch([3, 7])
        x2, _ = w.batch([3])
        self.assertTrue((x[0] == x2[0]).all())
        self.assertTrue((x[:, 1:] == y[:, :-1]).all())
        w.close()

    def test_train_runs_stops_at_the_deadline_and_resumes(self):
        from tinymoe.lm import train
        self.prep()
        common = ["--data", str(self.dir / "data" / "train.bin"), "--val", str(self.dir / "data" / "val.bin"),
                  "--preset", "tiny", "--device", "cpu", "--micro-batch", "4", "--tokens-per-step", "512",
                  "--budget-s", "12", "--ckpt-every-s", "2", "--reserve-s", "1", "--stop-margin-s", "3", "--process-limit-s", "100"]
        out = self.dir / "run"
        # first process: stops after 20 steps (as if it had been killed), so it is not finished
        self.assertEqual(train.main(common + ["--out", str(out), "--max-steps-this-run", "20"]), 0)
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["micro"] * plan["accum"] * 64, plan["plan"]["tokens_per_step"])
        rows1 = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        end1 = [r for r in rows1 if r.get("event") == "end"][-1]
        self.assertFalse(end1["finished"])
        self.assertFalse((out / "final_bf16.pt").exists())
        # second process, same command: resumes from the checkpoint and finishes the plan
        self.assertEqual(train.main(common + ["--out", str(out),]), 0)
        rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        starts = [r for r in rows if r.get("event") == "start"]
        self.assertEqual([s["resumed"] for s in starts], [0, 1])
        self.assertGreater(starts[1]["step"], 0)
        end = [r for r in rows if r.get("event") == "end"][-1]
        self.assertTrue(end["finished"])
        self.assertEqual(end["step"], plan["plan"]["steps"])
        self.assertTrue((out / "final_bf16.pt").exists())
        losses = [r["loss"] for r in rows if "loss" in r]
        self.assertLess(sum(losses[-5:]) / 5, sum(losses[:5]) / 5)
        self.assertTrue(any(r.get("event") == "eval" for r in rows))


if __name__ == "__main__":
    unittest.main()
