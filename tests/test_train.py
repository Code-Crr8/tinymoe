import hashlib
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.train import timebox as T
from tinymoe.train.ckpt import CheckpointStore, config_hash
from tinymoe.train.loop import run_training
from tinymoe.train.shuffle import Permutation, ShuffledStream


class PlanTests(unittest.TestCase):
    def test_plan_steps_formula(self):
        p = T.plan_steps(100_000, 65_536, budget_s=3000, ckpt_every_s=300, ckpt_write_s=3.0)
        self.assertEqual(p.n_ckpts, 10)
        self.assertEqual(p.steps, math.floor(0.92 * 100_000 * (3000 - 30) / 65_536))
        self.assertEqual(p.tokens_total, p.steps * 65_536)

    def test_plan_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            T.plan_steps(0, 100)
        with self.assertRaises(ValueError):
            T.plan_steps(100, 100, margin=1.5)
        with self.assertRaises(ValueError):
            T.plan_steps(1, 10_000_000, budget_s=60, ckpt_every_s=30)

    def test_train_budget_shrinks_for_slow_startup(self):
        self.assertEqual(T.train_budget(startup_s=60), 3000)
        self.assertEqual(T.train_budget(startup_s=400), 3420 - 400 - 240)
        with self.assertRaises(ValueError):
            T.train_budget(startup_s=3300)

    def test_progress_uses_the_closer_limit(self):
        self.assertEqual(T.progress(100, 1000, 10, 3000), 0.1)
        self.assertEqual(T.progress(100, 1000, 1500, 3000), 0.5)


class LrTests(unittest.TestCase):
    def test_cosine_shape(self):
        peak = 1e-3
        self.assertEqual(T.lr_at(0.0, peak), 0.0)
        self.assertAlmostEqual(T.lr_at(0.02, peak), peak)
        self.assertAlmostEqual(T.lr_at(1.0, peak, min_ratio=0.1), 0.1 * peak)
        vals = [T.lr_at(i / 200, peak) for i in range(4, 201)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(vals, vals[1:])))

    def test_wsd_shape(self):
        peak = 1.0
        self.assertEqual(T.lr_at(0.5, peak, schedule="wsd"), 1.0)
        self.assertAlmostEqual(T.lr_at(1.0, peak, schedule="wsd", min_ratio=0.1), 0.1)
        self.assertLess(T.lr_at(0.9, peak, schedule="wsd"), 1.0)

    def test_unknown_schedule(self):
        with self.assertRaises(ValueError):
            T.lr_at(0.5, 1.0, schedule="nope")


class BudgetTests(unittest.TestCase):
    def test_elapsed_resume_and_checkpoint_due(self):
        t = [0.0]
        b = T.Budget(100, ckpt_every_s=30, clock=lambda: t[0], elapsed_s=40.0)
        b.start()
        self.assertEqual(b.elapsed(), 40.0)
        t[0] = 29
        self.assertFalse(b.checkpoint_due())
        t[0] = 30
        self.assertTrue(b.checkpoint_due())
        b.mark_checkpoint()
        self.assertFalse(b.checkpoint_due())
        t[0] = 60
        self.assertTrue(b.expired())


class ShuffleTests(unittest.TestCase):
    def test_bijection(self):
        for n in (1, 2, 3, 5, 100, 1000, 4097):
            perm = Permutation(n, seed=7)
            self.assertEqual(sorted(perm(i) for i in range(n)), list(range(n)), n)

    def test_deterministic_seeded_and_epoch_dependent(self):
        a = [ShuffledStream(500, 1).index(i) for i in range(500)]
        b = [ShuffledStream(500, 1).index(i) for i in range(500)]
        c = [ShuffledStream(500, 2).index(i) for i in range(500)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        s = ShuffledStream(500, 1)
        e2 = [s.index(500 + i) for i in range(500)]
        self.assertNotEqual(a, e2)
        self.assertEqual(sorted(e2), list(range(500)))

    def test_looks_shuffled(self):
        s = ShuffledStream(10_000, 3)
        first = [s.index(i) for i in range(1000)]
        self.assertAlmostEqual(sum(first) / 1000, 5000, delta=700)
        self.assertGreater(len(set(first)), 990)

    def test_out_of_range(self):
        with self.assertRaises(IndexError):
            Permutation(10, 0)(10)


class CkptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.store = CheckpointStore(self.tmp / "ckpt", keep=2)

    def write(self, step):
        d = self.store.begin(step)
        (d / "model.txt").write_text(f"m{step}")
        return self.store.commit(d, step, {"step": step})

    def test_latest_and_prune(self):
        self.assertIsNone(self.store.latest())
        for s in (10, 20, 30):
            self.write(s)
        self.assertEqual(self.store.latest().name, "step_00000030")
        self.assertEqual([p.name for p in self.store.complete()], ["step_00000020", "step_00000030"])
        self.assertEqual(self.store.load_state(self.store.latest())["step"], 30)

    def test_incomplete_checkpoints_are_ignored_and_cleaned(self):
        self.write(10)
        partial = self.store.begin(20)  # crash before commit
        (partial / "model.txt").write_text("half")
        fake = self.store.root / "step_00000099"  # looks final but has no marker
        fake.mkdir()
        self.assertEqual(self.store.latest().name, "step_00000010")
        self.store.prune()
        self.assertFalse(partial.exists())
        self.assertFalse(fake.exists())

    def test_recommit_same_step_overwrites(self):
        self.write(10)
        d = self.store.begin(10)
        (d / "model.txt").write_text("new")
        final = self.store.commit(d, 10, {"step": 10})
        self.assertEqual((final / "model.txt").read_text(), "new")

    def test_config_hash_is_stable_and_sensitive(self):
        self.assertEqual(config_hash({"a": 1, "b": 2}), config_hash({"b": 2, "a": 1}))
        self.assertNotEqual(config_hash({"a": 1}), config_hash({"a": 2}))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Sim:
    """Fake model: its 'weights' are a hash chain over every (lr, batch) it has seen,
    so any skipped, repeated or reordered step changes the final value."""

    def __init__(self, clock, step_s=0.5, ckpt_s=3.0, crash_at=None, crash_in_save_at=None):
        self.clock, self.step_s, self.ckpt_s = clock, step_s, ckpt_s
        self.crash_at, self.crash_in_save_at = crash_at, crash_in_save_at
        self.h = "0"
        self.batches: dict[int, list[int]] = {}
        self.lrs: dict[int, float] = {}
        self.saves = 0

    def train_step(self, step, lr, idx):
        if self.crash_at is not None and step == self.crash_at:
            self.crash_at = None
            raise RuntimeError("simulated crash")
        self.clock.t += self.step_s
        self.batches[step], self.lrs[step] = idx, lr
        self.h = hashlib.sha256(f"{self.h}|{lr!r}|{idx}".encode()).hexdigest()
        return 1.0 / (1 + step)

    def save_model(self, d):
        self.saves += 1
        (d / "model.txt").write_text(self.h)
        if self.crash_in_save_at is not None and self.saves == self.crash_in_save_at:
            self.crash_in_save_at = None
            raise RuntimeError("crash while writing a checkpoint")
        self.clock.t += self.ckpt_s

    def load_model(self, d):
        self.h = (d / "model.txt").read_text()


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.plan = T.plan_steps(2000, 1000, budget_s=600, ckpt_every_s=60, ckpt_write_s=3.0)

    def run_once(self, name, sim, clock, plan=None, **kw):
        return run_training(
            plan=plan or self.plan, store=CheckpointStore(self.tmp / name), cfg={"model": "toy"},
            train_step=sim.train_step, save_model=sim.save_model, load_model=sim.load_model,
            n_samples=5000, samples_per_step=8, peak_lr=1e-3, seed=11, clock=clock, **kw)

    def test_uninterrupted_run_finishes_inside_budget(self):
        clock = Clock()
        sim = Sim(clock)
        st = self.run_once("base", sim, clock)
        self.assertTrue(st["finished"])
        self.assertEqual(st["step"], self.plan.steps)
        self.assertEqual(st["position"], self.plan.steps * 8)
        self.assertLess(clock.t, 600)
        self.assertAlmostEqual(sim.lrs[self.plan.steps - 1], 0.1 * 1e-3, delta=2e-5)

    def test_crash_and_resume_is_identical_to_an_uninterrupted_run(self):
        c0 = Clock()
        base = Sim(c0)
        self.run_once("base", base, c0)

        c1 = Clock()
        sim = Sim(c1, crash_at=400)
        with self.assertRaises(RuntimeError):
            self.run_once("crash", sim, c1)
        st = self.run_once("crash", sim, c1)  # same dir: auto-resume
        self.assertEqual(st["resumed"], 1)
        self.assertEqual(sim.h, base.h)
        self.assertEqual(sim.batches, base.batches)
        self.assertEqual(sim.lrs, base.lrs)

    def test_crash_while_writing_a_checkpoint_falls_back_to_the_previous_one(self):
        c0 = Clock()
        base = Sim(c0)
        self.run_once("base", base, c0)
        c1 = Clock()
        sim = Sim(c1, crash_in_save_at=3)
        with self.assertRaises(RuntimeError):
            self.run_once("savecrash", sim, c1)
        store = CheckpointStore(self.tmp / "savecrash")
        self.assertEqual(len(store.complete()), 2)  # the half-written third is not valid
        self.run_once("savecrash", sim, c1)
        self.assertEqual(sim.h, base.h)

    def test_deadline_ends_the_run_and_the_lr_still_finishes_decaying(self):
        clock = Clock()
        sim = Sim(clock, step_s=0.8)  # slower than planned: 1048 steps would not fit
        st = self.run_once("slow", sim, clock)
        self.assertFalse(st["finished"])
        self.assertLess(st["step"], self.plan.steps)
        self.assertLess(clock.t, 600 + 0.8 + 3.0 + 1)
        self.assertLess(sim.lrs[st["step"] - 1], 0.12 * 1e-3)

    def test_hard_stop_beats_remaining_budget(self):
        clock = Clock()
        sim = Sim(clock)
        st = self.run_once("hard", sim, clock, hard_stop_at=100.0)
        self.assertFalse(st["finished"])
        self.assertLess(clock.t, 100 + 0.5 + 3.0 + 1)

    def test_log_has_start_steps_checkpoints_and_end(self):
        from tinymoe.train.logging import JsonlLog
        import json
        clock = Clock()
        sim = Sim(clock)
        log = JsonlLog(self.tmp / "logs" / "run.jsonl")
        self.run_once("logged", sim, clock, log=log)
        rows = [json.loads(l) for l in (self.tmp / "logs" / "run.jsonl").read_text().splitlines()]
        events = [r.get("event") for r in rows]
        self.assertEqual(events[0], "start")
        self.assertEqual(events[-1], "end")
        self.assertIn("checkpoint", events)
        self.assertEqual(rows[0]["plan"]["steps"], self.plan.steps)
        steps = [r for r in rows if "event" not in r]
        self.assertEqual(len(steps), self.plan.steps)
        self.assertTrue(all({"step", "lr", "loss", "progress", "elapsed_s", "t"} <= set(r) for r in steps))
        self.assertTrue(rows[-1]["finished"])

    def test_non_finite_loss_stops_the_run(self):
        clock = Clock()
        sim = Sim(clock)
        orig = sim.train_step
        sim.train_step = lambda step, lr, idx: float("nan") if step == 5 else orig(step, lr, idx)
        with self.assertRaises(FloatingPointError):
            self.run_once("nan", sim, clock)

    def test_resume_with_a_changed_config_is_refused(self):
        clock = Clock()
        sim = Sim(clock, crash_at=300)
        with self.assertRaises(RuntimeError):
            self.run_once("cfg", sim, clock)
        with self.assertRaises(RuntimeError) as cm:
            run_training(
                plan=self.plan, store=CheckpointStore(self.tmp / "cfg"), cfg={"model": "toy"},
                train_step=sim.train_step, save_model=sim.save_model, load_model=sim.load_model,
                n_samples=5000, samples_per_step=8, peak_lr=2e-3, seed=11, clock=clock)
        self.assertIn("different configuration", str(cm.exception))

    def test_data_positions_cover_the_stream_without_gaps_or_repeats(self):
        clock = Clock()
        sim = Sim(clock, crash_at=250)
        with self.assertRaises(RuntimeError):
            self.run_once("cover", sim, clock)
        self.run_once("cover", sim, clock)
        flat = [i for s in sorted(sim.batches) for i in sim.batches[s]]
        n_epoch = 5000
        first_epoch = flat[:n_epoch]
        self.assertEqual(len(set(first_epoch)), len(first_epoch))  # no repeats inside an epoch
        self.assertEqual(len(flat), self.plan.steps * 8)


if __name__ == "__main__":
    unittest.main()
