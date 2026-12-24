import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from evaluation import controls, release, signal
from evaluation.qaala import Settings
from hadith_tts.phones import SYMBOL_TO_ID
from synth import SOUNDS, TAIL_DRY, finished, spared

ROOT = Path(__file__).resolve().parent.parent
BEFORE_THE_GATE = "0.3.0"


def found(low, high, delta):
    return {"before": 1.0, "after": 1.0 + delta, "delta": delta, "low": low, "high": high, "n": 100}


class Version(unittest.TestCase):
    def test_the_version_has_a_release_decision(self):
        version = re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
        if version == BEFORE_THE_GATE:
            return
        path = ROOT / "results" / "evaluation" / f"release-{version}.json"
        self.assertTrue(path.exists(), f"no release decision for {version}: run `evaluate.py release`")
        made = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((made["version"], made["decision"], release.decide(made["rows"])), (version, "release", "release"))
        self.assertTrue(made["blind"])
        self.assertEqual(tuple(made["after"]["settings"][voice].get("tail_dry", 0.0) for voice in "01"), TAIL_DRY)
        for name in ("README.md", "MODEL_CARD.md"):
            self.assertIn(made["after"]["sha256"], (ROOT / name).read_text(encoding="utf-8"))


class Decision(unittest.TestCase):
    aim = {"voice": 1, "metric": "decay in speech dB/s", "by": 20}

    def test_a_promise_needs_the_size_and_a_sure_direction(self):
        for values, result in ((found(25, 45, 35), "pass"), (found(5, 15, 10), "fail"), (found(-5, 60, 30), "fail"), (found(-45, -25, -35), "fail"), (None, "no data")):
            with mock.patch.object(release.score, "paired", return_value=values):
                self.assertEqual(release.promised(self.aim, [], [])[1], result)

    def test_a_metric_where_less_is_better(self):
        with mock.patch.object(release.score, "paired", return_value=found(-0.02, -0.01, -0.015)):
            self.assertEqual(release.promised({"metric": "WER Whisper", "by": 0.01}, [], [])[1], "pass")

    def test_no_loss_alone_is_not_enough(self):
        gate, promise = {"group": "linguistic", "result": "pass"}, {"group": "promise", "result": "pass"}
        self.assertEqual(release.decide([gate, promise]), "release")
        for rows in ([], [gate], [gate, {**promise, "result": "fail"}], [{**gate, "result": "not clear"}, promise], [{**gate, "result": "no data"}, promise]):
            self.assertEqual(release.decide(rows), "no release")

    def test_a_blind_suite_is_for_one_version(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(release, "FOLDER", Path(folder)):
            (Path(folder) / "release-1.0.0.json").write_text(json.dumps({"version": "1.0.0", "blind": "release-2", "after": "a"}))
            plan = {"version": "1.0.0", "blind": "release-2", "after": "a"}
            release.unused(plan)
            release.unused({"version": "1.1.0", "blind": "release-3", "after": "b"})
            for other in ({"version": "1.1.0"}, {"after": "b"}, {"after": "b", "blind": "release-3"}):
                with self.assertRaises(ValueError):
                    release.unused({**plan, **other})

    def test_an_added_ending_is_not_a_lost_sound(self):
        row = {"phones": {"stops": 4, "finals": [[0, None, None, "i"], [0, None, None, "n"], [1, 9, "h", "a"], [2, 7, "h", None]]}}
        self.assertEqual([release.score.METRICS[name][2](row) for name in ("stop sounds lost or changed", "endings added at stops")], [(2.0, 4.0), (2.0, 4.0)])
        self.assertNotIn("stop sounds wrong", release.RULES["linguistic"])
        self.assertIn("stop sounds wrong", release.gates.RULES["linguistic"])

    def test_a_plan_with_no_promise_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            for better in ([], [{**self.aim, "by": 0}], [{**self.aim, "metric": "LUFS"}]):
                path.write_text(json.dumps({"better": better, "blind": "release-2"}))
                with self.assertRaises(ValueError):
                    release.read(path)


class Room(unittest.TestCase):
    def test_the_dry_tail_is_only_in_the_pauses(self):
        a, pause = SYMBOL_TO_ID["a"], SYMBOL_TO_ID[","]
        weight = spared([([a, pause, a], np.array([20, 20, 20]))], [2400], 10.0, SOUNDS)
        audio = (0.01 * np.random.default_rng(0).standard_normal(len(weight))).astype(np.float32)
        made, wet, dry = finished(audio, 44, (0, 0, 0), 1, None, weight), finished(audio, 44, (0, 0, 0), 1), finished(audio, 0, (0, 0, 0), 1)
        speech, silence = slice(5 * 256, 15 * 256), slice(25 * 256, 35 * 256)
        self.assertTrue(np.allclose(made[speech], dry[speech], atol=1e-7) and np.allclose(made[silence], wet[silence], atol=1e-7))
        self.assertFalse(np.allclose(wet[speech], dry[speech], atol=1e-5))
        self.assertTrue(np.array_equal(finished(audio, 0, (0, 0, 0), 1, None, weight), dry))

    def test_a_dry_tail_needs_a_tail(self):
        Settings(tail_dry=10.0).check()
        for change in ({"tail": 0.0, "tail_dry": 10.0}, {"tail_dry": 1.0}):
            with self.assertRaises(ValueError):
                Settings(**change).check()

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy is not here")
    def test_a_room_makes_the_fall_slower(self):
        pick = np.random.default_rng(0)
        bursts = np.concatenate([np.r_[pick.standard_normal(3600) * np.exp(-np.arange(3600) / 900), np.zeros(1200)] for _ in range(20)])
        values = [signal.decay(audio) for audio in (bursts, controls.in_room(bursts, 0.3, 10), controls.in_room(bursts, 0.8, 5))]
        self.assertTrue(values[0] > values[1] > values[2], values)


if __name__ == "__main__":
    unittest.main()
