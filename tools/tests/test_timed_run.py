"""timed_run.py of gpu-host's gpu-counters, with a program that plays the layer and a GPU made of files."""

import contextlib
import csv
import fcntl
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gpu-counters"))

import timed_run as t

LAYER = """
echo "gpu-counters: driver: RADV Mesa 26.3.3" >&2
printf "%s\\n" "shader,constants,subgroup size,Hash,Code size" "ab,0=7,64,11,512" "ab,0=7,64,11,512" "cd,,32,12,64" \
  > "$GPU_COUNTERS_STATISTICS"
"""


class TimedRunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        gpu = self.root / "card0/device"
        (gpu / "hwmon/hwmon3").mkdir(parents=True)
        self.clock, self.level = gpu / "hwmon/hwmon3/freq1_input", gpu / "power_dpm_force_performance_level"
        self.busy = gpu / "gpu_busy_percent"
        self.clock.write_text("2799000000\n")
        self.busy.write_text("99\n")
        self.level.write_text("auto\n")
        change = mock.patch.multiple(t, GPU=str(self.root / "card*/device"), LOCK=self.root / "lock", SAMPLE=0.001)
        change.start()
        self.addCleanup(change.stop)

    def run_it(self, script, *options):
        words = ["timed_run.py", "--out", str(self.root / "out"), *options, "--", "sh", "-c", script]
        with (
            mock.patch.object(sys, "argv", words),
            contextlib.redirect_stdout(io.StringIO()) as self.out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return t.main()

    @property
    def about(self):
        return json.loads((self.root / "out/run.json").read_text())

    def test_the_timed_run_says_itself_which_code_it_ran(self):
        with mock.patch.dict(os.environ, {"MESA_VK_TRACE": "rgp", "RADV_PROFILE_PSTATE": "peak"}):
            code = self.run_it(f"{LAYER}\nenv >'{self.root}/env'\necho 1496 us\nsleep 0.1")
        self.assertEqual(code, 0)
        self.assertIn("1496 us", self.out.getvalue())
        self.assertIn("1496 us", (self.root / "out/program.log").read_text())
        with (self.root / "out/code.csv").open(newline="") as file:
            rows = [
                tuple(row[name] for name in ("driver", "shader", "Hash", "Code size")) for row in csv.DictReader(file)
            ]
        self.assertEqual(rows, [("ours", "ab", "11", "512"), ("ours", "cd", "12", "64")])
        wanted = {"schema": "radeon_780m.run.v1", "kind": "timing", "driver": "RADV Mesa 26.3.3", "clock_mhz": 2799}
        wanted |= {"clocks": "auto", "files": {"log": "program.log", "code": "code.csv"}, "warnings": []}
        self.assertEqual({name: self.about[name] for name in wanted}, wanted)
        env = (self.root / "env").read_text()
        self.assertNotIn("MESA_VK_TRACE", env, "it has frozen the host")
        self.assertNotIn("RADV_PROFILE_PSTATE", env)

    def test_the_clock_is_that_of_the_busy_gpu(self):
        samples = [(800.0, 0)] * 50 + [(2799.0, 99)] * 20
        self.assertEqual(t.clock_under_load(samples), {"clock_mhz": 2799, "clock_mhz_90_percent": [2799, 2799]})

    def test_an_unknown_clock_is_left_out(self):
        self.busy.write_text("3\n")
        self.run_it(f"{LAYER}\nsleep 0.05")
        self.assertNotIn("clock_mhz", self.about)
        self.assertIn("never busy", self.about["warnings"][0])

    def test_a_clock_that_changes_is_noticed(self):
        self.run_it(f"{LAYER}\nsleep 0.1; echo 1398000000 >'{self.clock}'; sleep 0.05")
        self.assertTrue(any("not steady" in warning for warning in self.about["warnings"]), self.about)

    def test_a_program_that_fails_or_makes_no_pipeline(self):
        self.assertEqual(self.run_it("sleep 0.05; exit 3"), 3)
        self.assertEqual((self.about["exit_code"], self.about["files"]), (3, {"log": "program.log"}))
        self.assertIn("failed with code 3", self.about["warnings"][0])
        self.assertEqual(len(self.about["warnings"]), 2)

    def test_does_not_start_with_forced_clocks_or_beside_others(self):
        self.level.write_text("profile_standard\n")
        with self.assertRaisesRegex(SystemExit, "forced to profile_standard"):
            self.run_it("true")
        self.level.write_text("auto\n")
        with (self.root / "lock").open("w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            with self.assertRaisesRegex(SystemExit, "another program"):
                self.run_it("true")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
