"""diagnose.py of gpu-host's gpu-counters, and the JSON that the tools beside it give to agents."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools/gpu-counters"
sys.path.insert(0, str(TOOLS))

import cycles  # noqa: E402
import diagnose as d  # noqa: E402
import shader_stats  # noqa: E402
import tracing  # noqa: E402
import traffic  # noqa: E402
import waits  # noqa: E402
import wave_time as w  # noqa: E402

DRIVER = "RADV Mesa 26.3.3"
# The linear layer of docs/performance.md in radeon-780m: 208 registers and 37 KiB let the GPU hold 12 of its 64 groups.
CODE = {"driver": "ours", "shader": "linear+01", "constants": "", "subgroup size": "32", "VGPRs": "208"}
CODE |= {"LDS size": str(37 * 1024), "Hash": "4711", "Code size": "512"}
WHICH = {"submission": "1", "dispatch": "1", "shader": "linear+01", "x": "64", "y": "1", "z": "1"}
BYTES = {"GPU active cycles": "1.4e6", "Waves": "512", "VRAM read size (bytes)": "10e6"}
BYTES |= {"VRAM write size (bytes)": "2e6", "L0 cache hit ratio (%)": "nan", "L2 cache hit ratio (%)": "35"}


def waiting(loads, barrier=2400, other=2400, total=None):
    """24000 cycles of waves. Of the time for something else, 1200 is for an ALU result."""
    row = dict.fromkeys([*w.WAITS.values(), *w.BLOCKED.values()], 0)
    row |= {"GPU cycles": 1000, "Wave cycles": 24000, "Loads": 10, "Loads in flight": 2500, "Cannot issue": 0}
    row |= {"Waiting for loads": loads, "Waiting at a barrier": barrier, "Waiting for something else": other}
    row |= {"Waiting for an ALU result": 1200, "Waiting": loads + barrier + other if total is None else total}
    return {name: str(value) for name, value in row.items()}


class AgentJsonTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, file, rows):
        with file.open("w", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def capture(self, name, *counts, codes=(CODE,), driver=DRIVER, run=None, **which):
        folder = self.root / name
        folder.mkdir()
        self.write(folder / "counters.csv", [WHICH | which | one for one in counts])
        if codes:
            self.write(folder / "code.csv", list(codes))
            about = {"schema": "radeon_780m.run.v1", "run": f"counting-{name}", "driver": driver, "clock_mhz": 938}
            (folder / "run.json").write_text(json.dumps(about | (run or {})))
        return folder

    def run_tool(self, tool, *words):
        done = subprocess.run([sys.executable, TOOLS / tool, *map(str, words)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout, parse_constant=self.fail)  # nan is no JSON

    def test_two_captures_of_the_same_code_make_one_diagnosis(self):
        ordinary, waits = self.capture("bytes", BYTES), self.capture("waits", waiting(12000), waiting(14400))
        (one,) = self.run_tool("diagnose.py", ordinary, waits)
        wanted = {"schema": "radeon_780m.diagnosis.v1", "kernel": "4711-512", "wave": 32, "shader": "linear+01"}
        wanted |= {"groups": [64, 1, 1], "driver": DRIVER, "clock_mhz": 938}
        wanted |= {"runs": ["counting-bytes", "counting-waits"], "dispatches": {"waits": 2, "bytes": 1}}
        self.assertEqual({name: one[name] for name in wanted}, wanted)
        self.assertEqual([loss["cause"] for loss in one["loss"]], ["load", "barrier", "result"])
        load = one["loss"][0]
        self.assertEqual((load["measure"], load["value"], load["range"]), ("wave time", 0.55, [0.5, 0.6]))
        self.assertEqual((load["where"], load["evidence"]), ([], str(waits / "counters.csv")))
        self.assertTrue(any("5.0% of the wave time" in text for text in one["unknown"]), one["unknown"])
        self.assertTrue(any("where in the code" in text for text in one["unknown"]))
        rest = one["unattributed"]
        self.assertEqual((rest["measure"], rest["value"]), ("wave time", 0.3))
        self.assertEqual(rest["parts"], {"issue": 0.25, "other": 0.05})
        self.assertAlmostEqual(sum(loss["value"] for loss in one["loss"]) + rest["value"], 1, 5)
        room = {"groups_at_once": 12, "limited_by": "registers", "rounds": 6, "empty_places": 0.111111}
        self.assertEqual({name: one["capacity"][name] for name in room}, room)
        self.assertEqual(one["memory"]["read_bytes"], 10_000_000)
        self.assertAlmostEqual(one["memory"]["part_of_ordinary_run"], 12e6 / 85e9 / (1.4e6 / 2799e6), 5)

    def test_captures_of_different_code_or_driver_are_never_put_together(self):
        ordinary = self.capture("bytes", BYTES)
        others = {
            "the machine code was 4711-512 in one and 4712-512": {"codes": [CODE | {"Hash": "4712"}]},
            "the driver was RADV Mesa 26.3.3 in one and RADV Mesa 26.1.1": {"driver": "RADV Mesa 26.1.1"},
            "does not say its machine code and driver": {"codes": ()},
            "the wave size was 32 in one and 64": {"codes": [CODE | {"subgroup size": "64"}]},
            "the clock in MHz was 938 in one and 800": {"run": {"clock_mhz": 800}},
        }
        for number, (why, how) in enumerate(others.items()):
            with self.subTest(why):
                first, second = self.run_tool(
                    "diagnose.py", ordinary, self.capture(f"w{number}", waiting(12000), **how)
                )
                self.assertEqual((first["loss"], second["memory"], second["capacity"]), ([], None, None))
                self.assertTrue(first["memory"] and second["loss"])
                self.assertTrue(all(any(why in text for text in one["unknown"]) for one in (first, second)))

    def test_counters_that_disagree_give_no_cause(self):
        (one,) = self.run_tool("diagnose.py", self.capture("waits", waiting(4000, total=16800)))
        self.assertEqual((one["loss"], one["unattributed"]), ([], None))
        self.assertTrue(any("the counters disagree by" in text for text in one["unknown"]))

    def test_a_failed_run_or_one_that_did_not_count_is_refused(self):
        for number, (run, why) in enumerate(
            (({"exit_code": 1}, "ended with code 1"), ({"kind": "timing"}, "a timing run"))
        ):
            folder = self.capture(f"b{number}", BYTES, run=run)
            for tool in ([TOOLS / "diagnose.py", folder], [TOOLS / "summary.py", folder / "counters.csv", "--json"]):
                done = subprocess.run([sys.executable, *tool], capture_output=True, text=True)
                self.assertEqual((done.returncode, done.stdout), (1, ""))
                self.assertIn(why, done.stderr)

    def test_what_the_capture_warns_about_is_passed_on(self):
        (one,) = self.run_tool("diagnose.py", self.capture("bytes", BYTES, run={"warnings": ["3 more"]}))
        self.assertIn("3 more", one["warnings"])

    def test_a_name_that_stands_for_two_programs_has_no_kernel(self):
        codes = [CODE, CODE | {"subgroup size": "64", "Hash": "4712"}]
        (one,) = self.run_tool("diagnose.py", self.capture("bytes", BYTES, codes=codes))
        self.assertEqual((one["kernel"], one["wave"], one["capacity"]), (None, None, None))
        self.assertTrue(any("stands for 2 different programs" in text for text in one["unknown"]))

    def test_one_dispatch_can_be_chosen(self):
        folder = self.capture("bytes", BYTES)
        self.assertEqual(len(self.run_tool("diagnose.py", folder, "--shader", "linear+01", "--groups", 64, 1, 1)), 1)
        for words in (["--shader", "other"], ["--groups", "1", "1", "1"], [str(folder)]):
            with self.subTest(words):
                done = subprocess.run([sys.executable, TOOLS / "diagnose.py", folder, *words], capture_output=True)
                self.assertEqual(done.returncode, 1)

    def test_capacity_as_the_hardware_was_seen_to_have_it(self):
        def room(groups, waves, **code):
            found = d.capacity(CODE | {name.replace("_", " "): value for name, value in code.items()}, groups, waves)
            return found and (found["groups_at_once"], found["limited_by"], found["rounds"])

        self.assertEqual(room(16, 128), (12, "registers", 2))  # a trace of Llama 3.2 1B showed 12 of 16 at once
        self.assertEqual(room(4, 32), (12, "the number of workgroups", 1))
        self.assertEqual(room(100, 800, VGPRs="64", LDS_size="65536"), (12, "shared memory", 9))
        both = "16 waves on a SIMD and 32 workgroups in a WGP"
        self.assertEqual(room(1000, 2000, VGPRs="8", LDS_size="0"), (192, both, 6))
        self.assertEqual(room(1000, 1000, VGPRs="8", LDS_size="0"), (384, "16 waves on a SIMD", 3))
        self.assertEqual(room(1000, 1000, VGPRs="64", LDS_size="0"), (384, "registers and 16 waves on a SIMD", 3))
        code = CODE | {"subgroup size": "64", "VGPRs": "96", "LDS size": "0"}
        self.assertEqual(d.capacity(code, 1000, 1000)["waves_per_simd"], 5)
        self.assertIsNone(room(3, 128), "groups of different sizes")
        self.assertIsNone(room(0, 128), "the GPU decided how many groups")

    def test_summary_and_wave_time(self):
        one = self.run_tool("summary.py", self.capture("bytes", BYTES) / "counters.csv", "--json")
        self.assertEqual((one["schema"], one["driver"], one["missing"]), ("radeon_780m.summary.v1", DRIVER, []))
        (result,) = one["results"]
        self.assertEqual((result["kernel"], result["groups"], result["dispatches"]), ("4711-512", [64, 1, 1], 1))
        self.assertIsNone(result["counts"]["L0 cache hit ratio (%)"])
        self.assertAlmostEqual(one["capture_ms"], 1.4e6 / 938e3, 4)
        slow = self.run_tool(
            "summary.py", self.capture("slow", BYTES, run={"clock_mhz": 800}) / "counters.csv", "--json"
        )
        self.assertAlmostEqual(slow["capture_ms"], 1.4e6 / 800e3, 4)
        wrong = self.capture("wrong", waiting(4000, total=16800)) / "counters.csv"
        self.assertIsNone(self.run_tool("wave_time.py", wrong, "--json")["results"][0]["wave_time"])
        one = self.run_tool("wave_time.py", self.capture("waits", waiting(12000)) / "counters.csv", "--json")
        self.assertEqual(one["results"][0]["kernel"], "4711-512")
        self.assertAlmostEqual(sum(one["results"][0]["wave_time"].values()), 1, 5)
        self.assertEqual(set(one["results"][0]["wave_time"]), set(one["meaning"]) - {"measure"})

    def test_an_old_capture_says_what_it_does_not_know(self):
        one = self.run_tool("summary.py", self.capture("old", BYTES, codes=()) / "counters.csv", "--json")
        self.assertEqual((one["driver"], one["clock_mhz"], one["results"][0]["kernel"]), (None, None, None))
        self.assertEqual((len(one["missing"]), one["capture_ms"]), (2, None))
        old = self.capture("older", BYTES | {"LDS Instructions": "5"}, codes=())
        one = self.run_tool("summary.py", old / "counters.csv", "--json")
        self.assertTrue(any("LDS Instructions" in text for text in one["warnings"]))

    def test_tools_without_a_capture(self):
        row = CODE | {"Waves per SIMD": "4", "Instructions": "100", "Latency": "900"}
        one = shader_stats.for_agents({"ours": {"linear+01 wave32": row}}, real_gpu=False, problems=["x"])
        self.assertEqual(one["warnings"][-1], "x")
        self.assertEqual((one["results"][0]["kernel"], one["results"][0]["statistics"]["vgprs"]), ("4711-512", 208))
        one = cycles.for_agents(["a;", "b;"], [32, 64], [[1.0, 2.0], [3.0, 4.0]], 4, "")
        self.assertEqual([tuple(r.values()) for r in one["results"]][1:3], [("b;", 32, 2), ("a;", 64, 3)])
        one = traffic.for_agents({"read": 1e6, "written": 0.0}, 1398.0, 8, ["x"])
        self.assertEqual(one["results"], [{"read_bytes": 1_000_000, "written_bytes": 0}])
        self.assertIn("1398 MHz", one["warnings"][1])
        one = traffic.for_agents({"read": -1.0, "written": 0.0}, 2799.0, 8, ["x"])
        self.assertIn("are noise", one["warnings"][1])
        self.assertEqual(
            [waits.lanes_of(code) for code in ("s_mov_b32 exec_lo, 1", "s_mov_b64 exec, 1", "")], [32, 64, None]
        )

    def test_no_ordinary_run_inherits_a_trace(self):
        mine = {"MESA_VK_TRACE": "rgp", "RADV_RAW_COUNTERS": "x", "RADV_DEBUG": "info"}
        with mock.patch.dict(tracing.os.environ, mine):
            env = tracing.without_tracing()
        self.assertEqual([name for name in mine if name in env], ["RADV_DEBUG"])


if __name__ == "__main__":
    unittest.main()
