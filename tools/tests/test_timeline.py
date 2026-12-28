"""timeline.py of gpu-host's gpu-counters on a made-up timeline."""

import json
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "tools/gpu-counters/timeline.py"
sys.path.insert(0, str(TOOL.parent))

import timeline as t  # noqa: E402

SPIRV = b"some SPIR-V"
SHADER = {"x": 64, "y": 1, "z": 1, "spirv_crc32": ~zlib.crc32(SPIRV) & 0xFFFFFFFF, "spirv_size": len(SPIRV)}
OTHER = SHADER | {"y": 8, "spirv_crc32": 0xAB}


def event(edge, kind, us, **about):
    """As Mesa prints it: every number is text."""
    params = ", ".join(f'"{key}": "{value}"' for key, value in about.items())
    return f'{{\n"event": "radv_{edge}_{kind}",\n"time_ns": "{us * 1000:016}",\n"params": {{{params}}}\n}}\n'


def submission(begin, end, *spans):
    inside = [event("begin", "cmd_buffer", begin)]
    for kind, *times, about in spans:
        inside += [event("begin", kind, times[0], **about), event("end", kind, times[1])]
    return '{\n"batches": [\n{\n"events": [\n' + ",\n".join([*inside, event("end", "cmd_buffer", end)]) + "]\n}\n]\n}\n"


class TimelineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        frames = [
            submission(
                1000,
                1400,
                ("DispatchBase", 1000, 1300, SHADER),
                ("PipelineBarrier2", 1300, 1300, {}),
                ("DispatchBase", 1300, 1400, SHADER),
            ),
            submission(2000, 2100, ("DispatchBase", 2000, 2100, OTHER)),
        ]
        # No comma between the frames, more brackets than were opened, and the program was killed while it wrote.
        text = "[\n" + "".join(frames) + "]\n]\n" + event("begin", "cmd_buffer", 3000)
        (self.folder / "x-1-0.json").write_text(text)
        (self.folder / "matmul.spv").write_bytes(SPIRV)

    def run_it(self, *more):
        done = subprocess.run([sys.executable, TOOL, self.folder, *more], capture_output=True, text=True)
        return done.stdout + done.stderr

    def write_memory(self):
        """The clock of the system starts 1 s later than the GPU's and runs at half its speed."""
        (self.folder / "clocks.txt").write_text("0 100000 10.0 3\n1000000 300000 10.0 3\n")
        rows = [(0, 7, 7), (100_000, 200_000, 0), (200_000, 400_000, 200_000), (550_000, 0, 70_000)]
        lines = ["ns,read,written", *(",".join(map(str, row)) for row in rows)]
        (self.folder / "memory.csv").write_text("\n".join(lines) + "\n")

    def test_adds_up_the_dispatches_of_a_shader(self):
        out = self.run_it("--shaders", self.folder)
        self.assertIn("2 command buffers, 3 dispatches, 1 barriers in 1.10 ms", out)
        self.assertRegex(out, r"0\.50 ms +45\.5 %  dispatches")
        self.assertRegex(out, r"0\.00 ms +0\.0 %  other")
        self.assertRegex(out, r"0\.60 ms +54\.5 %  between command buffers")
        self.assertNotIn("GB/s", out)
        rows = [line.split() for line in out.splitlines()[-2:]]
        self.assertEqual(rows[0], ["80.0%", "0.400", "2", "200.0", "100.0", "300.0", "64x1x1", "matmul"])
        self.assertEqual(rows[1], ["20.0%", "0.100", "1", "100.0", "100.0", "100.0", "64x8x1", "spirv-000000ab-11"])

    def test_gives_every_dispatch_its_part_of_the_traffic(self):
        self.write_memory()
        samples = t.read_samples(self.folder)
        times = [(sample.begin, sample.end) for sample in samples]
        self.assertEqual(times, [(1_000_000, 1_200_000), (1_200_000, 1_400_000), (1_400_000, 2_100_000)])
        spans = [span for span in t.read_spans((self.folder / "x-1-0.json").read_text()) if span.kind == "DispatchBase"]
        t.add_bytes(spans, samples)
        self.assertEqual([round(span.bytes) for span in spans], [500_000, 300_000, 10_000])
        out = self.run_it()
        self.assertIn("0.5 GB/s read, 0.2 written; a sample every 0.4 ms", out)
        self.assertEqual(out.splitlines()[-2].split()[6], "2.0")

    def test_writes_a_trace_for_perfetto(self):
        self.write_memory()
        self.run_it("--perfetto", self.folder / "trace.txt")
        events = json.loads((self.folder / "trace.txt").read_text())["traceEvents"]
        spans = [(event["ts"], event["dur"]) for event in events if event["ph"] == "X"]
        self.assertEqual(spans, [(0, 400), (0, 300), (300, 100), (1000, 100), (1000, 100)])  # without the barrier
        rows = {event["args"]["name"] for event in events if event["name"] == "thread_name"}
        self.assertEqual(rows, {"cmd_buffer", "dispatches"})
        counts = [event["args"] for event in events if event["ph"] == "C"]
        self.assertEqual(counts[1], {"read": 2.0, "written": 1.0})
        self.assertTrue(all(event.get("ts", 0) >= 0 for event in events))

    def test_dispatches_that_overlap_get_rows_of_their_own(self):
        spans = [t.Span("DispatchBase", begin, end, {}) for begin, end in ((0, 10), (5, 20), (10, 30))]
        events = [event for event in t.perfetto(spans, [], {})["traceEvents"] if event["ph"] == "X"]
        self.assertEqual([event["tid"] for event in events], [1, 2, 1])

    def write_a_program_that_loads_first(self):
        """Two short submissions with long waits, then two that follow each other."""
        times = [(0, 100), (5000, 5100), (9000, 12_000), (12_040, 15_000)]
        kinds = [SHADER, SHADER, OTHER, OTHER]
        frames = [
            submission(begin, end, ("DispatchBase", begin, end, kind))
            for (begin, end), kind in zip(times, kinds, strict=True)
        ]
        (self.folder / "x-1-0.json").write_text("[\n" + "".join(frames) + "]\n")

    def test_finds_the_part_in_which_the_gpu_does_not_wait(self):
        self.write_a_program_that_loads_first()
        out = self.run_it()
        self.assertRegex(out, r"8\.84 ms +58\.9 %  between command buffers")
        self.assertIn("longest part without a wait of 1 ms: 9.00 to 15.00 ms, 2 dispatches", out)

    def test_a_command_buffer_inside_another_one_leaves_no_gap(self):
        spans = [t.Span(t.SUBMISSION, begin, end, {}) for begin, end in ((0, 10), (2, 3), (5, 6), (12, 13))]
        self.assertEqual(t.waited(spans), 2)

    def test_equal_names_with_very_different_times_are_mentioned(self):
        (one,) = json.loads(self.run_it("--json"))
        self.assertTrue(any("took 100 to 300 us" in text for text in one["warnings"]), one["warnings"])

    def test_limits_the_report_to_a_part(self):
        self.write_a_program_that_loads_first()
        out = self.run_it("--from", "9", "--to", "15")
        self.assertIn("2 command buffers, 2 dispatches, 0 barriers in 6.00 ms", out)
        self.assertRegex(out, r"0\.04 ms +0\.7 %  between command buffers")
        self.assertNotIn("longest part", out)
        self.assertEqual(out.splitlines()[-1].split()[0], "100.0%")
        self.assertIn("1 command buffers, 1 dispatches, 0 barriers in 0.10 ms", self.run_it("--to", "4"))
        self.assertIn("no dispatch", self.run_it("--from", "99"))

    def test_gives_the_same_to_agents(self):
        self.write_memory()
        (one,) = json.loads(self.run_it("--shaders", self.folder, "--json"))
        self.assertEqual((one["schema"], one["dispatches"]), ("radeon_780m.timeline.v1", 3))
        self.assertEqual((one["whole_ms"], one["dispatch_ms"], one["waited_for_program_ms"]), (1.1, 0.5, 0.6))
        first = one["results"][0]
        self.assertEqual((first["shader"], first["groups"], first["dispatches"]), ("matmul", [64, 1, 1], 2))
        self.assertEqual((first["mean_us"], first["share_of_dispatch_time"], first["gb_per_s"]), (200, 0.8, 2))
        (one,) = json.loads(self.run_it("--from", "99", "--json"))
        self.assertEqual(one["results"], [])

    def test_says_so_when_there_is_nothing_to_read(self):
        (self.folder / "x-1-0.json").write_text('{"other": 1}')
        self.assertIn("holds no timeline", self.run_it())


if __name__ == "__main__":
    unittest.main()
