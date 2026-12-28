"""rgp_report.py of gpu-host's gpu-counters on made-up captures: neither AMD's decoder nor llvm-objdump is needed."""

import csv
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace as Record

TOOL = Path(__file__).resolve().parents[2] / "tools/gpu-counters/rgp_report.py"
sys.path.insert(0, str(TOOL.parent))

import rgp_report as r  # noqa: E402


def chunk(kind, body):
    return struct.pack("<IHHii", kind, 0, 0, 16 + len(body), 0) + body


def rgp(*chunks):
    return struct.pack("<4Ii", 0x50303042, 1, 5, 0, 56).ljust(56, b"\0") + b"".join(chunks)


def curves(times, groups, counters, components=()):
    """The chunk as ac_rgp.c writes it: groups are (name, ids), counters (name, description, components, values)."""
    body = struct.pack("<7I", 44, 0, len(times), len(groups), len(counters), len(components), 4096)
    body += struct.pack(f"<{len(times)}Q", *times)
    for name, ids in groups:
        body += struct.pack("<5I", 20 + len(name) + 4 * len(ids), 20, len(name), 0, len(ids))
        body += name.encode() + struct.pack(f"<{len(ids)}I", *ids)
    for name, description, parts, _ in counters:
        size = 24 + len(name) + len(description) + 4 * len(parts)
        body += struct.pack("<5IB3x", size, 24, len(name), len(description), len(parts), 0)
        body += name.encode() + description.encode() + struct.pack(f"<{len(parts)}I", *parts)
    for name, _ in components:
        body += struct.pack("<5I", 20 + len(name), 20, len(name), 0, 0) + name.encode()
    for *_, values in [*counters, *components]:
        body += struct.pack(f"<{len(values)}d", *values)
    return chunk(r.CURVES, body)


def instruction(address, time, stall=0):
    return Record(pc=Record(address=address), time=time, stall=stall)


def isa(shaders):
    """An Isa of {address: text} per shader, without a disassembler."""
    made = r.Isa(r.Capture(), "gfx1103")
    for index, code in enumerate(shaders):
        for address, text in code.items():
            made.at[address], made.shader[address] = (text, 4), index
    return made


class ReadTest(unittest.TestCase):
    def test_finds_trace_code_addresses_and_names(self):
        elf = b"\x7fELF-code"
        code = chunk(r.CODE, struct.pack("<4I", 0, 0, 0, 1) + struct.pack("<I", len(elf)) + elf)
        loads = chunk(r.LOADS, struct.pack("<4I", 0, 0, 40, 1) + struct.pack("<IIQQQQ", 0, 0, 0x8000, 1, 2, 3))
        names = [b"matmul", b""]
        records = b"".join(struct.pack("<QQQ", 9, 1 + i, 2) + name.ljust(64, b"\0") for i, name in enumerate(names))
        pipelines = chunk(r.PIPELINES, struct.pack("<4I", 0, 0, 88, 2) + records)
        head = rgp(code, loads, pipelines)
        trace = chunk(r.TRACE, struct.pack("<ii", len(head) + 24, 5) + b"trace")
        capture = r.read(head + trace)
        self.assertEqual(capture.traces, [b"trace"])
        self.assertEqual((capture.code, capture.loads), ([elf], [(0x8000, 1)]))
        self.assertEqual(capture.names, {1: "matmul", 2: ""})

    def test_names_a_shader_by_its_file_its_label_or_its_pipeline(self):
        code = b"SPIR-V"
        label = f"spirv-{~zlib.crc32(code) & 0xFFFFFFFF:08x}-6"
        capture = r.Capture(loads=[(0x100, 1), (0x200, 2), (0x300, 0xABC)], names={1: label, 2: "spirv-1-2", 0xABC: ""})
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "matmul.spv").write_bytes(code)
            self.assertEqual(r.shader_names(capture, Path(folder)), ["matmul", "spirv-1-2", "0xabc"])
        self.assertEqual(r.shader_names(capture, None), [label, "spirv-1-2", "0xabc"])

    def test_refuses_a_damaged_file_instead_of_running_for_ever(self):
        with self.assertRaisesRegex(ValueError, "byte 56"):
            r.read(rgp(bytes(16)))

    def test_reads_curves_with_groups_descriptions_and_components(self):
        capture = r.read(
            rgp(
                curves(
                    [1000, 1400, 1800],
                    [("Cache", [0]), ("LDS", [1])],
                    [("L2 hit", "how often", [0, 1], [10, 20, 30]), ("Bank conflict", "", [], [0, 0, 6])],
                    [("requests", [7, 8, 9])],
                )
            )
        )
        self.assertEqual((capture.times, capture.interval), ((1000, 1400, 1800), 4096))
        found = [(curve.group, curve.name, curve.values) for curve in capture.curves]
        expected = [("Cache", "L2 hit", (10, 20, 30)), ("LDS", "Bank conflict", (0, 0, 6))]
        self.assertEqual(found, [*expected, ("components", "requests", (7, 8, 9))])
        table = "\n".join(r.curve_table(capture))
        self.assertIn("3 samples in 8 us, one every 4096 shader clocks", table)
        self.assertRegex(table, r"20\.00 +30\.00  Cache: L2 hit")
        self.assertNotIn("requests", table)  # the parts are only in the CSV file
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "curves.csv"
            r.write_curves(capture, out)
            lines = out.read_text().splitlines()
        self.assertEqual(lines[0], "us,Cache: L2 hit,LDS: Bank conflict,components: requests")
        self.assertEqual(lines[2], "4.0,20.0,0.0,8.0")


class InstructionTest(unittest.TestCase):
    def setUp(self):
        self.isa = isa([{0x100: "s_mov_b32", 0x104: "v_wmma", 0x108: "s_endpgm"}, {0x200: "s_nop", 0x204: "s_endpgm"}])
        first = [instruction(0x100, 0), instruction(0x104, 1, stall=30), instruction(0x108, 41)]
        second = [instruction(0x100, 5), instruction(0x104, 8, stall=10), instruction(0x108, 28)]
        other = [instruction(0x200, 0), instruction(0x204, 9)]
        self.costs = r.costs([Record(instructions=wave) for wave in (first, second, other)], self.isa)

    def test_latency_lasts_until_the_next_instruction_of_the_same_wave(self):
        wmma = self.costs[0][0x104]
        self.assertEqual((wmma.hits, wmma.latency, wmma.stall), (2, 60, 40))
        self.assertEqual(self.costs[1][0x200].latency, 9)
        self.assertNotIn(0x108, self.costs[0])

    def test_the_most_expensive_comes_first_with_its_share_of_the_shader(self):
        lines = list(r.instructions(self.costs[0], self.isa, 1))
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1].split(), ["93.75", "2", "30.0", "20.0", "0x4", "v_wmma"])

    def test_all_instructions_of_one_shader_in_order(self):
        lines = list(r.instructions(self.costs[0], self.isa, None))[1:]
        self.assertEqual([line.split()[-1] for line in lines], ["s_mov_b32", "v_wmma", "s_endpgm"])


class WaitTest(unittest.TestCase):
    CODE = {
        0x100: "image_load v[2:3], [v7, v8, v2], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_3D unorm d16",
        0x104: "buffer_load_b64 v[4:5], v1, s[4:7], 0 offen",
        0x108: "ds_load_b64 v[6:7], v0",
        0x10C: "s_waitcnt vmcnt(1)",
        0x110: "s_waitcnt vmcnt(0) lgkmcnt(0)",
        0x114: "v_add_u32 v0, v0, v1",
        0x118: "s_endpgm",
    }

    def costs(self, *waves):
        """Per address, from the start and the stall of the instructions of each wave, in the order of the code."""
        made = isa([self.CODE])
        records = [
            Record(instructions=[instruction(at, *times) for at, times in zip(self.CODE, wave, strict=True)])
            for wave in waves
        ]
        return records, made, r.costs(records, made)[0]

    def test_a_wait_is_booked_on_the_last_load_that_it_needs(self):
        _, _, cost = self.costs([(0, 5), (6,), (7,), (8, 97), (106, 34), (141,), (142,)])
        image, buffer, shared = cost[0x100], cost[0x104], cost[0x108]
        self.assertEqual((image.waits, image.waited, image.returned), (1, 97, 100))  # issued at 5, there at 105
        self.assertEqual((buffer.waits, buffer.waited, buffer.returned), (1, 34, 134))
        self.assertEqual(shared.waits, 0)  # a wait for both kinds counts for vector memory
        self.assertEqual(cost[0x10C].stood_for, {0x100: 1})

    def test_a_wait_whose_data_is_there_already_is_booked_on_no_load(self):
        _, _, cost = self.costs([(0,), (1,), (2,), (300, 2), (303, 2), (306,), (307,)])
        self.assertEqual([cost[at].waits for at in (0x100, 0x104, 0x108)], [0, 0, 0])

    def test_shared_memory_and_waits_without_any_load(self):
        code = {0x100: "s_waitcnt lgkmcnt(0)", 0x104: "ds_store_b32 v0, v1", 0x108: "ds_load_b32 v2, v0"}
        code |= {0x10C: "s_waitcnt lgkmcnt(0)", 0x110: "s_waitcnt_depctr va_vdst(0)", 0x114: "s_endpgm"}
        wave = [(0, 40), (41,), (42,), (43, 50), (94, 9), (104,)]
        records = [Record(instructions=[instruction(at, *times) for at, times in zip(code, wave, strict=True)])]
        cost = r.costs(records, isa([code]))[0]
        self.assertEqual((cost[0x108].waits, cost[0x108].waited, cost[0x108].returned), (1, 50, 51))
        self.assertEqual(sum(entry.waits for entry in cost.values()), 1)

    def test_the_table_holds_every_instruction_of_the_shader_in_order(self):
        still = [(0, 5), (6,), (7,), (8, 97), (106, 34), (141,), (142,)]
        records, made, _ = self.costs(still, [(0,), (1,), (2,), (300, 2), (303, 2), (306,), (307,)])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "table.csv"
            r.write_table(out, records, made, ["matmul"])
            with out.open() as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["offset"] for row in rows], ["0x0", "0x4", "0x8", "0xc", "0x10", "0x14", "0x18"])
        image, wait, end = rows[0], rows[3], rows[-1]
        self.assertEqual((image["kernel"], image["waves"], image["executions"]), ("matmul", "2", "2"))
        self.assertEqual((image["mean latency"], image["mean stall"]), ("3.5", "2.5"))
        self.assertEqual((image["waits for it"], image["mean cycles waited"]), ("1", "97.0"))
        self.assertEqual((image["mean cycles to data"], image["stood still for"]), ("100.0", ""))
        self.assertEqual((wait["waits for it"], wait["stood still for"]), ("", "0x0"))
        self.assertEqual((end["instruction"], end["executions"], end["mean latency"]), ("s_endpgm", "0", ""))


class DispatchTest(unittest.TestCase):
    def test_a_dispatch_lasts_from_its_first_to_its_last_wave(self):
        def wave(cu, begin, end, dispatch):
            slot = {"cu": cu, "simd": 0, "wave_id": 0, "dispatch_id": dispatch}
            return [Record(time=begin, start=1, **slot), Record(time=end, start=0, **slot | {"dispatch_id": 0})]

        records = Record(
            realtime=[Record(shader_clock=0, realtime_clock=0), Record(shader_clock=10_000, realtime_clock=1000)],
            occupancy=sorted(
                wave(0, 1000, 3000, 1) + wave(1, 2000, 5000, 1) + wave(0, 6000, 7000, 2) + wave(1, 6500, 8000, 3),
                key=lambda event: event.time,
            ),
            dispatches=[
                Record(
                    dispatch_id=number,
                    thread_dim_x=0x20040,  # 64 threads, and 2 in the last group
                    thread_dim_y=2,
                    thread_dim_z=1,
                    lds_size=512,
                    entry_point=Record(address=address),
                )
                for number, address in ((1, 0x100), (2, 0x999), (3, 0x100), (4, 0x100))
            ],
        )
        lines = [line.split() for line in r.dispatches(records, isa([{0x100: "s_endpgm"}]), ["matmul"])]
        self.assertEqual(lines[1], ["1", "0.0", "0.0", "4.0", "2", "0.62", "128", "512", "2", "matmul"])
        self.assertEqual(lines[2], ["2", "5.0", "1.0", "1.0", "1", "1.00", "128", "512", "1", "?"])
        self.assertEqual(
            lines[3], ["3", "5.5", "-0.5", "1.5", "1", "1.00", "128", "512", "1", "matmul"]
        )  # began before 2 ended
        self.assertEqual(len(lines), 4)  # nothing is known about the fourth

    def test_waves_that_follow_each_other_do_not_run_at_once(self):
        first_round = [(0, 5, cu, 0) for cu in range(3)]
        self.assertEqual(r.at_once(first_round), 3)
        self.assertEqual(r.at_once([*first_round, (5, 9, 0, 0), (6, 9, 1, 0)]), 3)
        self.assertEqual(r.at_once([*first_round, (4, 9, 0, 0)]), 4)


class StateTest(unittest.TestCase):
    def test_says_how_the_waves_spent_their_time(self):
        waves = [
            Record(timeline=[Record(type=4, duration=60), Record(type=2, duration=30), Record(type=3, duration=10)])
        ]
        self.assertEqual(r.states(waves), "stalled 60.0 %, issuing 30.0 %, waiting 10.0 %")


class ProgramTest(unittest.TestCase):
    def test_says_so_when_a_capture_has_no_curves(self):
        with tempfile.TemporaryDirectory() as folder:
            decoder, file = Path(folder) / "python/rocprof_trace_decoder", Path(folder) / "a.rgp"
            decoder.mkdir(parents=True)
            (decoder / "__init__.py").touch()
            (decoder / "bindings.py").write_text(
                "class Decoder:\n def __init__(self, _): pass\n __enter__ = lambda self: self\n __exit__ = lambda *_: None\n"
            )
            file.write_bytes(rgp())
            command = [sys.executable, TOOL, file, "--decoder", folder, "--curves", Path(folder) / "out.csv"]
            done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("make it with capture.py --spm", done.stderr)


if __name__ == "__main__":
    unittest.main()
