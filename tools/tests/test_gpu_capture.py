"""capture.py against a fake amdgpu: no GPU is touched."""

import contextlib
import csv
import fcntl
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gpu-counters"))

import capture as c
import guard_link

SUMMARY = Path(c.__file__).with_name("summary.py")
AUTO, STANDARD, LOWEST = c.CLOCKS["auto"], c.CLOCKS["standard"], c.CLOCKS["min_sclk"]
CONTEXT = 7


class FakeKernel:
    """Answers the three context calls the way amdgpu_ctx.c does."""

    def __init__(self):
        self.level = AUTO
        self.changes = []

    def ioctl(self, _fd, request, data):
        assert request == c.CTX_IOCTL
        operation, value, context, _ = struct.unpack("4I", data)
        if operation == c.ALLOC_CTX:
            return struct.pack("4I", CONTEXT, 0, 0, 0)
        assert context == CONTEXT
        if operation == c.SET_CLOCKS:
            self.level = value
            self.changes.append(value)
        return struct.pack("4I", self.level, 0, 0, 0)


def rgp(payload, samples=None):
    def chunk(kind, size, content=b""):
        return (struct.pack("<IHHii", kind, 0, 0, size, 0) + content).ljust(size, b"\0")

    header = struct.pack("<4Ii", c.RGP_MAGIC, 1, 5, 0, 56).ljust(56, b"\0")
    curves = b"" if samples is None else chunk(c.SPM_CURVES, 44, struct.pack("<3I", 0, 0, samples))
    return header + chunk(0, 720) + chunk(c.SQTT_DATA, 24 + payload) + curves + chunk(9, 100)


class FakeHost(unittest.TestCase):
    def setUp(self):
        self.fresh_host()

    def fresh_host(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.kernel = FakeKernel()
        self.marks = []
        self.errors = []
        (self.root / "state").write_text("active\n")
        self.guard = (self.root / "guard").open("w")
        self.addCleanup(self.guard.close)
        fcntl.flock(self.guard, fcntl.LOCK_EX)
        (self.root / "capture").touch()
        (self.root / "gpu_busy_percent").write_text("0\n")
        (self.root / "power_dpm_force_performance_level").write_text("auto\n")
        (self.root / "trace").write_bytes(rgp(1000))
        (self.root / "driver").touch()
        (self.root / "clock_sync").write_text("#!/bin/sh\necho 5000 100 10.0 3\n")
        (self.root / "clock_sync").chmod(0o755)
        for patch in (
            mock.patch.multiple(c, DRIVER=self.root / "driver", TOOLS=self.root, MEMORY=self.root / "socket"),
            mock.patch.multiple(c, WATCHDOG_SYS=self.root, TRACES=self.root, GPU=self.root, IDLE_WITHIN=0),
            mock.patch.object(c, "SIGNALS", []),
            mock.patch.multiple(
                *(c,), GUARD_LOCK=self.root / "guard", CAPTURE_LOCK=self.root / "capture", LOCK=self.root / "job"
            ),
            mock.patch.object(c.fcntl, "ioctl", self.kernel.ioctl),
            mock.patch.object(c, "gpu_errors", lambda _since: self.errors),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def capture(self, *options, program=""):
        c.session(self.args(*options, program=program), self.marks.append)

    def args(self, *options, program=""):
        """The captured program leaves its environment, a trace and some output."""
        script = f"""
            cd {self.root}
            env >> env
            test -z "$MESA_VK_TRACE" || cp trace "${{MESA_PROCESS_NAME}}_submit1.rgp"
            echo "radv: RGP capture saved"
            echo "other output"
            {program}
        """
        out = self.root / "out"
        common = ["--peer", "127.0.0.1", "--out", str(out), "--pause", "0", "--gpu-node", "/dev/null"]
        return c.parse_args([*common, *options, "--", "sh", "-c", script])

    @property
    def env(self):
        return (self.root / "env").read_text()

    @property
    def runs(self):
        return sum("starts" in mark for mark in self.marks)


class CaptureTest(FakeHost):
    def test_the_clocks_change_once_and_the_counters_stay_off(self):
        self.capture("--runs", "3")
        self.assertEqual(self.kernel.changes, [STANDARD, AUTO])
        self.assertEqual(self.runs, 3)
        self.assertEqual(self.env.count("RADV_THREAD_TRACE_CACHE_COUNTERS=false"), 3)
        self.assertEqual(self.env.count("RADV_PROFILE_PSTATE=standard"), 3)
        self.assertEqual(self.env.count(f"RADV_THREAD_TRACE_BUFFER_SIZE={512 << 20}"), 3)
        ended = re.compile(r"run 3 took \d+\.\d s, code 0, thread trace bytes: \[1000\]")
        self.assertTrue(any(ended.fullmatch(mark) for mark in self.marks), self.marks)
        self.assertEqual(len(list((self.root / "out").glob("*.rgp"))), 3)
        self.assertIn("  radv: RGP capture saved", self.marks)
        self.assertFalse([mark for mark in self.marks if "other output" in mark])
        self.assertIn("other output", (self.root / "out/out-003.log").read_text())

    def test_a_lower_clock_is_a_choice_too(self):
        self.capture("--clocks", "min_sclk")
        self.assertEqual(self.kernel.changes, [LOWEST, AUTO])
        self.assertIn("RADV_PROFILE_PSTATE=min_sclk", self.env)

    def test_the_conditions_of_the_old_hangs_cannot_be_asked_for(self):
        for options in (
            ["--clocks", "peak"],
            ["--cache-counters"],
            ["--switch-every-run"],
            ["--system-driver", "--spm"],
        ):
            with self.subTest(options), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                c.parse_args(["--peer", "x", "--out", "y", *options, "--", "true"])

    def test_numbers_that_would_switch_a_protection_off_are_refused(self):
        for option, value in (
            ("--limit", "inf"),
            ("--limit", "nan"),
            ("--limit", "0"),
            ("--runs", "-1"),
            ("--pause", "nan"),
            ("--pause", "-1"),
            ("--buffer-mib", "0"),
            ("--spm-interval", "32"),
            ("--spm-interval", "1000"),
            ("--spm-interval", "65536"),
        ):
            with self.subTest(f"{option} {value}"), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                c.parse_args(["--peer", "x", "--out", "y", f"{option}={value}", "--", "true"])

    def test_without_tracing_the_driver_is_left_alone(self):
        mine = {
            "MESA_VK_TRACE": "rgp",
            "MESA_GPU_TRACES": "print",
            "RADV_PROFILE_PSTATE": "peak",
            "RADV_THREAD_TRACE_CACHE_COUNTERS": "true",
            "RADV_SPM_SAMPLE_INTERVAL": "1",
        }
        with mock.patch.dict(c.os.environ, mine | {"RADV_DEBUG": "info"}):
            self.capture("--no-trace")
        self.assertEqual(self.runs, 1)
        for name in mine:
            self.assertNotIn(name, self.env)
        self.assertEqual(self.env.count("RADV_DEBUG=info"), 2, "other settings are the user's")
        self.assertEqual(
            self.env.count(f"VK_DRIVER_FILES={c.DRIVER}"), 1, "the driver of the traces, but not at the end"
        )

    def test_the_driver_is_ours_or_the_systems(self):
        self.capture()
        self.assertEqual(self.env.count(f"VK_DRIVER_FILES={c.DRIVER}"), 1)
        self.fresh_host()
        self.capture("--system-driver")
        self.assertNotIn("VK_DRIVER_FILES", self.env)
        self.fresh_host()
        c.DRIVER.unlink()
        with self.assertRaisesRegex(c.GuardError, "run build.sh"):
            self.capture()
        self.assertEqual(self.kernel.changes, [])

    def test_samples_counters_on_request(self):
        (self.root / "trace").write_bytes(rgp(1000, samples=70))
        self.capture("--spm")
        for setting in ("THREAD_TRACE_CACHE_COUNTERS=true", "SPM_SAMPLE_INTERVAL=4096"):
            self.assertEqual(self.env.count(f"RADV_{setting}"), 1)
        self.assertNotIn("RADV_SPM_COUNTERS_CONFIG", self.env)
        self.assertTrue(any(mark.endswith("bytes: [1000], counter samples: [70]") for mark in self.marks), self.marks)

    def test_samples_the_counters_of_a_file(self):
        (self.root / "trace").write_bytes(rgp(1000, samples=70))
        mine = self.root / "mine.spm"
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.args("--spm", str(mine))
        mine.touch()
        self.capture("--spm", str(mine), "--spm-interval", "1024")
        self.assertIn(f"RADV_SPM_COUNTERS_CONFIG={mine}\n", self.env)
        self.assertIn("RADV_SPM_SAMPLE_INTERVAL=1024\n", self.env)

    def test_notices_stuck_counter_hardware(self):
        for trace in (rgp(1000), rgp(1000, samples=0)):
            self.fresh_host()
            (self.root / "trace").write_bytes(trace)
            with self.assertRaisesRegex(c.GuardError, "stuck until the GPU has slept"):
                self.capture("--spm")
            self.assertEqual(self.kernel.changes, [STANDARD, AUTO])

    def test_times_every_dispatch(self):
        self.capture(
            "--timeline", "--runs", "2", program='test -z "$MESA_GPU_TRACEFILE" || echo x > "$MESA_GPU_TRACEFILE"'
        )
        self.assertEqual(self.env.count("MESA_VK_TRACE=ranges"), 2)
        self.assertEqual(self.env.count("MESA_GPU_TRACES=print_json"), 2)
        self.assertNotIn("RADV_", self.env)
        self.assertEqual((self.root / "out/clocks.txt").read_text(), "5000 100 10.0 3\n" * 2)
        self.assertTrue(any(mark.startswith("no memory.csv, because nothing answers") for mark in self.marks))
        self.assertFalse((self.root / "out/memory.csv").exists())
        self.fresh_host()
        with self.assertRaisesRegex(c.GuardError, "there is no timeline"):
            self.capture("--timeline")

    def count(self, *options, groups=2, table='"1,1,ab,8,4,1,$GPU_COUNTERS_GROUP"'):
        """The program plays the layer: it writes a table with one dispatch, a line per element of `table`."""
        self.capture(
            "--counters",
            *options,
            program=f"""
            test -n "$GPU_COUNTERS_OUT" || exit 0
            cat power_dpm_force_performance_level >> levels
            echo "gpu-counters: group $GPU_COUNTERS_GROUP of {groups}: Waves"
            printf "%s\\n" "submission,dispatch,shader,x,y,z,Counter $GPU_COUNTERS_GROUP" {table} > "$GPU_COUNTERS_OUT"
            """,
        )

    def test_counts_every_group_once_and_joins_them(self):
        mine = {"GPU_COUNTERS_GROUP": "7", "MESA_VK_TRACE": "rgp", "RADV_RAW_COUNTERS": "x"}
        with mock.patch.dict(c.os.environ, mine):
            self.count(groups=3)
        self.assertEqual(self.kernel.changes, [STANDARD, AUTO])
        self.assertEqual(re.findall("GPU_COUNTERS_GROUP=(.*)", self.env), ["1", "2", "3"], "none in the ordinary run")
        self.assertEqual(self.env.count(f"VK_DRIVER_FILES={c.DRIVER}"), 3)
        self.assertEqual(self.env.count(f"GPU_COUNTERS_CLOCKS={self.root / 'power_dpm_force_performance_level'}"), 3)
        for name in ("MESA_VK_TRACE", "RADV_"):
            self.assertNotIn(name, self.env)
        joined = (self.root / "out/counters.csv").read_text().splitlines()
        self.assertEqual(
            joined, ["submission,dispatch,shader,x,y,z,Counter 1,Counter 2,Counter 3", "1,1,ab,8,4,1,1,2,3"]
        )
        self.assertIn(f"counted 1 dispatches, see {self.root / 'out/counters.csv'}", self.marks)

    def count_code(self, *hashes, driver="RADV Mesa 26.3.3", name="ab"):
        """A layer that also tells the machine code: a pipeline per hash, the same in both runs unless it names the group."""
        lines = " ".join(f'"{name},{number},64,7{number},{one},512"' for number, one in enumerate(hashes))
        self.capture(
            "--counters",
            program=f"""
            test -n "$GPU_COUNTERS_OUT" || exit 0
            echo "gpu-counters: driver: {driver}"
            echo "gpu-counters: group $GPU_COUNTERS_GROUP of 2: Waves"
            printf "%s\\n" "submission,dispatch,shader,x,y,z,C$GPU_COUNTERS_GROUP" "1,1,ab,8,4,1,5" > "$GPU_COUNTERS_OUT"
            printf "%s\\n" "shader,constants,subgroup size,Driver pipeline hash,Hash,Code size" {lines} > "$GPU_COUNTERS_CODE"
            """,
        )

    def test_the_counted_runs_say_themselves_which_code_they_ran(self):
        self.count_code("11", "11")
        with (self.root / "out/code.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1, "the program made the same pipeline twice, in each of two runs")
        wanted = {"driver": "ours", "shader": "ab", "Hash": "11", "Code size": "512", "subgroup size": "64"}
        self.assertEqual({name: rows[0][name] for name in wanted}, wanted)
        run = json.loads((self.root / "out/run.json").read_text())
        wanted = {"schema": "radeon_780m.run.v1", "kind": "counting", "passes": 2, "driver": "RADV Mesa 26.3.3"}
        wanted |= {"clocks": "standard", "clock_mhz": 938, "files": {"counters": "counters.csv", "code": "code.csv"}}
        self.assertEqual({name: run[name] for name in wanted}, wanted)
        self.assertTrue(run["run"].startswith("counting-"))
        self.assertEqual(self.env.count("GPU_COUNTERS_CODE="), 2, "none in the ordinary run")

    def test_counters_of_different_machine_code_are_not_joined(self):
        with self.assertRaisesRegex(c.GuardError, "different machine code for ab"):
            self.count_code("11$GPU_COUNTERS_GROUP")
        self.assertFalse((self.root / "out/counters.csv").exists())
        self.assertTrue((self.root / "out/out-001-code.csv").exists(), "what the runs wrote stays")

    def test_two_variants_of_a_shader_are_both_kept(self):
        self.count_code("11", "12")
        self.assertEqual(len((self.root / "out/code.csv").read_text().splitlines()), 3)

    def test_a_shader_that_one_run_did_not_make_has_no_known_code(self):
        """The first run made ab, the second one only cd."""
        self.count_code("11", name="$(test $GPU_COUNTERS_GROUP = 1 && echo ab || echo cd)")
        self.assertFalse((self.root / "out/code.csv").exists())
        run = json.loads((self.root / "out/run.json").read_text())
        self.assertEqual((run["files"], run["exit_code"]), ({"counters": "counters.csv"}, 0))
        self.assertIn("no shader is in the tables of all runs", run["warnings"][0])

    def test_the_other_shaders_keep_their_code(self):
        tables = [self.root / "1.csv", self.root / "2.csv"]
        head = "shader,constants,subgroup size,Hash,Code size\n"
        tables[0].write_text(head + "ab,,64,11,512\ncd,,64,12,64\n")
        tables[1].write_text(head + "ab,,64,11,512\n")
        (warning,) = c.join_code(tables, self.root / "code.csv")
        self.assertTrue(warning.endswith("not every run made it: cd"), warning)
        self.assertEqual((self.root / "code.csv").read_text().splitlines()[1:], ["ours,ab,,64,11,512"])

    def test_runs_with_different_drivers_are_not_joined(self):
        with self.assertRaisesRegex(c.GuardError, "different drivers: RADV 1, RADV 2"):
            self.count_code("11", driver="RADV $GPU_COUNTERS_GROUP")

    def test_a_capture_that_ends_badly_has_no_run_json(self):
        with (
            mock.patch.object(c, "let_the_gpu_idle", side_effect=c.GuardError("still busy")),
            self.assertRaisesRegex(c.GuardError, "still busy"),
        ):
            self.count_code("11")
        self.assertTrue((self.root / "out/counters.csv").exists())
        self.assertFalse((self.root / "out/run.json").exists())

    def test_an_old_layer_still_counts_but_the_code_stays_unknown(self):
        self.count()
        run = json.loads((self.root / "out/run.json").read_text())
        self.assertNotIn("driver", run)
        self.assertEqual(run["files"], {"counters": "counters.csv"})
        self.assertTrue(any("no code.csv" in mark for mark in self.marks), self.marks)

    def test_counters_of_different_work_are_not_joined(self):
        with self.assertRaisesRegex(c.GuardError, "other work in every run"):
            self.count(table='"1,1,ab,$GPU_COUNTERS_GROUP,4,1,5"')
        self.assertFalse((self.root / "out/counters.csv").exists())

    def test_a_program_may_repeat_its_work_more_often_in_one_run(self):
        """ExecuTorch's microbenchmarks choose the number of repetitions by the clock."""
        self.count(table="$(seq -f '1,%g,ab,8,4,1,1' $GPU_COUNTERS_GROUP) \"2,1,cd,1,1,1,9\"")
        rows = (self.root / "out/counters.csv").read_text().splitlines()[1:]
        self.assertEqual(rows, ["1,1,ab,8,4,1,1,1", "2,1,cd,1,1,1,9,9"], "each beside its equal")
        self.assertTrue(any("counted 2 dispatches; 1 more did not happen" in mark for mark in self.marks), self.marks)

    def test_a_program_that_counts_nothing_is_an_error(self):
        with self.assertRaisesRegex(c.GuardError, "counted nothing"):
            self.capture("--counters")

    def join(self, *rows):
        table = self.root / "table.csv"
        table.write_text("\n".join(["submission,dispatch,shader,x,y,z,Bytes,Hits (%)", *rows]) + "\n")
        return c.join([table], self.root / "joined.csv")

    def test_knows_a_missing_result_from_an_empty_shader(self):
        rows = ("1,1,ab,8,4,1,64,nan", "1,2,empty,1,1,1,0,0")
        self.assertEqual(self.join(*rows), "counted 2 dispatches")
        self.assertEqual((self.root / "joined.csv").read_text().splitlines()[1:], list(rows))
        with self.assertRaisesRegex(c.GuardError, "dispatch 3 of submission 1 has no counts"):
            self.join(*rows, "1,3,ab,8,4,1,0,nan")

    def test_the_layer_gets_the_folder_that_names_the_shaders(self):
        self.count("--shaders", str(self.root))
        self.assertEqual(self.env.count(f"GPU_COUNTERS_SHADERS={self.root}"), 2)
        for options in (["--shaders", str(self.root)], ["--counters", "--shaders", str(self.root / "missing")]):
            with self.subTest(options), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.args(*options)

    def test_counting_decides_the_number_of_runs_itself(self):
        for other in (["--runs", "2"], ["--spm"], ["--timeline"], ["--no-trace"], ["--system-driver"]):
            with self.subTest(other), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.args("--counters", *other)

    def test_ends_with_an_ordinary_run_at_auto(self):
        self.capture("--runs", "2", program='echo "RUN $MESA_PROCESS_NAME" >> order')
        self.assertEqual(self.env.count("MESA_VK_TRACE=rgp"), 2)
        order = (self.root / "order").read_text().splitlines()
        self.assertEqual(order, ["RUN out-001", "RUN out-002", "RUN "])
        steps = [mark for mark in self.marks if not mark.startswith("  ")]
        self.assertEqual(
            steps[-3:],
            [
                "setting the clocks back to auto",
                "one ordinary run, so that the GPU can go idle",
                "the GPU is idle",
            ],
        )

    def test_a_program_may_insist_on_a_trace(self):
        """A program may insist on a trace: it does its GPU work and then fails, because it finds no new trace."""
        self.capture(program='test -n "$MESA_VK_TRACE" || exit 3')
        note = f"the ordinary run ended with code 3, see {self.root / 'out/ordinary.log'}; the traces are fine"
        self.assertEqual(self.marks[-2:], [note, "the GPU is idle"])

    def test_a_bad_end_is_not_a_success(self):
        for reason, program in (
            ("still busy", "echo 99 > gpu_busy_percent"),
            ("ordinary run crashed", 'test -n "$MESA_VK_TRACE" || kill -SEGV $$'),
            ("ordinary run .*took too long", 'test -n "$MESA_VK_TRACE" || sleep 60'),
            ("ordinary run .*took too long", 'test -n "$MESA_VK_TRACE" || { sleep 60 & exit 0; }'),
        ):
            with self.subTest(program):
                self.fresh_host()
                with self.assertRaisesRegex(c.GuardError, reason):
                    self.capture("--limit", "1", program=program)
        for last, ordinary_runs in (("setting the clocks back to auto", 0), ("the GPU is idle", 1)):
            with self.subTest(last):
                self.fresh_host()
                late = mock.patch.object(c, "gpu_errors", lambda _, last=last: ["fault"] if last in self.marks else [])
                with late, self.assertRaisesRegex(c.GuardError, "fault"):
                    self.capture()
                self.assertEqual(sum("one ordinary run" in mark for mark in self.marks), ordinary_runs)

    def test_does_not_start_unprotected_or_beside_others(self):
        def disarm():
            (self.root / "state").write_text("inactive\n")

        def lose_the_guard():
            self.guard.close()

        def ask_the_guard_to_stop():
            (self.root / "guard").write_text("asked to stop\n")

        def end_the_guard():
            fcntl.flock(self.held("capture"), fcntl.LOCK_EX)

        def use_the_gpu():
            fcntl.flock(self.held("job"), fcntl.LOCK_EX)

        def force_the_clocks():
            (self.root / "power_dpm_force_performance_level").write_text("profile_peak\n")

        for prepare, reason in (
            (disarm, "not armed"),
            (lose_the_guard, "not armed"),
            (ask_the_guard_to_stop, "asked to stop"),
            (end_the_guard, "about to end"),
            (use_the_gpu, "another GPU job"),
            (force_the_clocks, "already forced to profile_peak"),
        ):
            with self.subTest(prepare.__name__):
                self.fresh_host()
                prepare()
                with self.assertRaisesRegex(c.GuardError, reason):
                    self.capture()
                self.assertEqual((self.kernel.changes, self.runs), ([], 0))

    def test_the_guard_can_leave_until_the_locks_are_ours(self):
        with (
            mock.patch.object(c, "require_guard", side_effect=[None, c.GuardError("not armed")]),
            self.assertRaisesRegex(c.GuardError, "not armed"),
        ):
            self.capture()
        self.assertEqual((self.kernel.changes, self.runs), ([], 0))

    def test_a_guard_that_is_asked_to_stop_gets_an_orderly_end(self):
        with self.assertRaisesRegex(c.GuardError, "asked to stop after 1 of 5 runs"):
            self.capture("--runs", "5", program='echo "asked to stop" > guard')
        self.assertEqual(self.runs, 1)
        self.assertEqual(self.kernel.changes, [STANDARD, AUTO])
        self.assertIn("the GPU is idle", self.marks)

    def held(self, name):
        file = (self.root / name).open("w")
        self.addCleanup(file.close)
        return file

    def test_the_guard_waits_for_the_whole_session(self):
        """guard.py ends only once it gets this lock."""
        self.capture(program="flock -n capture echo unprotected >> order; true")
        self.assertEqual((self.root / "order").read_text(), "")
        fcntl.flock(self.held("capture"), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_old_traces_are_not_taken_for_new_ones(self):
        (self.root / "out-001_old.rgp").write_bytes(rgp(1000))
        with self.assertRaisesRegex(c.GuardError, "in the way: .*out-001_old.rgp"):
            self.capture()
        self.assertEqual(self.runs, 0)

    def test_the_time_limit_ends_what_the_program_started_too(self):
        for end in ("wait", "exit 0"):
            with self.subTest(end):
                self.fresh_host()
                begun = time.monotonic()
                with self.assertRaisesRegex(c.GuardError, "took too long"):
                    self.capture("--limit", "0.5", program=f"sleep 60 & echo $! > child; {end}")
                self.assertLess(time.monotonic() - begun, 20)
                self.assert_dead(int((self.root / "child").read_text()))

    def assert_dead(self, pid):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                return
            if state == "Z":
                return
            time.sleep(0.02)
        self.fail(f"process {pid} is still alive")

    def test_an_interrupted_session_ends_the_program_and_the_clocks(self):
        def interrupt():
            while not (self.root / "child").exists() or not (self.root / "child").read_text().strip():
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGTERM)

        old = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        for number, handler in old.items():
            self.addCleanup(signal.signal, number, handler)
        threading.Thread(target=interrupt, daemon=True).start()
        args = self.args("--runs", "3", program="echo $$ > child; exec sleep 60")
        with (
            mock.patch.multiple(c, HOST=c.socket.gethostname(), parse_args=lambda: args),
            mock.patch("builtins.print") as printed,
        ):
            self.assertEqual(c.main(), 1)
        self.assertEqual(printed.call_args_list[-1].args, ("STOPPED: interrupted",))
        self.assertEqual(self.kernel.changes, [STANDARD, AUTO])
        self.assert_dead(int((self.root / "child").read_text()))

    def test_an_early_interruption_starts_nothing(self):
        c.SIGNALS.append(signal.SIGHUP)
        with self.assertRaisesRegex(c.GuardError, "interrupted"):
            self.capture("--pause", "60")
        self.assertEqual((self.kernel.changes, self.runs), ([STANDARD, AUTO], 0))

    def test_a_lost_terminal_changes_nothing(self):
        args = self.args()
        with (
            mock.patch.multiple(c, HOST=c.socket.gethostname(), parse_args=lambda: args),
            mock.patch.object(c.signal, "signal"),
            mock.patch("builtins.print", side_effect=BrokenPipeError),
        ):
            self.assertEqual(c.main(), 0)
        self.assertEqual(self.kernel.changes, [STANDARD, AUTO])

    def test_stops_when_the_guard_goes_away(self):
        with self.assertRaisesRegex(c.GuardError, "not armed"):
            self.capture("--runs", "5", program="echo inactive > state")
        self.assertEqual(self.runs, 1)

    def test_stops_at_the_first_problem(self):
        for program, error, reason in (
            ("", "amdgpu: page fault", "page fault"),
            ("exit 3", "", "program failed"),
            ("exec sleep 60", "", "program failed"),
            ("rm -f *.rgp", "", "no thread trace"),
            ("head -c 1500 trace > ${MESA_PROCESS_NAME}_submit2.rgp", "", "damaged"),
        ):
            with self.subTest(reason=reason, program=program):
                self.fresh_host()
                self.errors = [error] if error else []
                with self.assertRaisesRegex(c.GuardError, reason):
                    self.capture("--runs", "5", "--limit", "0.5", program=program)
                self.assertEqual(self.runs, 0 if error else 1)
                self.assertEqual(self.kernel.changes, [STANDARD, AUTO], "the clocks stay forced")
                self.assertIn("until one more GPU program has run", " ".join(self.marks), "the GPU cannot go idle")

    def test_clocks_that_do_not_change_are_an_error(self):
        with (
            mock.patch.object(c, "SET_CLOCKS", c.GET_CLOCKS),
            self.assertRaisesRegex(c.GuardError, "did not take"),
        ):
            self.capture()
        self.assertEqual(self.runs, 0)


class KernelInterfaceTest(unittest.TestCase):
    def test_the_requests_match_the_kernel_header(self):
        """The numbers of include/uapi/drm/amdgpu_drm.h, written out again on purpose."""
        requests = []

        def ioctl(_fd, number, data):
            requests.append((number, data.hex(" ", 4)))
            return struct.pack("4I", 9 if len(requests) == 1 else 1, 0, 0, 0)

        with mock.patch.object(c.fcntl, "ioctl", ioctl):
            clocks = c.Clocks("/dev/null")
            clocks.set("standard")
            clocks.close()
        self.assertEqual(
            requests,
            [
                (0xC0106442, "01000000 00000000 00000000 00000000"),  # ALLOC_CTX
                (0xC0106442, "06000000 01000000 09000000 00000000"),  # SET_STABLE_PSTATE, STANDARD
                (0xC0106442, "05000000 00000000 09000000 00000000"),  # GET_STABLE_PSTATE
            ],
        )
        with self.assertRaises(OSError):
            os.close(clocks.fd)


class MemoryTest(FakeHost):
    """Plays the service gpu-memory of the guard: a header, then a line every millisecond."""

    def setUp(self):
        super().setUp()
        self.sent = []  # the times of the lines, since the program left the file `began`; after 60 there is `enough`
        server = socket.socket(socket.AF_UNIX)
        self.addCleanup(server.close)
        server.bind(str(self.root / "socket"))
        server.listen()

        def serve():
            client, _ = server.accept()
            with client, contextlib.suppress(ConnectionError):
                client.sendall(b"ns,read,written\n")
                while True:
                    time.sleep(0.001)
                    now = time.monotonic_ns()
                    client.sendall(f"{now},5,7\n".encode())
                    if (self.root / "began").exists():
                        self.sent.append(now)
                        if len(self.sent) == 60:
                            (self.root / "enough").touch()

        threading.Thread(target=serve, daemon=True).start()

    def test_the_timeline_gets_the_traffic_of_its_own_time(self):
        before = time.monotonic_ns()
        trace = 'test -z "$MESA_GPU_TRACEFILE" || echo x > "$MESA_GPU_TRACEFILE"'
        # On a busy computer the samples are rare, so the program waits for them.
        self.capture(
            "--timeline", "--limit", "30", program=f"{trace}; touch began; until [ -e enough ]; do sleep 0.01; done"
        )
        header, *rows = (self.root / "out/memory.csv").read_text().splitlines()
        self.assertEqual(header, "ns,read,written")
        self.assertEqual({row.split(",", 1)[1] for row in rows}, {"5,7"})
        times = [int(row.split(",")[0]) for row in rows]
        self.assertEqual(times, sorted(times))
        self.assertTrue(before < times[0] < self.sent[1] and self.sent[50] < times[-1] < time.monotonic_ns())
        self.assertGreater(len(rows), 50)
        self.assertFalse([mark for mark in self.marks if "memory.csv" in mark])


class GuardLinkTest(unittest.TestCase):
    """What the guard expects, written out again on purpose."""

    def test_the_locks_and_the_watchdog_are_those_of_the_guard(self):
        shared = (guard_link.GUARD_LOCK, guard_link.CAPTURE_LOCK, guard_link.WATCHDOG_SYS)
        names = ["/run/gpu-guard/guard", "/run/gpu-guard/capture", "/sys/class/watchdog/watchdog0"]
        self.assertEqual([str(path) for path in shared], names)

    def test_a_message_has_what_the_receiver_reads(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(5)
            guard_link.Link("127.0.0.1", receiver.getsockname()[1]).send("mark", text="run 1 starts")
            message = json.loads(receiver.recv(4096))
        self.assertEqual(set(message), {"kind", "text", "seq", "boot_id", "session"})
        self.assertEqual((message["kind"], message["text"]), ("mark", "run 1 starts"))

    def test_a_desktop_that_is_gone_ends_no_capture(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        link = guard_link.Link("127.0.0.1", port)
        for _ in range(3):
            link.send("mark", text="still here")


class ParsingTest(unittest.TestCase):
    def test_only_lines_of_the_gpu_driver_count(self):
        asked = []

        def journal(*command):
            asked.extend(command)
            return "usb 1-1: odd\namdgpu: bad\n[drm] *ERROR* worse\n"

        with mock.patch.object(c, "command", journal):
            self.assertEqual(c.gpu_errors(10.9), ["amdgpu: bad", "[drm] *ERROR* worse"])
        self.assertIn("--since=@10", asked, "an error in the first second would be missed")

    def test_a_cut_off_trace_is_noticed(self):
        whole = rgp(1000, samples=5)
        self.assertEqual(c.contents(whole), (1000, 5))
        for cut in (0, 10, 20, 60, 770, 790, 1000, 1810, 1830, 1890, len(whole) - 1):
            with self.subTest(cut=cut):
                self.assertIsNone(c.contents(whole[:cut]))
                self.assertIsNone(c.contents(b"\0" * cut))
        self.assertIsNone(c.contents(rgp(-4)), "shorter than its own header")


class SummaryTest(unittest.TestCase):
    def test_adds_up_equal_dispatches_and_leaves_out_missing_ratios(self):
        table = """dispatch,shader,x,y,z,GPU active cycles,VRAM read size (bytes),VRAM write size (bytes),\
L0 cache hit ratio (%),L2 cache hit ratio (%)
1,short,1,1,1,1e6,0,0,nan,0
2,long,8,4,1,1e6,2e6,0,50,10
3,long,8,4,1,2e6,4e6,0,nan,30
"""
        with tempfile.NamedTemporaryFile("w", suffix=".csv") as file:
            file.write(table)
            file.flush()

            def lines(*options):
                command = [sys.executable, SUMMARY, file.name, *options]
                output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
                return [line.split() for line in output.splitlines()[1:-1]]

            longest = ["75.0", "2", "1.50", "3.00", "0.00", "50.00", "20.00", "7", "8x4x1", "long"]
            shortest = ["25.0", "1", "1.00", "0.00", "0.00", "nan", "0.00", "0", "1x1x1", "short"]
            self.assertEqual(lines(), [longest, shortest])
            self.assertEqual(lines("1"), [longest])

    def test_tells_whether_an_ordinary_run_waits_for_memory(self):
        """85 MB take 1 ms, a million cycles take 1.07 ms in a capture and 0.36 ms in an ordinary run."""
        table = """shader,x,y,z,GPU active cycles,VRAM read size (bytes),VRAM write size (bytes),\
L0 cache hit ratio (%),L2 cache hit ratio (%)
copies,1,1,1,1e6,40e6,45e6,0,0
computes,1,1,1,1e6,0,8.5e6,0,0
"""
        with tempfile.NamedTemporaryFile("w", suffix=".csv") as file:
            file.write(table)
            file.flush()
            command = [sys.executable, SUMMARY, file.name]
            *rows, total = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual([row.split()[7] for row in rows[1:]], ["280", "28"])
        self.assertEqual(total, "all 2: 2.1 ms in the capture at 938 MHz, about 1.4 ms in an ordinary run")


if __name__ == "__main__":
    unittest.main()
