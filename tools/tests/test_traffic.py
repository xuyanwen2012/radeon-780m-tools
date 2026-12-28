"""Tests for the tool that tells what a program moves to and from the memory of gpu-host."""

import contextlib
import io
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/gpu-counters"))

import traffic  # noqa: E402


class MovedTest(unittest.TestCase):
    def test_leaves_out_what_the_chip_moves_anyway(self) -> None:
        samples = [(1, 10, 2), (2, 10, 2), (3, 110, 2), (4, 60, 52), (5, 10, 2)]
        self.assertEqual(traffic.moved(samples, start=3, end=4), (150, 50))


def run(seconds: float, *clocks: tuple[float, float]) -> traffic.Run:
    """A run that starts at 0, with the clock in MHz at some of its seconds."""
    return traffic.Run(0, 0, 0, int(seconds * 1e9), [(int(when * 1e9), mhz) for when, mhz in clocks])


class ExtraClockTest(unittest.TestCase):
    def test_looks_only_at_the_repetitions_that_the_longer_run_has_more(self) -> None:
        many = run(3, (0.5, 800), (1.5, 1700), (2.2, 2799), (2.8, 2799), (3.1, 800))
        self.assertEqual(traffic.extra_clock(run(2), many), 2799)

    def test_a_longer_run_that_is_no_longer_tells_nothing(self) -> None:
        self.assertIsNone(traffic.extra_clock(run(2), run(1.9, (1, 2799))))


class TrafficTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.clock = self.folder / "freq1_input"
        self.clock.write_text("2799000000\n")
        changes = {
            "MEMORY": self.folder / "socket",
            "LOCK": self.folder / "lock",
            "QUIET": 0.05,
            "CLOCK": str(self.clock),
        }
        for name, value in changes.items():
            change = mock.patch.object(traffic, name, value)
            change.start()
            self.addCleanup(change.stop)

    def serve(self) -> None:
        """Plays memory.py: for every byte in the file `moved` 1 kB was read and 250 B written.

        `seen` holds the size that the last sample took into account: a program that waits for it is measured in
        full, however rare the samples are on a busy computer."""
        server = socket.socket(socket.AF_UNIX)
        self.addCleanup(server.close)
        server.bind(str(traffic.MEMORY))
        server.listen()
        moved, seen = self.folder / "moved", self.folder / "seen"
        moved.touch()

        def answer() -> None:
            with contextlib.suppress(OSError):
                while True:
                    client, _ = server.accept()
                    with client, contextlib.suppress(ConnectionError):
                        before = moved.stat().st_size
                        # With the header comes a sample from before the program.
                        client.sendall(f"ns,read,written\n{time.monotonic_ns()},0,0\n".encode())
                        while True:
                            time.sleep(0.001)
                            now = moved.stat().st_size
                            more = now - before
                            client.sendall(f"{time.monotonic_ns()},{more * 1000},{more * 250}\n".encode())
                            if more:
                                seen.write_text(str(now))
                            before = now

        threading.Thread(target=answer, daemon=True).start()

    def run_tool(self, *words: str) -> str:
        with mock.patch.object(sys, "argv", ["traffic.py", *words]), contextlib.redirect_stdout(io.StringIO()) as out:
            traffic.main()
        return out.getvalue()

    def test_tells_the_traffic_of_one_repetition(self) -> None:
        self.serve()
        moved, seen = self.folder / "moved", self.folder / "seen"
        program = f"""head -c {{}}000 /dev/zero >>{moved}
            until [ "$(cat {seen})" = "$(stat -c %s {moved})" ]; do sleep 0.01; done
            sleep 0.{{}}"""
        read, written, clock = self.run_tool("--times", "1", "9", "timeout", "30", "sh", "-c", program).splitlines()
        self.assertEqual(read.split(), "1.000 MB read in one of 8 repetitions".split())
        self.assertEqual(written.split(), "0.250 MB written in one of 8 repetitions".split())
        self.assertIn("2799 MHz was the clock meanwhile", clock)

    def test_warns_when_the_clock_was_not_up(self) -> None:
        self.serve()
        self.clock.write_text("1398000000\n")
        report = self.run_tool("--times", "1", "9", "sleep", "0.{}")
        self.assertIn("1398 MHz was the clock meanwhile", report)
        self.assertIn("The bytes may differ at the full clock", report)

    def test_says_when_the_guard_is_not_armed(self) -> None:
        with self.assertRaisesRegex(SystemExit, "is the guard armed"):
            self.run_tool("--times", "1", "2", "true", "{}")

    def test_a_program_that_fails_gives_no_number(self) -> None:
        self.serve()
        with self.assertRaisesRegex(SystemExit, "ended with code 3"):
            self.run_tool("--times", "1", "2", "sh", "-c", "exit 3; {}")

    def test_needs_a_place_for_the_number(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as problem:
            self.run_tool("--times", "1", "2", "true")
        self.assertIn("{} must stand where the program takes the number", problem.getvalue())
