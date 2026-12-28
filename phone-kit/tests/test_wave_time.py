"""wave_time.py: where the time of the waves goes."""

import os
import sys
import unittest
from pathlib import Path

os.environ["GPU_FACTS"] = str(Path(__file__).with_name("example-gpu.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyze"))

import wave_time as w

PLACE = Path(w.__file__).with_name("wave-time.events")


def dispatch(**changed):
    """Half of the time a load, a tenth a barrier, a fifth the busy vector unit."""
    row = dict.fromkeys(w.WAITS.values(), "0") | dict.fromkeys(w.BLOCKED.values(), "0")
    row |= {"submission": "1", "dispatch": "7", "shader": "s", "x": "4", "y": "4", "z": "1", "GPU cycles": "1000"}
    row |= {
        "Wave cycles": "24000",
        "Waiting": "16800",
        "Cannot issue": "6000",
        "Loads": "10",
        "Loads in flight": "2500",
    }
    row |= {"Waiting for loads": "12000", "Waiting at a barrier": "2400", "Waiting for something else": "2400"}
    row |= {"Waiting for an ALU result": "1200", "Cannot issue vector ALU": "4800"}
    return row | changed


class WaveTimeTest(unittest.TestCase):
    def test_the_parts_add_up(self):
        parts, error = w.wave_time([dispatch(), dispatch()])
        self.assertEqual(tuple(sorted(parts)), tuple(sorted(w.HEADINGS)))
        self.assertAlmostEqual(sum(parts.values()), 1)
        self.assertAlmostEqual(error, 0)
        self.assertAlmostEqual(parts["load"], 0.5)
        self.assertAlmostEqual(parts["result"], 0.05)
        self.assertAlmostEqual(parts["other"], 0.05)
        self.assertAlmostEqual(parts["VALU"], 0.2)
        self.assertAlmostEqual(parts["issue"], 0.1)

    def test_a_counter_that_lost_a_part_is_noticed(self):
        """12000 cycles counted with 13 bits: the sum of the waits no longer agrees with all waits."""
        _, line = w.summary([dispatch(**{"Waiting for loads": str(12000 % 8192)})])
        self.assertIn("WRONG", line)
        _, line = w.summary([dispatch()])
        self.assertNotIn("WRONG", line)

    def test_errors_of_two_dispatches_do_not_make_up_for_each_other(self):
        rows = [dispatch(**{"Waiting": str(16800 + change)}) for change in (4800, -4800)]
        self.assertAlmostEqual(w.wave_time(rows)[1], 0.2)

    def test_no_part_can_be_below_zero(self):
        """The second run counted more than the first one leaves room for."""
        self.assertAlmostEqual(w.wave_time([dispatch(**{"Cannot issue vector ALU": "9600"})])[1], 0.1)
        self.assertAlmostEqual(w.wave_time([dispatch(**{"Waiting for an ALU result": "4800"})])[1], 0.1)

    def test_line_of_a_shader(self):
        _, line = w.summary([dispatch()])
        self.assertEqual(line.split()[:4], ["100.0", "1", "2.0", "50.0"])  # share, count, 2 waves on each of 12 units
        self.assertEqual(line.split()[-3:], ["250", "4x4x1", "s"])

    def test_a_shader_without_loads_or_waves(self):
        _, line = w.summary([dispatch(Loads="0")])
        self.assertIn(" nan ", line)
        self.assertEqual(len(list(w.summary([dispatch(**{"Wave cycles": "0"})]))), 1)

    def test_the_events_have_the_names_that_the_tool_reads(self):
        names = [line.split("=")[0] for line in PLACE.read_text().splitlines() if not line.startswith("#")]
        needed = {
            w.CYCLES,
            w.WAVES,
            "Waiting",
            "Cannot issue",
            "Waiting for something else",
            "Waiting for an ALU result",
        }
        needed |= {*w.WAITS.values(), *w.BLOCKED.values(), "Loads", "Loads in flight"}
        self.assertEqual(set(names), needed)
        self.assertEqual(len(names), len(needed))


if __name__ == "__main__":
    unittest.main()
