"""shader_stats.py of gpu-host's gpu-counters: what it makes of the driver's numbers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gpu-counters"))

import shader_stats as s


class WavesTest(unittest.TestCase):
    def test_no_simd_holds_more_than_its_16_waves(self):
        """As the driver gave them for 16, 16, 96 and 56 registers. A SIMD has 1024, or 512 for waves of 64 threads."""
        for threads, driver, waves in (("32", "16", "16"), ("64", "32", "16"), ("64", "10", "5"), ("64", "18", "9")):
            with self.subTest(threads=threads, driver=driver):
                row = {"subgroup size": threads, "Subgroups per SIMD": driver}
                self.assertEqual(s.waves_per_simd(row), waves)


if __name__ == "__main__":
    unittest.main()
