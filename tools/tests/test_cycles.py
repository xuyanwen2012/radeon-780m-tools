"""Tests for the tool that times a piece of GLSL on gpu-host: no GPU here, so only the shaders it writes."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import which

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/gpu-counters"))

import cycles  # noqa: E402


class ShaderTest(unittest.TestCase):
    def test_declares_only_what_the_code_uses(self) -> None:
        text = cycles.shader("f = fma(f, g, h);", copies=3, wave=32, setup="")
        self.assertEqual(text.count("f = fma(f, g, h);"), 3)
        for name, wanted in {"f": True, "g": True, "h": True, "i": False, "u": False, "c": False}.items():
            with self.subTest(name):
                self.assertEqual(cycles.declarations()[name] in text, wanted)

    def test_results_must_be_there_before_the_clock_is_read(self) -> None:
        text = cycles.shader("c = coopMatMulAdd(a, b, c); u += 1;", copies=1, wave=64, setup="")
        self.assertIn("if (int(u) == 77 || int(a[0]) == 77 || int(b[0]) == 77 || int(c[0]) == 77)", text)

    def test_the_setup_can_use_variables_too(self) -> None:
        text = cycles.shader("k = k * 3.0;", copies=2, wave=32, setup="float k = g;")
        self.assertIn(cycles.declarations()["g"], text)

    @unittest.skipUnless(which("glslc"), "needs glslc")
    def test_all_variables_compile(self) -> None:
        code = " ".join(f"{name} = {name};" for name in cycles.declarations()) + " u = table[u] + data[v];"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "all.comp")
            source.write_text(cycles.shader(code, copies=2, wave=64, setup="uint more = w;"))
            command = ["glslc", "--target-env=vulkan1.3", str(source), "-o", "/dev/null"]
            done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(done.stderr, "")
