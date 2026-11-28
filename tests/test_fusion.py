"""Element-wise chains are fused into one loop (Phase 9f): `a * b + a - b` makes no temporary
arrays. Fusion must not change a single bit: the program built with fusion switched off prints
exactly the same, in the interpreter and as an .exe, including the runtime shape errors."""
import os
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_data import BUILD  # noqa: E402
from test_run import ROOT, compile_tac  # noqa: E402

from aqlc.codegen_x64 import build_exe  # noqa: E402
from aqlc.interpreter import run  # noqa: E402
from aqlc.ir import FuncGen  # noqa: E402

with open(os.path.join(ROOT, "tests", "programs", "fusion.aql"), encoding="utf-8") as fh:
    PROGRAM = fh.read()


def outputs(name: str) -> list[tuple[bytes, int]]:
    tac = compile_tac(PROGRAM)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        interpreted = run(tac)
    finally:
        os.chdir(cwd)
    exe = os.path.join(BUILD, name + ".exe")
    build_exe(tac, exe)
    r = subprocess.run([exe], capture_output=True, cwd=ROOT, timeout=60)
    return [interpreted, (r.stdout, r.returncode)], tac


@unittest.skipUnless(os.name == "nt", "native .exe files run on Windows only")
class TestFusion(unittest.TestCase):
    def test_fused_equals_separate_operations(self):
        os.makedirs(BUILD, exist_ok=True)
        fused, tac = outputs("fusion_on")
        with mock.patch.object(FuncGen, "fusible", lambda self, e: False):
            separate, plain = outputs("fusion_off")
        calls = lambda prog: sum(1 for i in prog.functions["main"].code if i.op == "call" and "__ew" in str(i.a1))  # noqa: E731
        self.assertEqual(calls(tac), 0)                   # every chain in main was fused...
        self.assertGreater(calls(plain), 10)              # ...which otherwise needs these calls
        self.assertEqual(fused[0], fused[1])              # interpreter == .exe
        self.assertEqual(fused, separate)                 # fused == separate, bit for bit
        self.assertEqual(fused[0][1], 1)
        self.assertTrue(fused[0][0].endswith(
            b"runtime error line 12: cannot add matrix[150,2] + matrix[3,2] (shapes differ)\n"), fused[0][0][-200:])


if __name__ == "__main__":
    unittest.main()
