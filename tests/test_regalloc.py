"""Phase 6 stretch: liveness, live intervals, linear-scan allocation."""
import unittest

from aqlc.ir import Instr, TacFunction
from aqlc.regalloc import POOL, allocate, live_intervals


def fn(code: list[Instr], params: list[str] | None = None) -> TacFunction:
    return TacFunction("f", params or [], code)


class TestRegalloc(unittest.TestCase):
    def test_straight_line_intervals(self):
        f = fn([Instr("=", 1, None, "a"),          # 0
                Instr("i+", "a", 2, "b"),          # 1
                Instr("i*", "b", "b", "c"),        # 2
                Instr("return", "c")])             # 3
        self.assertEqual(live_intervals(f), {"a": (0, 1), "b": (1, 2), "c": (2, 3)})

    def test_loop_keeps_variable_live_across_back_edge(self):
        # i = 0; L1: t = i < 10; if_false t goto L2; i = i + 1; goto L1; L2: return 0
        f = fn([Instr("=", 0, None, "i"), Instr("label", res="L1"), Instr("i<", "i", 10, "t"),
                Instr("iffalse", "t", None, "L2"), Instr("i+", "i", 1, "i"), Instr("goto", res="L1"),
                Instr("label", res="L2"), Instr("return", 0)])
        start, end = live_intervals(f)["i"]
        self.assertEqual(start, 0)
        self.assertGreaterEqual(end, 5)                 # live up to the goto (needed at the loop top)

    def test_spill_when_out_of_registers(self):
        n = len(POOL) + 2
        code = [Instr("=", k, None, f"v{k}") for k in range(n)]
        total = "v0"
        for k in range(1, n):
            code.append(Instr("i+", total, f"v{k}", f"s{k}"))
            total = f"s{k}"
        code.append(Instr("return", total))
        regs = allocate(fn(code), set())
        live_at_once = [f"v{k}" for k in range(n)]
        in_regs = [v for v in live_at_once if v in regs]
        self.assertEqual(set(regs.values()), set(POOL))     # every register gets used ...
        self.assertLess(len(in_regs), n)                    # ... and some variables are spilled to the stack
        for a in regs:                                  # no two overlapping intervals share a register
            for b in regs:
                if a < b and regs[a] == regs[b]:
                    ia, ib = live_intervals(fn(code))[a], live_intervals(fn(code))[b]
                    self.assertTrue(ia[1] < ib[0] or ib[1] < ia[0], (a, b))

    def test_excluded_names_stay_in_memory(self):
        f = fn([Instr("=", 1, None, "g"), Instr("return", "g")])
        self.assertEqual(allocate(f, {"g"}), {})


if __name__ == "__main__":
    unittest.main()
