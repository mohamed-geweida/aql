"""Phase 4a: byte-exact encodings, checked against the Intel manual / standard assemblers."""
import unittest

from aqlc.x64_encoder import (R8, R12, R14, R15, RAX, RBP, RCX, RDX, RSP, Asm, Mem, rip)


def enc(fn) -> str:
    a = Asm()
    fn(a)
    return a.finish().hex(" ").upper()


class TestEncoder(unittest.TestCase):
    def test_moves(self):
        self.assertEqual(enc(lambda a: a.mov(RAX, RCX)), "48 89 C8")                       # mov rax, rcx
        self.assertEqual(enc(lambda a: a.mov(R8, RAX)), "49 89 C0")                        # mov r8, rax
        self.assertEqual(enc(lambda a: a.mov(RAX, Mem(RBP, -8))), "48 8B 85 F8 FF FF FF")  # mov rax, [rbp-8]
        self.assertEqual(enc(lambda a: a.mov(Mem(RBP, -16), RCX)), "48 89 8D F0 FF FF FF")
        self.assertEqual(enc(lambda a: a.mov(Mem(RSP, 32), RAX)), "48 89 84 24 20 00 00 00")
        self.assertEqual(enc(lambda a: a.mov(RAX, Mem(R15, 0, RAX, 8))), "49 8B 04 C7")    # mov rax, [r15+rax*8]
        self.assertEqual(enc(lambda a: a.mov(Mem(R15, 0, RAX, 8), RCX)), "49 89 0C C7")
        self.assertEqual(enc(lambda a: a.mov(RAX, Mem(R14, 24))), "49 8B 86 18 00 00 00")

    def test_immediates(self):
        self.assertEqual(enc(lambda a: a.mov_imm(RAX, 1)), "48 C7 C0 01 00 00 00")
        self.assertEqual(enc(lambda a: a.mov_imm(RCX, -11)), "48 C7 C1 F5 FF FF FF")
        self.assertEqual(enc(lambda a: a.mov_imm(RAX, 0x4059000000000000)), "48 B8 00 00 00 00 00 00 59 40")
        self.assertEqual(enc(lambda a: a.alu_imm("cmp", RCX, -1)), "48 81 F9 FF FF FF FF")
        self.assertEqual(enc(lambda a: a.alu_imm("sub", RSP, 40)), "48 81 EC 28 00 00 00")

    def test_arithmetic(self):
        self.assertEqual(enc(lambda a: a.alu("add", RAX, RCX)), "48 01 C8")
        self.assertEqual(enc(lambda a: a.alu("sub", RAX, RCX)), "48 29 C8")
        self.assertEqual(enc(lambda a: a.alu("xor", R8, RCX)), "49 31 C8")
        self.assertEqual(enc(lambda a: a.alu("cmp", RAX, RCX)), "48 39 C8")
        self.assertEqual(enc(lambda a: a.imul(RAX, RCX)), "48 0F AF C1")
        self.assertEqual(enc(lambda a: a.cqo()), "48 99")
        self.assertEqual(enc(lambda a: a.idiv(RCX)), "48 F7 F9")
        self.assertEqual(enc(lambda a: a.neg(RAX)), "48 F7 D8")
        self.assertEqual(enc(lambda a: a.test(RDX, RDX)), "48 85 D2")
        self.assertEqual(enc(lambda a: a.shift_cl("shl", RAX)), "48 D3 E0")                 # shl rax, cl
        self.assertEqual(enc(lambda a: a.shift_cl("sar", RAX)), "48 D3 F8")                 # sar rax, cl

    def test_flags_and_bytes(self):
        self.assertEqual(enc(lambda a: a.setcc("e", RAX)), "0F 94 C0")                   # sete al
        self.assertEqual(enc(lambda a: a.setcc("np", RCX)), "0F 9B C1")                  # setnp cl
        self.assertEqual(enc(lambda a: a.and8(RAX, RCX)), "20 C8")                       # and al, cl
        self.assertEqual(enc(lambda a: a.movzx8(RAX, RAX)), "48 0F B6 C0")               # movzx rax, al
        self.assertEqual(enc(lambda a: a.movzx8(RCX, Mem(R12, 0))), "49 0F B6 8C 24 00 00 00 00")
        self.assertEqual(enc(lambda a: a.store8(Mem(RDX, 0, RAX, 1), RCX)), "88 0C 02")  # mov [rdx+rax], cl

    def test_sse(self):
        self.assertEqual(enc(lambda a: a.movq_to_xmm(0, RAX)), "66 48 0F 6E C0")         # movq xmm0, rax
        self.assertEqual(enc(lambda a: a.movq_from_xmm(RAX, 0)), "66 48 0F 7E C0")       # movq rax, xmm0
        self.assertEqual(enc(lambda a: a.sse("addsd", 0, 1)), "F2 0F 58 C1")
        self.assertEqual(enc(lambda a: a.sse("divsd", 0, 1)), "F2 0F 5E C1")
        self.assertEqual(enc(lambda a: a.sse("sqrtsd", 0, 0)), "F2 0F 51 C0")
        self.assertEqual(enc(lambda a: a.cvtsi2sd(0, RAX)), "F2 48 0F 2A C0")
        self.assertEqual(enc(lambda a: a.cvttsd2si(RAX, 0)), "F2 48 0F 2C C0")
        self.assertEqual(enc(lambda a: a.ucomisd(0, 1)), "66 0F 2E C1")

    def test_stack_and_jumps(self):
        self.assertEqual(enc(lambda a: (a.push(RBP), a.pop(R15), a.ret())), "55 41 5F C3")

        def loop(a):
            a.label("top")
            a.jmp("top")
        self.assertEqual(enc(loop), "E9 FB FF FF FF")                                    # jmp to itself: -5

        def fwd(a):
            a.jcc("e", "end")
            a.call("end")
            a.label("end")
        self.assertEqual(enc(fwd), "0F 84 05 00 00 00 E8 00 00 00 00")

    def test_rip_relocation(self):
        a = Asm()
        a.call_mem(rip("ExitProcess"))
        a.mov(RAX, rip("heap_next"))
        self.assertEqual(a.finish().hex(" ").upper(), "FF 15 00 00 00 00 48 8B 05 00 00 00 00")
        self.assertEqual(a.relocs, [(2, "ExitProcess"), (9, "heap_next")])

    def test_listing(self):
        a = Asm()
        a.mov(RAX, RCX)
        self.assertIn("48 89 C8", a.format_listing())
        self.assertIn("mov rax, rcx", a.format_listing())


if __name__ == "__main__":
    unittest.main()
