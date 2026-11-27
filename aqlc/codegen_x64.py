"""TAC -> x86-64 machine code (Phase 4c), following the Windows x64 calling convention.

Simple and exact (SPEC "Registers"): every TAC variable and temporary has an 8-byte stack
slot at [rbp - 8k]. Each TAC instruction loads its operands into scratch registers
(RAX, RCX, RDX, R8 / XMM0, XMM1), computes, and stores the result back to its slot.
Floats are kept as their 64-bit patterns, so a float constant is just `mov rax, <bits>`.
Fixed registers: R15 = heap base (a heap address n means byte R15 + 8n, exactly like the
interpreter's cell numbers), R14 = main's frame (globals are main's slots: [r14 - 8k]).

Calls follow the Windows x64 ABI: arguments 1-4 in RCX RDX R8 R9 (ints) or XMM0-3 (floats),
the rest on the stack above a 32-byte shadow space; result in RAX or XMM0; RSP is 16-byte
aligned at every call.

A few routines are written directly in machine code: program start (stdout handle,
VirtualAlloc of the 64 MB heap), putc (buffered output, flushed with WriteFile), exit
(flush + ExitProcess), and the out-of-memory / stack-overflow messages.
"""
from __future__ import annotations

import struct

from .interpreter import HEAP_CELLS, HEAP_START, MAX_DEPTH
from .ir import Instr, TacFunction, TacProgram
from .regalloc import allocate
from .x64_encoder import R8, R9, R12, R13, R14, R15, RAX, RBP, RCX, RDX, RSP, Asm, Mem, rip

INT_ARGS = [RCX, RDX, R8, R9]
BUF_SIZE = 4096
DATA = {"stdout": 0, "heap_next": 8, "depth": 16, "buf_len": 24, "exit_code": 32, "written": 40, "buf": 64}
DATA_SIZE = 64 + BUF_SIZE
MESSAGES = {"msg_oom": b"runtime error: out of memory\n", "msg_overflow": b"runtime error: stack overflow\n"}
ICMP = {"i<": "l", "i<=": "le", "i>": "g", "i>=": "ge", "i==": "e", "i!=": "ne"}
FARITH = {"f+": "addsd", "f-": "subsd", "f*": "mulsd", "f/": "divsd"}
IARITH = {"i+": "add", "i-": "sub"}


def float_bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


class FunctionGen:
    def __init__(self, cg: CodeGen, fn: TacFunction, index: int, regs: dict[str, int]) -> None:
        self.cg = cg
        self.a = cg.a
        self.fn = fn
        self.prefix = f"{index}."
        self.regs = regs                                  # variable -> register (linear scan)
        self.saved = sorted(set(regs.values()))           # callee-saved registers to preserve
        self.slots: dict[str, int] = {}
        for r in self.saved:
            self.slot(f"%save{r}")
        for p in fn.params:
            self.slot(p)
        max_stack_args = 0
        for ins in fn.code:
            for x in self.names_in(ins):
                self.slot(x)
            if ins.op == "call":
                max_stack_args = max(max_stack_args, ins.a2 - 4)
        size = 8 * len(self.slots) + 32 + 8 * max_stack_args
        self.frame = (size + 15) // 16 * 16
        self.pending: list[object] = []

    @staticmethod
    def names_in(ins: Instr) -> list[str]:
        out = []
        if ins.op not in ("label", "goto", "call"):
            for x in (ins.a1, ins.a2):
                if isinstance(x, str) and x[0] != "@":
                    out.append(x)
        if ins.op not in ("label", "goto", "iffalse") and ins.res is not None:
            out.append(ins.res)
        return out

    def slot(self, name: str) -> None:
        if name not in self.slots and name not in self.regs:
            self.slots[name] = -8 * (len(self.slots) + 1)

    # ---- operands: a variable lives in its register (if allocated) or its stack slot ----

    def load(self, reg: int, x: object) -> None:
        if isinstance(x, float):
            self.a.mov_imm(reg, float_bits(x))
            off, n, text = self.a.listing[-1]                 # show the float value in --asm
            self.a.listing[-1] = (off, n, f"{text}  ; {x!r}")
        elif isinstance(x, int):
            self.a.mov_imm(reg, x)
        elif x[0] == "@":
            self.a.mov(reg, Mem(R14, self.cg.main_slots[x[1:]]))
        elif x in self.regs:
            if self.regs[x] != reg:
                self.a.mov(reg, self.regs[x])
        else:
            self.a.mov(reg, Mem(RBP, self.slots[x]))

    def store(self, name: str, reg: int) -> None:
        if name in self.regs:
            if self.regs[name] != reg:
                self.a.mov(self.regs[name], reg)
        else:
            self.a.mov(Mem(RBP, self.slots[name]), reg)

    def local(self, label: str) -> str:
        return self.prefix + label

    def fresh(self) -> str:
        self.cg.n_labels += 1
        return f"{self.prefix}_{self.cg.n_labels}"

    # ---- function ----

    def generate(self) -> None:
        a, fn = self.a, self.fn
        a.label("fn:" + fn.name)
        a.push(RBP)
        a.mov(RBP, RSP)
        remaining = self.frame
        while remaining > 4096:                           # touch each new stack page in order
            a.alu_imm("sub", RSP, 4096)
            a.mov(Mem(RSP, 0), RAX)
            remaining -= 4096
        a.alu_imm("sub", RSP, remaining)
        for r in self.saved:
            a.mov(Mem(RBP, self.slots[f"%save{r}"]), r)
        if fn.name == "main":
            a.mov(R14, RBP)
        for i, (p, kind) in enumerate(zip(fn.params, fn.param_kinds)):
            if i < 4:
                if kind == "f":
                    a.movq_from_xmm(RAX, i)
                    self.store(p, RAX)
                else:
                    self.store(p, INT_ARGS[i])
            else:
                a.mov(RAX, Mem(RBP, 48 + 8 * (i - 4)))    # above return address + shadow space
                self.store(p, RAX)
        if fn.name != "main":
            ok = self.fresh()
            a.mov(RAX, rip("depth"))
            a.alu_imm("add", RAX, 1)
            a.mov(rip("depth"), RAX)
            a.alu_imm("cmp", RAX, MAX_DEPTH)
            a.jcc("le", ok)
            a.call("rt_overflow")
            a.label(ok)
        for ins in fn.code:
            self.instr(ins)

    def epilogue(self) -> None:
        a = self.a
        if self.fn.name != "main":
            a.mov(RCX, rip("depth"))
            a.alu_imm("sub", RCX, 1)
            a.mov(rip("depth"), RCX)
        for r in self.saved:
            a.mov(r, Mem(RBP, self.slots[f"%save{r}"]))
        a.mov(RSP, RBP)
        a.pop(RBP)
        a.ret()

    # ---- instructions ----

    def instr(self, ins: Instr) -> None:
        a = self.a
        op = ins.op
        if op == "=":
            self.load(RAX, ins.a1)
            self.store(ins.res, RAX)
        elif op in IARITH or op == "i*":
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            if op == "i*":
                a.imul(RAX, RCX)
            else:
                a.alu(IARITH[op], RAX, RCX)
            self.store(ins.res, RAX)
        elif op in ("i//", "i%"):
            self.floor_divide(ins)
        elif op in ICMP:
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.alu("cmp", RAX, RCX)
            a.setcc(ICMP[op], RAX)
            a.movzx8(RAX, RAX)
            self.store(ins.res, RAX)
        elif op in FARITH:
            self.load_floats(ins)
            a.sse(FARITH[op], 0, 1)
            a.movq_from_xmm(RAX, 0)
            self.store(ins.res, RAX)
        elif op in ("f<", "f<=", "f>", "f>=", "f==", "f!="):
            self.float_compare(ins)
        elif op == "ineg":
            self.load(RAX, ins.a1)
            a.neg(RAX)
            self.store(ins.res, RAX)
        elif op == "not":
            self.load(RAX, ins.a1)
            a.alu_imm("xor", RAX, 1)
            self.store(ins.res, RAX)
        elif op == "fneg":                                # flip the sign bit
            self.load(RAX, ins.a1)
            a.mov_imm(RCX, -2 ** 63)
            a.alu("xor", RAX, RCX)
            self.store(ins.res, RAX)
        elif op == "itof":
            self.load(RAX, ins.a1)
            a.cvtsi2sd(0, RAX)
            a.movq_from_xmm(RAX, 0)
            self.store(ins.res, RAX)
        elif op == "ftoi":
            self.load(RAX, ins.a1)
            a.movq_to_xmm(0, RAX)
            a.cvttsd2si(RAX, 0)
            self.store(ins.res, RAX)
        elif op == "sqrt":
            self.load(RAX, ins.a1)
            a.movq_to_xmm(0, RAX)
            a.sse("sqrtsd", 0, 0)
            a.movq_from_xmm(RAX, 0)
            self.store(ins.res, RAX)
        elif op in ("load", "loadi"):
            self.load(RAX, ins.a1)
            a.mov(RAX, Mem(R15, 0, RAX, 8))
            self.store(ins.res, RAX)
        elif op in ("store", "storei"):
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.mov(Mem(R15, 0, RAX, 8), RCX)
        elif op == "alloc":
            ok = self.fresh()
            a.mov(RAX, rip("heap_next"))
            self.load(RCX, ins.a1)
            a.mov(RDX, RAX)
            a.alu("add", RDX, RCX)
            a.alu_imm("cmp", RDX, HEAP_CELLS)
            a.jcc("le", ok)
            a.call("rt_oom")
            a.label(ok)
            a.mov(rip("heap_next"), RDX)
            self.store(ins.res, RAX)
        elif op == "putc":
            self.load(RCX, ins.a1)
            a.call("rt_putc")
        elif op == "exit":
            self.load(RCX, ins.a1)
            a.call("rt_exit")
        elif op == "label":
            a.label(self.local(ins.res))
        elif op == "goto":
            a.jmp(self.local(ins.res))
        elif op == "iffalse":
            self.load(RAX, ins.a1)
            a.test(RAX, RAX)
            a.jcc("e", self.local(ins.res))
        elif op == "param":
            self.pending.append(ins.a1)
        elif op == "call":
            self.call(ins)
        elif op == "return":
            if ins.a1 is not None:
                self.load(RAX, ins.a1)
                if self.fn.ret_kind == "f":
                    a.movq_to_xmm(0, RAX)
            self.epilogue()
        else:
            raise AssertionError(f"no native code for TAC op {op}")

    def load_floats(self, ins: Instr) -> None:
        self.load(RAX, ins.a1)
        self.load(RCX, ins.a2)
        self.a.movq_to_xmm(0, RAX)
        self.a.movq_to_xmm(1, RCX)

    def float_compare(self, ins: Instr) -> None:
        """ucomisd sets ZF/PF/CF; 'unordered' (a nan) sets all three, so every test below is
        false for nan except !=, like Python."""
        a, op = self.a, ins.op
        self.load_floats(ins)
        if op in ("f<", "f<="):
            a.ucomisd(1, 0)                               # b vs a: a < b  <=>  b above a
            a.setcc("a" if op == "f<" else "ae", RAX)
        elif op in ("f>", "f>="):
            a.ucomisd(0, 1)
            a.setcc("a" if op == "f>" else "ae", RAX)
        elif op == "f==":
            a.ucomisd(0, 1)
            a.setcc("e", RAX)
            a.setcc("np", RCX)
            a.and8(RAX, RCX)
        else:
            a.ucomisd(0, 1)
            a.setcc("ne", RAX)
            a.setcc("p", RCX)
            a.or8(RAX, RCX)
        a.movzx8(RAX, RAX)
        self.store(ins.res, RAX)

    def floor_divide(self, ins: Instr) -> None:
        """idiv rounds toward zero; Aql rounds toward minus infinity (SPEC Phase 3 default 2).
        x // -1 is done with neg, because idiv faults on minimum-int / -1."""
        a = self.a
        is_div = ins.op == "i//"
        normal, fixed, done = self.fresh(), self.fresh(), self.fresh()
        self.load(RAX, ins.a1)
        self.load(RCX, ins.a2)
        a.alu_imm("cmp", RCX, -1)
        a.jcc("ne", normal)
        if is_div:
            a.neg(RAX)
        else:
            a.mov_imm(RAX, 0)
        a.jmp(done)
        a.label(normal)
        a.cqo()
        a.idiv(RCX)                                       # rax = quotient, rdx = remainder
        a.test(RDX, RDX)
        a.jcc("e", fixed)
        a.mov(R8, RDX)
        a.alu("xor", R8, RCX)                             # remainder and divisor signs differ?
        a.jcc("ns", fixed)
        if is_div:
            a.alu_imm("sub", RAX, 1)
        else:
            a.alu("add", RDX, RCX)
        a.label(fixed)
        if not is_div:
            a.mov(RAX, RDX)
        a.label(done)
        self.store(ins.res, RAX)

    def call(self, ins: Instr) -> None:
        a = self.a
        callee = self.cg.prog.functions[ins.a1]
        n = ins.a2
        args = self.pending[len(self.pending) - n:]
        del self.pending[len(self.pending) - n:]
        for i, (arg, kind) in enumerate(zip(args, callee.param_kinds)):
            if i < 4:
                if kind == "f":
                    self.load(RAX, arg)
                    a.movq_to_xmm(i, RAX)
                else:
                    self.load(INT_ARGS[i], arg)
            else:
                self.load(RAX, arg)
                a.mov(Mem(RSP, 32 + 8 * (i - 4)), RAX)
        a.call("fn:" + callee.name)
        if ins.res is not None:
            if callee.ret_kind == "f":
                a.movq_from_xmm(RAX, 0)
            self.store(ins.res, RAX)


class CodeGen:
    def __init__(self, prog: TacProgram, regalloc: bool = True) -> None:
        self.prog = prog
        self.regalloc = regalloc
        self.a = Asm()
        self.n_labels = 0
        self.main_slots: dict[str, int] = {}

    def generate(self) -> tuple[bytes, list[tuple[int, str]], int, bytes, dict[str, int]]:
        a = self.a
        self.startup()
        self.support_routines()
        # globals that functions read (as @name) must stay in main's stack slots
        read_as_global = set()
        for fn in self.prog.functions.values():
            for ins in fn.code:
                for x in (ins.a1, ins.a2):
                    if isinstance(x, str) and x.startswith("@"):
                        read_as_global.add(x[1:])
        gens = []
        for i, fn in enumerate(self.prog.functions.values()):
            regs = allocate(fn, read_as_global if fn.name == "main" else set()) if self.regalloc else {}
            gens.append(FunctionGen(self, fn, i, regs))
        self.main_slots = gens[0].slots
        self.max_frame = max(g.frame for g in gens)
        for g in gens:
            g.generate()
        text = a.finish()
        rdata = b""
        rdata_symbols = {}
        for sym, msg in MESSAGES.items():
            rdata_symbols[sym] = len(rdata)
            rdata += msg
        return text, a.relocs, a.labels["start"], rdata, rdata_symbols

    def startup(self) -> None:
        a = self.a
        a.label("start")
        a.alu_imm("sub", RSP, 40)                         # shadow space; aligns RSP to 16
        a.mov_imm(RCX, -11)                               # STD_OUTPUT_HANDLE
        a.call_mem(rip("GetStdHandle"))
        a.mov(rip("stdout"), RAX)
        a.mov_imm(RCX, 0)                                 # VirtualAlloc(NULL, size, COMMIT|RESERVE, RW)
        a.mov_imm(RDX, HEAP_CELLS * 8)
        a.mov_imm(R8, 0x3000)
        a.mov_imm(R9, 4)
        a.call_mem(rip("VirtualAlloc"))
        a.mov(R15, RAX)
        a.mov_imm(RAX, HEAP_START)
        a.mov(rip("heap_next"), RAX)
        a.call("fn:main")
        a.mov_imm(RCX, 0)
        a.call("rt_exit")

    def support_routines(self) -> None:
        a = self.a
        a.label("rt_flush")                               # WriteFile(stdout, buf, len, &written, NULL)
        a.alu_imm("sub", RSP, 56)
        a.mov(RCX, rip("stdout"))
        a.lea(RDX, rip("buf"))
        a.mov(R8, rip("buf_len"))
        a.lea(R9, rip("written"))
        a.mov_imm(RAX, 0)
        a.mov(Mem(RSP, 32), RAX)
        a.call_mem(rip("WriteFile"))
        a.mov_imm(RAX, 0)
        a.mov(rip("buf_len"), RAX)
        a.alu_imm("add", RSP, 56)
        a.ret()

        a.label("rt_putc")                                # buf[buf_len++] = cl; flush when full
        a.mov(RAX, rip("buf_len"))
        a.lea(RDX, rip("buf"))
        a.store8(Mem(RDX, 0, RAX, 1), RCX)
        a.alu_imm("add", RAX, 1)
        a.mov(rip("buf_len"), RAX)
        a.alu_imm("cmp", RAX, BUF_SIZE)
        a.jcc("l", "rt_putc_done")
        a.alu_imm("sub", RSP, 8)
        a.call("rt_flush")
        a.alu_imm("add", RSP, 8)
        a.label("rt_putc_done")
        a.ret()

        a.label("rt_exit")                                # flush, then ExitProcess(rcx)
        a.mov(rip("exit_code"), RCX)
        a.alu_imm("sub", RSP, 40)
        a.call("rt_flush")
        a.mov(RCX, rip("exit_code"))
        a.call_mem(rip("ExitProcess"))

        for label, sym in (("rt_oom", "msg_oom"), ("rt_overflow", "msg_overflow")):
            a.label(label)
            a.lea(R12, rip(sym))
            a.mov_imm(R13, len(MESSAGES[sym]))
            a.jmp("rt_fatal")
        a.label("rt_fatal")                               # print [r12 .. r12+r13), exit 1
        a.alu_imm("sub", RSP, 40)
        a.label("rt_fatal_loop")
        a.movzx8(RCX, Mem(R12, 0))
        a.call("rt_putc")
        a.alu_imm("add", R12, 1)
        a.alu_imm("sub", R13, 1)
        a.jcc("ne", "rt_fatal_loop")
        a.mov_imm(RCX, 1)
        a.call("rt_exit")


def build_exe(prog: TacProgram, path: str, regalloc: bool = True) -> str:
    """Generate code and link `path`. Returns the --asm listing.
    regalloc=False keeps every value in its stack slot (the Phase 4 code generator)."""
    from .pe_writer import IMAGE_BASE, SECTION_ALIGN, STACK_RESERVE, write_pe
    cg = CodeGen(prog, regalloc)
    text, relocs, entry, rdata, rdata_symbols = cg.generate()
    # enough stack for MAX_DEPTH nested calls of the largest frame (+ return address and rbp),
    # so the depth limit always triggers before Windows runs out of stack
    reserve = max(STACK_RESERVE, MAX_DEPTH * (cg.max_frame + 16) + (1 << 20))
    linked = write_pe(path, text, relocs, entry, rdata, rdata_symbols, DATA_SIZE, DATA, reserve)
    return cg.a.format_listing(IMAGE_BASE + SECTION_ALIGN, linked)
