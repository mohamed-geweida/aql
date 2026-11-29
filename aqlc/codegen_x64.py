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
from .x64_encoder import (R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, Asm,
                          Mem, rip)

INT_ARGS = [RCX, RDX, R8, R9]
BUF_SIZE = 4096                     # output buffer for putc
PATH_MAX = 512                      # file names (bytes, zero-terminated)
IOBUF = 65536                       # file read/write chunk
CHUNK = 2 * 1024 * 1024             # heap cells committed at a time (16 MB)
DATA = {"stdout": 0, "heap_next": 8, "depth": 16, "buf_len": 24, "exit_code": 32, "written": 40,
        "committed": 48, "got": 56, "cpu": 64, "threads": 72, "buf": 80, "pathbuf": 80 + BUF_SIZE,
        "iobuf": 80 + BUF_SIZE + PATH_MAX}
DATA_SIZE = 80 + BUF_SIZE + PATH_MAX + IOBUF
CPU_AVX, CPU_FMA = 1, 2                 # bits of the "cpu" variable, set at start-up (Phase 9a)
EW_SSE = ("addsd", "subsd", "mulsd", "divsd")     # rt_ewk: op 0 + 1 - 2 * 3 / (Phase 9f)
EW_VEX = ("vaddpd", "vsubpd", "vmulpd", "vdivpd")
# rt_ewk's locals (below its 3 saved registers) and arrays (above 48 bytes of call space): one 8-slot
# block and one handle per thread
EWK_X, EWK_Y, EWK_Q, EWK_N, EWK_KIND = range(-32, -72, -8)
EWK_THREADS = 32                        # at most; "threads" (set at start-up) says how many
EWK_MIN_WORK = 131_072                  # elements; fewer: one thread (starting threads costs more)
EWK_BLOCKS = 48
EWK_HANDLES = EWK_BLOCKS + 64 * EWK_THREADS
EWK_FRAME = 48 + 72 * EWK_THREADS + 40  # call space, blocks, handles, locals (rsp 16-aligned)
# rt_mmk's local variables, below its 6 saved registers (rbp-relative), and its arrays (rsp-relative,
# above the 48 bytes of outgoing-call space): one 8-slot parameter block and one handle per thread
MMK_A, MMK_B, MMK_C, MMK_R, MMK_K, MMK_COLS, MMK_R4, MMK_CW, MMK_T = range(-56, -128, -8)
MMK_THREADS = 32                        # at most; "threads" (set at start-up) says how many
MMK_MIN_WORK = 2_000_000                # r*k*c below this: one thread (starting threads costs more)
MMK_BLOCKS = 48
MMK_HANDLES = MMK_BLOCKS + 64 * MMK_THREADS
MMK_FRAME = 48 + 72 * MMK_THREADS + 96  # call space, blocks, handles, locals (16-aligned)
# rt_mmk_part's local variables (rbp-relative) and xmm6..xmm11 save area (6 x 16 bytes)
PART_A, PART_B, PART_C, PART_K, PART_COLS, PART_CW, PART_I, PART_I1, PART_J = range(-56, -128, -8)
PART_JB, PART_JE, PART_KL = -128, -136, -144     # cache blocking (Phase 9f): column panel, t-slice length
PART_XMM = -256
MMK_KC = 128                            # t slice: a 4-row piece of a (4 x 128 x 8 bytes) stays in L1
MMK_NC = 256                            # column panel: b's 128 x 256 piece (256 KB) stays in L2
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
        elif op == "loadb":                               # one byte at byte address a1 (packed strings)
            self.load(RAX, ins.a1)
            a.movzx8(RAX, Mem(R15, 0, RAX, 1))
            self.store(ins.res, RAX)
        elif op == "storeb":
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.store8(Mem(R15, 0, RAX, 1), RCX)
        elif op in ("store", "storei"):
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.mov(Mem(R15, 0, RAX, 8), RCX)
        elif op == "alloc":                               # rt_alloc commits heap memory as needed
            self.load(RCX, ins.a1)
            a.call("rt_alloc")
            self.store(ins.res, RAX)
        elif op in ("readf", "cmdline", "writef"):        # file / command-line routines (Phase 8d)
            if op != "cmdline":
                self.load(RCX, ins.a1)
            if op == "writef":
                self.load(RDX, ins.a2)
            a.call("rt_" + op)
            self.store(ins.res, RAX)
        elif op in ("ishl", "ishr"):
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.shift_cl("shl" if op == "ishl" else "sar", RAX)
            self.store(ins.res, RAX)
        elif op in ("iand", "ior", "ixor"):
            self.load(RAX, ins.a1)
            self.load(RCX, ins.a2)
            a.alu(op[1:], RAX, RCX)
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
        if ins.a1 in ("__mmk", "__ewk"):                  # the kernels: native rt_mmk, rt_ewk
            n = 6 if ins.a1 == "__mmk" else 5
            args = self.pending[len(self.pending) - n:]
            del self.pending[len(self.pending) - n:]
            for i, arg in enumerate(args):
                if i < 4:
                    self.load(INT_ARGS[i], arg)
                else:
                    self.load(RAX, arg)
                    a.mov(Mem(RSP, 32 + 8 * (i - 4)), RAX)
            a.call("rt_mmk" if n == 6 else "rt_ewk")
            return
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
    def __init__(self, prog: TacProgram, regalloc: bool = True, cpu: int | None = None, fast: bool = False) -> None:
        self.prog = prog
        self.regalloc = regalloc
        self.cpu = cpu                                    # tests only: force the CPU features
        self.fast = fast                                  # -Ofast: FMA kernel (not bit-exact)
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
        a.mov_imm(RCX, 0)                                 # VirtualAlloc(NULL, 4 GB, MEM_RESERVE, RW):
        a.mov_imm(RDX, HEAP_CELLS * 8)                    # address space only; rt_alloc commits chunks
        a.mov_imm(R8, 0x2000)
        a.mov_imm(R9, 4)
        a.call_mem(rip("VirtualAlloc"))
        a.mov(R15, RAX)
        a.mov_imm(RAX, HEAP_START)
        a.mov(rip("heap_next"), RAX)
        self.detect_cpu()
        self.count_threads()
        a.call("fn:main")
        a.mov_imm(RCX, 0)
        a.call("rt_exit")

    def support_routines(self) -> None:
        a = self.a
        self.heap_routines()
        self.file_routines()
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
        self.matmul_kernel()
        self.elementwise_kernel()

    def count_threads(self) -> None:
        """threads = the logical processors Windows reports (GetSystemInfo: SYSTEM_INFO's
        dwNumberOfProcessors at offset 32; its low byte, 0 meaning 256 or more), at most MMK_THREADS."""
        a = self.a
        a.alu_imm("sub", RSP, 64)
        a.lea(RCX, Mem(RSP, 16))
        a.call_mem(rip("GetSystemInfo"))
        a.movzx8(RAX, Mem(RSP, 48))
        a.alu_imm("add", RSP, 64)
        a.alu_imm("cmp", RAX, MMK_THREADS)
        a.jcc("g", "threads_most")
        a.test(RAX, RAX)
        a.jcc("ne", "threads_store")
        a.label("threads_most")
        a.mov_imm(RAX, MMK_THREADS)
        a.label("threads_store")
        a.mov(rip("threads"), RAX)

    def detect_cpu(self) -> None:
        """cpu = AVX (1) if the CPU has AVX and the OS saves ymm registers (CPUID.1:ECX bits 27, 28;
        XGETBV XCR0 bits 1, 2), + FMA (2) if it also has FMA3 (bit 12). Otherwise 0: SSE2 only."""
        a = self.a
        if self.cpu is not None:                          # tests: force a path (e.g. 0 = SSE2)
            a.mov_imm(R10, self.cpu)
            a.mov(rip("cpu"), R10)
            return
        a.mov_imm(RAX, 1)
        a.mov_imm(RCX, 0)
        a.cpuid()
        a.mov(R8, RCX)
        a.mov(R9, R8)
        a.alu_imm("and", R9, 0x18000000)
        a.alu_imm("cmp", R9, 0x18000000)
        a.jcc("ne", "cpu_done")
        a.mov_imm(RCX, 0)
        a.xgetbv()
        a.alu_imm("and", RAX, 6)
        a.alu_imm("cmp", RAX, 6)
        a.jcc("ne", "cpu_done")
        a.mov_imm(R10, CPU_AVX)
        a.alu_imm("and", R8, 0x1000)
        a.jcc("e", "cpu_store")
        a.mov_imm(R10, CPU_AVX | CPU_FMA)
        a.label("cpu_store")
        a.mov(rip("cpu"), R10)
        a.label("cpu_done")

    def matmul_kernel(self) -> None:
        """rt_mmk(a, b, q, r, k, c): q[r,c] = a[r,k] @ b[k,c] (heap addresses; elements from +2).
        Exact: every element is s = 0.0, then s = s + a[i,t] * b[t,j] for t = 0, 1, ... in order, as
        the interpreter does, so results are bit-identical. Speed: several independent elements at
        once (blocks of 4 rows: 8 columns with AVX, 4 with SSE2), and for big products the block rows
        are shared out to up to MMK_THREADS threads; leftover rows and columns one element at a time.
        With -Ofast (and an FMA CPU) the blocks use fused multiply-add instead (not bit-exact)."""
        a = self.a
        loc = lambda off: Mem(RBP, off)                   # noqa: E731
        blk = lambda t, slot: Mem(RSP, MMK_BLOCKS + 64 * t + 8 * slot)   # noqa: E731
        a.label("rt_mmk")
        a.push(RBP)
        a.mov(RBP, RSP)
        for r in (RBX, RSI, RDI, R12, R13, R14):
            a.push(r)
        a.alu_imm("sub", RSP, MMK_FRAME)
        for reg, off in ((RCX, MMK_A), (RDX, MMK_B), (R8, MMK_C)):   # cell address -> byte address
            a.lea(RAX, Mem(R15, 16, reg, 8))
            a.mov(loc(off), RAX)
        a.mov(loc(MMK_R), R9)
        a.mov(RAX, Mem(RBP, 48))
        a.mov(loc(MMK_K), RAX)
        a.mov(RAX, Mem(RBP, 56))
        a.mov(loc(MMK_COLS), RAX)
        a.mov(RAX, loc(MMK_R))
        a.alu_imm("and", RAX, -4)
        a.mov(loc(MMK_R4), RAX)                           # rows done in blocks of 4
        a.mov(RAX, loc(MMK_COLS))                         # columns done in blocks: 8 (AVX) or 4 (SSE2)
        a.mov(RCX, rip("cpu"))
        a.alu_imm("and", RCX, CPU_AVX)
        a.jcc("e", "rt_mmk_cw4")
        a.alu_imm("and", RAX, -8)
        a.jmp("rt_mmk_cw")
        a.label("rt_mmk_cw4")
        a.alu_imm("and", RAX, -4)
        a.label("rt_mmk_cw")
        a.mov(loc(MMK_CW), RAX)
        # threads: 1, or up to MMK_THREADS when r*k*c is big and there are at least 2 row blocks
        a.mov_imm(RBX, 1)
        a.mov(RAX, loc(MMK_R))
        a.mov(RCX, loc(MMK_K))
        a.imul(RAX, RCX)
        a.mov(RCX, loc(MMK_COLS))
        a.imul(RAX, RCX)
        a.alu_imm("cmp", RAX, MMK_MIN_WORK)
        a.jcc("l", "rt_mmk_split")
        a.cqo()                                           # r10 = work / MMK_MIN_WORK: no thread gets less
        a.mov_imm(RCX, MMK_MIN_WORK)
        a.idiv(RCX)
        a.mov(R10, RAX)
        a.mov(RAX, loc(MMK_R4))                           # rbx = number of row blocks
        a.mov_imm(RCX, 4)
        a.cqo()
        a.idiv(RCX)
        a.mov(RBX, RAX)
        a.mov(RCX, rip("threads"))
        a.alu("cmp", RBX, RCX)
        a.jcc("le", "rt_mmk_few")
        a.mov(RBX, RCX)
        a.label("rt_mmk_few")
        a.alu("cmp", RBX, R10)
        a.jcc("le", "rt_mmk_split")
        a.mov(RBX, R10)
        a.label("rt_mmk_split")
        a.alu_imm("cmp", RBX, 1)
        a.jcc("ge", "rt_mmk_split_ok")
        a.mov_imm(RBX, 1)
        a.label("rt_mmk_split_ok")
        a.mov(loc(MMK_T), RBX)
        # rows per thread = ceil(row blocks / threads) * 4
        a.mov(RAX, loc(MMK_R4))
        a.mov_imm(RCX, 4)
        a.cqo()
        a.idiv(RCX)
        a.alu("add", RAX, RBX)
        a.alu_imm("sub", RAX, 1)
        a.cqo()
        a.idiv(RBX)
        a.alu("add", RAX, RAX)
        a.alu("add", RAX, RAX)
        a.mov(R14, RAX)                                   # r14 = rows per thread
        # fill one parameter block per thread: a, b, q, k, c, cw, first row, end row
        a.mov_imm(RSI, 0)                                 # rsi = thread number
        a.mov_imm(RDI, 0)                                 # rdi = its first row
        a.label("rt_mmk_fill")
        a.alu("cmp", RSI, RBX)
        a.jcc("ge", "rt_mmk_filled")
        a.mov(RDX, RSI)
        for _ in range(6):                                # rdx = rsi * 64: the block's offset
            a.alu("add", RDX, RDX)
        a.lea(R8, Mem(RSP, MMK_BLOCKS, RDX, 1))
        for slot, off in enumerate((MMK_A, MMK_B, MMK_C, MMK_K, MMK_COLS, MMK_CW)):
            a.mov(RAX, loc(off))
            a.mov(Mem(R8, 8 * slot), RAX)
        a.mov(Mem(R8, 48), RDI)
        a.alu("add", RDI, R14)
        a.mov(RAX, loc(MMK_R4))
        a.alu("cmp", RDI, RAX)
        a.jcc("le", "rt_mmk_end_ok")
        a.mov(RDI, RAX)
        a.label("rt_mmk_end_ok")
        a.mov(Mem(R8, 56), RDI)
        a.alu_imm("add", RSI, 1)
        a.jmp("rt_mmk_fill")
        a.label("rt_mmk_filled")
        # start threads 1..T-1 (CreateThread(NULL, 0, rt_mmk_part, &block, 0, NULL)); run block 0 here
        a.mov_imm(RSI, 1)
        a.label("rt_mmk_start")
        a.alu("cmp", RSI, RBX)
        a.jcc("ge", "rt_mmk_started")
        a.mov(RDX, RSI)
        for _ in range(6):
            a.alu("add", RDX, RDX)
        a.lea(R9, Mem(RSP, MMK_BLOCKS, RDX, 1))
        a.mov_imm(RCX, 0)
        a.mov_imm(RDX, 0)
        a.lea_label(R8, "rt_mmk_part")
        a.mov_imm(RAX, 0)
        a.mov(Mem(RSP, 32), RAX)
        a.mov(Mem(RSP, 40), RAX)
        a.call_mem(rip("CreateThread"))
        a.mov(Mem(RSP, MMK_HANDLES, RSI, 8), RAX)
        a.test(RAX, RAX)
        a.jcc("ne", "rt_mmk_next_start")
        a.mov(RDX, RSI)                                   # no thread: do that part here
        for _ in range(6):
            a.alu("add", RDX, RDX)
        a.lea(RCX, Mem(RSP, MMK_BLOCKS, RDX, 1))
        a.call("rt_mmk_part")
        a.label("rt_mmk_next_start")
        a.alu_imm("add", RSI, 1)
        a.jmp("rt_mmk_start")
        a.label("rt_mmk_started")
        a.lea(RCX, blk(0, 0))
        a.call("rt_mmk_part")
        a.mov_imm(RSI, 1)                                 # wait for the others, close their handles
        a.label("rt_mmk_wait")
        a.alu("cmp", RSI, RBX)
        a.jcc("ge", "rt_mmk_rest")
        a.mov(RCX, Mem(RSP, MMK_HANDLES, RSI, 8))
        a.test(RCX, RCX)
        a.jcc("e", "rt_mmk_next_wait")
        a.mov_imm(RDX, -1)                                # INFINITE
        a.call_mem(rip("WaitForSingleObject"))
        a.mov(RCX, Mem(RSP, MMK_HANDLES, RSI, 8))
        a.call_mem(rip("CloseHandle"))
        a.label("rt_mmk_next_wait")
        a.alu_imm("add", RSI, 1)
        a.jmp("rt_mmk_wait")
        a.label("rt_mmk_rest")                            # columns cw..c of the block rows, then rows r4..r
        a.mov(R12, loc(MMK_K))                            # r12 = k*8, r11 = c*8 (for rt_mmk_rect)
        for _ in range(3):
            a.alu("add", R12, R12)
        a.mov(R11, loc(MMK_COLS))
        for _ in range(3):
            a.alu("add", R11, R11)
        a.mov_imm(R8, 0)
        a.mov(R9, loc(MMK_R4))
        a.mov(R10, loc(MMK_CW))
        a.call("rt_mmk_rect")
        a.mov(R8, loc(MMK_R4))
        a.mov(R9, loc(MMK_R))
        a.mov_imm(R10, 0)
        a.call("rt_mmk_rect")
        a.alu_imm("add", RSP, MMK_FRAME)
        for r in (R14, R13, R12, RDI, RSI, RBX):
            a.pop(r)
        a.pop(RBP)
        a.ret()

        # rt_mmk_rect: rows r8..r9, columns r10..c, one element at a time (uses rt_mmk's frame)
        a.label("rt_mmk_rect")
        a.label("rt_mmk_rect_i")
        a.alu("cmp", R8, R9)
        a.jcc("ge", "rt_mmk_rect_done")
        a.mov(R14, R10)
        a.label("rt_mmk_rect_j")
        a.mov(RAX, loc(MMK_COLS))
        a.alu("cmp", R14, RAX)
        a.jcc("ge", "rt_mmk_rect_next")
        a.mov(RSI, R8)
        a.imul(RSI, R12)
        a.mov(RAX, loc(MMK_A))
        a.alu("add", RSI, RAX)                            # rsi = &a[i, 0]
        a.mov(RAX, loc(MMK_B))
        a.lea(RDI, Mem(RAX, 0, R14, 8))                   # rdi = &b[0, j]
        a.pd("xorpd", 0, 0)                               # s = 0.0
        a.mov(RCX, loc(MMK_K))
        a.test(RCX, RCX)
        a.jcc("e", "rt_mmk_rect_store")
        a.label("rt_mmk_rect_t")
        a.movsd_load(1, Mem(RSI))
        a.movsd_load(2, Mem(RDI))
        a.sse("mulsd", 1, 2)
        a.sse("addsd", 0, 1)
        a.alu_imm("add", RSI, 8)
        a.alu("add", RDI, R11)
        a.alu_imm("sub", RCX, 1)
        a.jcc("ne", "rt_mmk_rect_t")
        a.label("rt_mmk_rect_store")
        a.mov(RDX, R8)
        a.imul(RDX, R11)
        a.mov(RAX, loc(MMK_C))
        a.alu("add", RDX, RAX)
        a.lea(RDX, Mem(RDX, 0, R14, 8))
        a.movsd_store(Mem(RDX), 0)
        a.alu_imm("add", R14, 1)
        a.jmp("rt_mmk_rect_j")
        a.label("rt_mmk_rect_next")
        a.alu_imm("add", R8, 1)
        a.jmp("rt_mmk_rect_i")
        a.label("rt_mmk_rect_done")
        a.ret()

        # rt_mmk_part(block): the 4-row blocks of rows block[6]..block[7] (also a thread's start)
        a.label("rt_mmk_part")
        a.push(RBP)
        a.mov(RBP, RSP)
        for r in (RBX, RSI, RDI, R12, R13, R14):
            a.push(r)
        a.alu_imm("sub", RSP, -PART_XMM - 48)
        for i in range(6):                                # xmm6..xmm11 are callee-saved (Windows x64)
            a.movupd_store(Mem(RBP, PART_XMM + 16 * i), 6 + i)
        for slot, off in enumerate((PART_A, PART_B, PART_C, PART_K, PART_COLS, PART_CW, PART_I, PART_I1)):
            a.mov(RAX, Mem(RCX, 8 * slot))
            a.mov(loc(off), RAX)
        a.mov(R12, loc(PART_K))                           # r12 = k*8: one row of a, in bytes
        for _ in range(3):
            a.alu("add", R12, R12)
        a.lea(R13, Mem(R12, 0, R12, 2))                   # r13 = 3 rows of a
        a.mov(R11, loc(PART_COLS))                        # r11 = c*8: one row of b and q
        for _ in range(3):
            a.alu("add", R11, R11)
        a.mov(RAX, rip("cpu"))
        a.alu_imm("and", RAX, CPU_AVX)
        a.jcc("e", "rt_mmk_sse")
        if self.fast:                                     # -Ofast: fused multiply-add when the CPU has it
            a.mov(RAX, rip("cpu"))
            a.alu_imm("and", RAX, CPU_FMA)
            a.jcc("e", "rt_mmk_avx")
            self.mmk_blocks("fma", 8)
            a.vzeroupper()
            a.jmp("rt_mmk_part_done")
            a.label("rt_mmk_avx")
        self.mmk_blocks("avx", 8)
        a.vzeroupper()
        a.jmp("rt_mmk_part_done")
        a.label("rt_mmk_sse")
        self.mmk_blocks("sse", 4)
        a.label("rt_mmk_part_done")
        for i in range(6):
            a.movupd_load(6 + i, Mem(RBP, PART_XMM + 16 * i))
        a.mov_imm(RAX, 0)
        a.alu_imm("add", RSP, -PART_XMM - 48)
        for r in (R14, R13, R12, RDI, RSI, RBX):
            a.pop(r)
        a.pop(RBP)
        a.ret()

    def elementwise_kernel(self) -> None:
        """rt_ewk(x, y, q, n, kind): q[i] = x[i] (op) y[i] for kind = op, x[i] (op) y[0] for op + 4,
        y[0] (op) x[i] for op + 8 (op 0 + 1 - 2 * 3 /; cell addresses of the first elements). Each
        element is one IEEE operation with the operands in the same order as the scalar code, so the
        bits equal the interpreter's. Big arrays (EWK_MIN_WORK elements or more) are cut into EWK_THREADS
        slices run by threads (writing fresh memory is the slow part); rt_ewk_part does one slice."""
        a = self.a
        loc = lambda off: Mem(RBP, off)                   # noqa: E731
        block = lambda j, slot: Mem(RSP, EWK_BLOCKS + 64 * j + 8 * slot)   # noqa: E731
        a.label("rt_ewk")
        a.push(RBP)
        a.mov(RBP, RSP)
        for r in (RBX, RSI, RDI):
            a.push(r)
        a.alu_imm("sub", RSP, EWK_FRAME)
        for reg, off in ((RCX, EWK_X), (RDX, EWK_Y), (R8, EWK_Q)):   # cell address -> byte address
            a.lea(RAX, Mem(R15, 0, reg, 8))
            a.mov(loc(off), RAX)
        a.mov(loc(EWK_N), R9)
        a.mov(RAX, Mem(RBP, 48))                          # kind: the 5th argument
        a.mov(loc(EWK_KIND), RAX)
        a.mov_imm(RBX, 1)                                 # rbx = threads
        a.alu_imm("cmp", R9, EWK_MIN_WORK)
        a.jcc("l", "rt_ewk_one_thread")
        a.mov(RBX, rip("threads"))
        a.label("rt_ewk_one_thread")
        a.mov(RAX, R9)                                    # rsi = slice = ceil(n / threads), a multiple of 4
        a.alu("add", RAX, RBX)
        a.alu_imm("sub", RAX, 1)
        a.cqo()
        a.idiv(RBX)
        a.alu_imm("add", RAX, 3)
        a.alu_imm("and", RAX, -4)
        a.mov(RSI, RAX)
        a.mov_imm(RDI, 0)                                 # rdi = slice number, r11 = its first element
        a.mov_imm(R11, 0)
        a.label("rt_ewk_fill")
        a.alu("cmp", RDI, RBX)
        a.jcc("ge", "rt_ewk_filled")
        a.mov(RDX, RDI)
        for _ in range(6):                                # rdx = rdi * 64: the block's offset
            a.alu("add", RDX, RDX)
        a.lea(R8, Mem(RSP, EWK_BLOCKS, RDX, 1))
        for slot, off in ((0, EWK_X), (1, EWK_Y), (2, EWK_Q), (5, EWK_KIND)):
            a.mov(RAX, loc(off))
            a.mov(Mem(R8, 8 * slot), RAX)
        for slot in (3, 4):                               # first and end element, at most n
            a.mov(RAX, R11)
            a.mov(RCX, loc(EWK_N))
            a.alu("cmp", RAX, RCX)
            a.jcc("le", f"rt_ewk_fill_{slot}")
            a.mov(RAX, RCX)
            a.label(f"rt_ewk_fill_{slot}")
            a.mov(Mem(R8, 8 * slot), RAX)
            if slot == 3:
                a.alu("add", R11, RSI)
        a.alu_imm("add", RDI, 1)
        a.jmp("rt_ewk_fill")
        a.label("rt_ewk_filled")
        # start threads 1..T-1 (CreateThread(NULL, 0, rt_ewk_part, &block, 0, NULL)); run slice 0 here
        a.mov_imm(RSI, 1)
        a.label("rt_ewk_start")
        a.alu("cmp", RSI, RBX)
        a.jcc("ge", "rt_ewk_started")
        a.mov(RDX, RSI)
        for _ in range(6):
            a.alu("add", RDX, RDX)
        a.lea(R9, Mem(RSP, EWK_BLOCKS, RDX, 1))
        a.mov_imm(RCX, 0)
        a.mov_imm(RDX, 0)
        a.lea_label(R8, "rt_ewk_part")
        a.mov_imm(RAX, 0)
        a.mov(Mem(RSP, 32), RAX)
        a.mov(Mem(RSP, 40), RAX)
        a.call_mem(rip("CreateThread"))
        a.mov(Mem(RSP, EWK_HANDLES, RSI, 8), RAX)
        a.test(RAX, RAX)
        a.jcc("ne", "rt_ewk_next_start")
        a.mov(RDX, RSI)                                   # no thread: do that slice here
        for _ in range(6):
            a.alu("add", RDX, RDX)
        a.lea(RCX, Mem(RSP, EWK_BLOCKS, RDX, 1))
        a.call("rt_ewk_part")
        a.label("rt_ewk_next_start")
        a.alu_imm("add", RSI, 1)
        a.jmp("rt_ewk_start")
        a.label("rt_ewk_started")
        a.lea(RCX, block(0, 0))
        a.call("rt_ewk_part")
        a.mov_imm(RSI, 1)                                 # wait for the others, close their handles
        a.label("rt_ewk_wait")
        a.alu("cmp", RSI, RBX)
        a.jcc("ge", "rt_ewk_done")
        a.mov(RCX, Mem(RSP, EWK_HANDLES, RSI, 8))
        a.test(RCX, RCX)
        a.jcc("e", "rt_ewk_next_wait")
        a.mov_imm(RDX, -1)                                # INFINITE
        a.call_mem(rip("WaitForSingleObject"))
        a.mov(RCX, Mem(RSP, EWK_HANDLES, RSI, 8))
        a.call_mem(rip("CloseHandle"))
        a.label("rt_ewk_next_wait")
        a.alu_imm("add", RSI, 1)
        a.jmp("rt_ewk_wait")
        a.label("rt_ewk_done")
        a.alu_imm("add", RSP, EWK_FRAME)
        for r in (RDI, RSI, RBX):
            a.pop(r)
        a.pop(RBP)
        a.ret()

        # rt_ewk_part(block): elements first..end of one slice; block = x, y, q, first, end, kind (byte
        # addresses). Also a thread's start routine, so it keeps the callee-saved registers and returns 0.
        a.label("rt_ewk_part")
        a.mov(RDX, Mem(RCX, 8))
        a.mov(R8, Mem(RCX, 16))
        a.mov(RAX, Mem(RCX, 24))                          # rax = i
        a.mov(R9, Mem(RCX, 32))
        a.mov(R10, Mem(RCX, 40))
        a.mov(RCX, Mem(RCX, 0))
        for kind in range(12):
            a.alu_imm("cmp", R10, kind)
            a.jcc("e", f"rt_ewk_{kind}")
        a.jmp("rt_ewk_part_end")
        for kind in range(12):
            op, mode = kind % 4, kind // 4
            p = f"rt_ewk_{kind}_"
            a.label(f"rt_ewk_{kind}")
            a.mov(R11, rip("cpu"))
            a.alu_imm("and", R11, CPU_AVX)
            a.jcc("e", p + "one")
            a.mov(R11, R9)
            a.alu_imm("sub", R11, 3)                      # 4 at a time while i + 4 <= end
            if mode > 0:
                a.vbroadcast(1, Mem(RDX))
            a.label(p + "four")
            a.alu("cmp", RAX, R11)
            a.jcc("ge", p + "rest")
            a.vload(0, Mem(RCX, 0, RAX, 8))
            if mode == 0:
                a.vload(1, Mem(RDX, 0, RAX, 8))
            if mode == 2:
                a.vop(EW_VEX[op], 0, 1, 0)
            else:
                a.vop(EW_VEX[op], 0, 0, 1)
            a.vstore(Mem(R8, 0, RAX, 8), 0)
            a.alu_imm("add", RAX, 4)
            a.jmp(p + "four")
            a.label(p + "rest")
            a.vzeroupper()
            a.label(p + "one")
            a.alu("cmp", RAX, R9)
            a.jcc("ge", "rt_ewk_part_end")
            a.movsd_load(0, Mem(RCX, 0, RAX, 8))
            if mode == 0:
                a.movsd_load(1, Mem(RDX, 0, RAX, 8))
            else:
                a.movsd_load(1, Mem(RDX))
            if mode == 2:
                a.sse(EW_SSE[op], 1, 0)
                a.movsd_store(Mem(R8, 0, RAX, 8), 1)
            else:
                a.sse(EW_SSE[op], 0, 1)
                a.movsd_store(Mem(R8, 0, RAX, 8), 0)
            a.alu_imm("add", RAX, 1)
            a.jmp(p + "one")
        a.label("rt_ewk_part_end")
        a.mov_imm(RAX, 0)
        a.ret()

    def mmk_blocks(self, kind: str, width: int) -> None:
        """Rows PART_I..PART_I1 in blocks of 4 rows x `width` columns: 8 accumulator registers
        (2 per row). Cache blocking (Phase 9f): columns in panels of MMK_NC and t in slices of MMK_KC,
        so the part of b in use (MMK_KC x MMK_NC) stays in the core's L2 cache. The first slice starts
        every sum at 0.0, later slices reload the partial sums from q and go on adding in t order: the
        same additions as one pass, so the same bits. Uses rt_mmk_part's frame; rbx = first t of the
        slice, r14 = i."""
        a = self.a
        loc = lambda off: Mem(RBP, off)                   # noqa: E731
        p = f"rt_mmk_{kind}_"
        vector = kind != "sse"
        lane = 32 if vector else 16                       # bytes per register
        a.mov_imm(RAX, 0)
        a.mov(loc(PART_JB), RAX)
        a.label(p + "jb")                                 # column panel jb..je
        a.mov(RAX, loc(PART_JB))
        a.mov(RDX, loc(PART_CW))
        a.alu("cmp", RAX, RDX)
        a.jcc("ge", p + "done")
        a.alu_imm("add", RAX, MMK_NC)
        a.alu("cmp", RAX, RDX)
        a.jcc("le", p + "je")
        a.mov(RAX, RDX)
        a.label(p + "je")
        a.mov(loc(PART_JE), RAX)
        a.mov_imm(RBX, 0)
        a.label(p + "kb")                                 # t slice rbx..rbx+kl (once when k = 0)
        a.mov(RAX, loc(PART_K))
        a.alu("cmp", RBX, RAX)
        a.jcc("l", p + "kl")
        a.test(RBX, RBX)
        a.jcc("ne", p + "next_jb")
        a.label(p + "kl")
        a.alu("sub", RAX, RBX)
        a.alu_imm("cmp", RAX, MMK_KC)
        a.jcc("le", p + "kl_ok")
        a.mov_imm(RAX, MMK_KC)
        a.label(p + "kl_ok")
        a.mov(loc(PART_KL), RAX)
        a.mov(R14, loc(PART_I))
        a.label(p + "i")
        a.mov(RDX, loc(PART_I1))
        a.alu("cmp", R14, RDX)
        a.jcc("ge", p + "next_kb")
        a.mov(RAX, loc(PART_JB))
        a.mov(loc(PART_J), RAX)
        a.label(p + "j")
        a.mov(RAX, loc(PART_J))
        a.mov(RDX, loc(PART_JE))
        a.alu("cmp", RAX, RDX)
        a.jcc("ge", p + "next_i")
        a.mov(RSI, R14)
        a.imul(RSI, R12)
        a.mov(RAX, loc(PART_A))
        a.alu("add", RSI, RAX)
        a.lea(RSI, Mem(RSI, 0, RBX, 8))                   # rsi = &a[i, t0]
        a.mov(RDI, RBX)
        a.imul(RDI, R11)
        a.mov(RAX, loc(PART_B))
        a.alu("add", RDI, RAX)
        a.mov(RAX, loc(PART_J))
        a.lea(RDI, Mem(RDI, 0, RAX, 8))                   # rdi = &b[t0, j]
        a.test(RBX, RBX)
        a.jcc("ne", p + "reload")
        for acc in range(8):                              # first slice: every sum starts at 0.0
            if vector:
                a.vop("vxorpd", acc, acc, acc)
            else:
                a.pd("xorpd", acc, acc)
        a.jmp(p + "go")
        a.label(p + "reload")                             # later slices: the partial sums so far
        a.mov(RDX, R14)
        a.imul(RDX, R11)
        a.mov(RAX, loc(PART_C))
        a.alu("add", RDX, RAX)
        a.mov(RAX, loc(PART_J))
        a.lea(RDX, Mem(RDX, 0, RAX, 8))                   # rdx = &q[i, j]
        for row in range(4):
            for half in range(2):
                if vector:
                    a.vload(2 * row + half, Mem(RDX, lane * half))
                else:
                    a.movupd_load(2 * row + half, Mem(RDX, lane * half))
            a.alu("add", RDX, R11)
        a.label(p + "go")
        a.mov(RCX, loc(PART_KL))
        a.test(RCX, RCX)
        a.jcc("e", p + "store")
        a.label(p + "t")
        rows = [Mem(RSI), Mem(RSI, 0, R12, 1), Mem(RSI, 0, R12, 2), Mem(RSI, 0, R13, 1)]
        if vector:
            a.vload(8, Mem(RDI))
            a.vload(9, Mem(RDI, lane))
        else:
            a.movupd_load(8, Mem(RDI))
            a.movupd_load(9, Mem(RDI, lane))
        for row, m in enumerate(rows):                    # acc = acc + a[i,t] * b[t, j..]
            for half in range(2):
                acc = 2 * row + half
                if kind == "fma":
                    if half == 0:
                        a.vbroadcast(10, m)
                    a.vop("vfmadd231pd", acc, 10, 8 + half)
                elif vector:
                    if half == 0:
                        a.vbroadcast(10, m)
                    a.vop("vmulpd", 11, 10, 8 + half)
                    a.vop("vaddpd", acc, acc, 11)
                else:
                    if half == 0:
                        a.movsd_load(10, m)
                        a.pd("unpcklpd", 10, 10)
                    a.pd("movapd", 11, 10)
                    a.pd("mulpd", 11, 8 + half)
                    a.pd("addpd", acc, 11)
        a.alu_imm("add", RSI, 8)
        a.alu("add", RDI, R11)
        a.alu_imm("sub", RCX, 1)
        a.jcc("ne", p + "t")
        a.label(p + "store")
        a.mov(RDX, R14)
        a.imul(RDX, R11)
        a.mov(RAX, loc(PART_C))
        a.alu("add", RDX, RAX)
        a.mov(RAX, loc(PART_J))
        a.lea(RDX, Mem(RDX, 0, RAX, 8))                   # rdx = &q[i, j]
        for row in range(4):
            for half in range(2):
                if vector:
                    a.vstore(Mem(RDX, lane * half), 2 * row + half)
                else:
                    a.movupd_store(Mem(RDX, lane * half), 2 * row + half)
            a.alu("add", RDX, R11)
        a.mov(RAX, loc(PART_J))
        a.alu_imm("add", RAX, width)
        a.mov(loc(PART_J), RAX)
        a.jmp(p + "j")
        a.label(p + "next_i")
        a.alu_imm("add", R14, 4)
        a.jmp(p + "i")
        a.label(p + "next_kb")
        a.alu_imm("add", RBX, MMK_KC)
        a.jmp(p + "kb")
        a.label(p + "next_jb")
        a.mov(RAX, loc(PART_JE))
        a.mov(loc(PART_JB), RAX)
        a.jmp(p + "jb")
        a.label(p + "done")

    def heap_routines(self) -> None:
        """rt_alloc: rcx = cells wanted -> rax = address (cell number). The 4 GB heap is only
        reserved at start; committed grows in CHUNK-cell steps with VirtualAlloc(MEM_COMMIT)."""
        a = self.a
        a.label("rt_alloc")
        a.alu_imm("sub", RSP, 56)                         # entry RSP = 8 mod 16 -> aligned for calls
        a.mov(RAX, rip("heap_next"))
        a.mov(RDX, RAX)
        a.alu("add", RDX, RCX)                            # rdx = new end
        a.alu_imm("cmp", RDX, HEAP_CELLS)
        a.jcc("le", "rt_alloc_fits")
        a.call("rt_oom")
        a.label("rt_alloc_fits")
        a.mov(R8, rip("committed"))
        a.alu("cmp", RDX, R8)
        a.jcc("le", "rt_alloc_done")
        a.mov(Mem(RSP, 32), RAX)
        a.mov(Mem(RSP, 40), RDX)
        a.mov(R8, RDX)                                    # new committed = round up to a chunk
        a.alu_imm("add", R8, CHUNK - 1)
        a.alu_imm("and", R8, -CHUNK)
        a.mov(Mem(RSP, 48), R8)
        a.mov(R9, rip("committed"))
        a.lea(RCX, Mem(R15, 0, R9, 8))                    # VirtualAlloc(base + committed*8, bytes, COMMIT, RW)
        a.mov(RDX, R8)
        a.alu("sub", RDX, R9)
        for _ in range(3):                                # cells -> bytes (x 8)
            a.alu("add", RDX, RDX)
        a.mov_imm(R8, 0x1000)
        a.mov_imm(R9, 4)
        a.call_mem(rip("VirtualAlloc"))
        a.test(RAX, RAX)
        a.jcc("ne", "rt_alloc_committed")
        a.call("rt_oom")                                  # Windows could not give us the memory
        a.label("rt_alloc_committed")
        a.mov(RAX, Mem(RSP, 48))
        a.mov(rip("committed"), RAX)
        a.mov(RAX, Mem(RSP, 32))
        a.mov(RDX, Mem(RSP, 40))
        a.label("rt_alloc_done")
        a.mov(rip("heap_next"), RDX)
        a.alu_imm("add", RSP, 56)
        a.ret()

    def stack_arg(self, offset: int, value: int) -> None:
        self.a.mov_imm(RAX, value)
        self.a.mov(Mem(RSP, offset), RAX)

    def file_routines(self) -> None:
        """Phase 8d: rt_path, rt_readf, rt_writef, rt_cmdline (kernel32 CreateFileA, ReadFile,
        WriteFile, CloseHandle, GetCommandLineA). Aql strings are one byte per cell, so bytes are
        copied between the heap and byte buffers in .data (pathbuf, iobuf)."""
        a = self.a
        # rt_path: rcx = Aql string -> pathbuf (zero-terminated); rax = 0, or -1 if too long
        a.label("rt_path")
        a.mov(RDX, Mem(R15, 0, RCX, 8))                   # length
        a.alu_imm("cmp", RDX, PATH_MAX - 1)
        a.jcc("g", "rt_path_long")
        a.lea(R8, rip("pathbuf"))
        a.lea(R10, Mem(R15, 8, RCX, 8))                   # the string's bytes (8 per cell, from cell s + 1)
        a.mov_imm(R9, 0)
        a.label("rt_path_loop")
        a.alu("cmp", R9, RDX)
        a.jcc("ge", "rt_path_end")
        a.movzx8(RAX, Mem(R10, 0, R9, 1))
        a.store8(Mem(R8, 0, R9, 1), RAX)
        a.alu_imm("add", R9, 1)
        a.jmp("rt_path_loop")
        a.label("rt_path_end")
        a.mov_imm(RAX, 0)
        a.store8(Mem(R8, 0, RDX, 1), RAX)
        a.ret()
        a.label("rt_path_long")
        a.mov_imm(RAX, -1)
        a.ret()

        # rt_readf: rcx = path -> rax = new string with the file's bytes, or -1
        a.label("rt_readf")
        a.alu_imm("sub", RSP, 88)                         # [rsp+56] handle, [rsp+64] s, [rsp+72] count
        a.call("rt_path")
        a.alu_imm("cmp", RAX, 0)
        a.jcc("l", "rt_readf_fail")
        a.lea(RCX, rip("pathbuf"))
        a.mov_imm(RDX, 0x80000000)                        # GENERIC_READ
        a.mov_imm(R8, 1)                                  # FILE_SHARE_READ
        a.mov_imm(R9, 0)
        self.stack_arg(32, 3)                             # OPEN_EXISTING
        self.stack_arg(40, 0x80)                          # FILE_ATTRIBUTE_NORMAL
        self.stack_arg(48, 0)
        a.call_mem(rip("CreateFileA"))
        a.alu_imm("cmp", RAX, -1)
        a.jcc("e", "rt_readf_fail")
        a.mov(Mem(RSP, 56), RAX)
        a.mov_imm(RCX, 1)                                 # the length cell; bytes follow right after
        a.call("rt_alloc")
        a.mov(Mem(RSP, 64), RAX)
        self.stack_arg(72, 0)
        a.label("rt_readf_loop")
        a.mov(RCX, Mem(RSP, 56))                          # ReadFile(h, iobuf, IOBUF, &got, NULL)
        a.lea(RDX, rip("iobuf"))
        a.mov_imm(R8, IOBUF)
        a.lea(R9, rip("got"))
        self.stack_arg(32, 0)
        a.call_mem(rip("ReadFile"))
        a.test(RAX, RAX)
        a.jcc("e", "rt_readf_done")
        a.mov(RCX, rip("got"))
        a.test(RCX, RCX)
        a.jcc("e", "rt_readf_done")
        a.mov(RAX, Mem(RSP, 72))                          # cells for the new bytes:
        a.mov(R8, RAX)                                    # (count + got + 7) / 8 - (count + 7) / 8
        a.alu_imm("add", R8, 7)
        a.mov(R9, rip("got"))
        a.alu("add", R9, RAX)
        a.alu_imm("add", R9, 7)
        a.mov_imm(RCX, 3)
        a.shift_cl("sar", R8)
        a.shift_cl("sar", R9)
        a.alu("sub", R9, R8)
        a.mov(RCX, R9)
        a.call("rt_alloc")                                # contiguous: nothing else allocates meanwhile
        a.mov(R10, Mem(RSP, 64))
        a.lea(R10, Mem(R15, 8, R10, 8))                   # the string's bytes ...
        a.mov(RAX, Mem(RSP, 72))
        a.alu("add", R10, RAX)                            # ... after the `count` read so far
        a.mov(RCX, rip("got"))
        a.lea(RDX, rip("iobuf"))
        a.mov_imm(R8, 0)
        a.label("rt_readf_copy")
        a.alu("cmp", R8, RCX)
        a.jcc("ge", "rt_readf_copied")
        a.movzx8(RAX, Mem(RDX, 0, R8, 1))
        a.store8(Mem(R10, 0, R8, 1), RAX)
        a.alu_imm("add", R8, 1)
        a.jmp("rt_readf_copy")
        a.label("rt_readf_copied")
        a.mov(R8, Mem(RSP, 72))
        a.alu("add", R8, RCX)
        a.mov(Mem(RSP, 72), R8)
        a.jmp("rt_readf_loop")
        a.label("rt_readf_done")
        a.mov(RCX, Mem(RSP, 56))
        a.call_mem(rip("CloseHandle"))
        a.mov(RAX, Mem(RSP, 64))
        a.mov(RCX, Mem(RSP, 72))
        a.mov(Mem(R15, 0, RAX, 8), RCX)                   # the length
        a.alu_imm("add", RSP, 88)
        a.ret()
        a.label("rt_readf_fail")
        a.mov_imm(RAX, -1)
        a.alu_imm("add", RSP, 88)
        a.ret()

        # rt_writef: rcx = path, rdx = string -> rax = 0, or -1
        a.label("rt_writef")
        a.alu_imm("sub", RSP, 88)                         # [rsp+56] handle, [rsp+64] s, [rsp+72] done, [rsp+80] k
        a.mov(Mem(RSP, 64), RDX)
        a.call("rt_path")
        a.alu_imm("cmp", RAX, 0)
        a.jcc("l", "rt_writef_fail")
        a.lea(RCX, rip("pathbuf"))
        a.mov_imm(RDX, 0x40000000)                        # GENERIC_WRITE
        a.mov_imm(R8, 0)
        a.mov_imm(R9, 0)
        self.stack_arg(32, 2)                             # CREATE_ALWAYS
        self.stack_arg(40, 0x80)
        self.stack_arg(48, 0)
        a.call_mem(rip("CreateFileA"))
        a.alu_imm("cmp", RAX, -1)
        a.jcc("e", "rt_writef_fail")
        a.mov(Mem(RSP, 56), RAX)
        self.stack_arg(72, 0)
        a.label("rt_writef_loop")
        a.mov(RAX, Mem(RSP, 64))
        a.mov(RCX, Mem(R15, 0, RAX, 8))                   # length
        a.mov(RDX, Mem(RSP, 72))
        a.alu("sub", RCX, RDX)                            # bytes left
        a.jcc("le", "rt_writef_done")
        a.alu_imm("cmp", RCX, IOBUF)
        a.jcc("le", "rt_writef_k")
        a.mov_imm(RCX, IOBUF)
        a.label("rt_writef_k")
        a.mov(Mem(RSP, 80), RCX)
        a.mov(R11, Mem(RSP, 64))
        a.lea(R11, Mem(R15, 8, R11, 8))                   # the string's bytes ...
        a.alu("add", R11, RDX)                            # ... from byte `done`
        a.lea(R8, rip("iobuf"))
        a.mov_imm(R9, 0)
        a.label("rt_writef_copy")
        a.alu("cmp", R9, RCX)
        a.jcc("ge", "rt_writef_copied")
        a.movzx8(RAX, Mem(R11, 0, R9, 1))
        a.store8(Mem(R8, 0, R9, 1), RAX)
        a.alu_imm("add", R9, 1)
        a.jmp("rt_writef_copy")
        a.label("rt_writef_copied")
        a.mov(RCX, Mem(RSP, 56))                          # WriteFile(h, iobuf, k, &written, NULL)
        a.lea(RDX, rip("iobuf"))
        a.mov(R8, Mem(RSP, 80))
        a.lea(R9, rip("written"))
        self.stack_arg(32, 0)
        a.call_mem(rip("WriteFile"))
        a.mov(RAX, Mem(RSP, 72))
        a.mov(RCX, Mem(RSP, 80))
        a.alu("add", RAX, RCX)
        a.mov(Mem(RSP, 72), RAX)
        a.jmp("rt_writef_loop")
        a.label("rt_writef_done")
        a.mov(RCX, Mem(RSP, 56))
        a.call_mem(rip("CloseHandle"))
        a.mov_imm(RAX, 0)
        a.alu_imm("add", RSP, 88)
        a.ret()
        a.label("rt_writef_fail")
        a.mov_imm(RAX, -1)
        a.alu_imm("add", RSP, 88)
        a.ret()

        # rt_cmdline: -> rax = new string with the process's command line
        a.label("rt_cmdline")
        a.alu_imm("sub", RSP, 56)
        a.call_mem(rip("GetCommandLineA"))
        a.mov(Mem(RSP, 32), RAX)
        a.mov_imm(RCX, 0)
        a.label("rt_cmdline_len")
        a.movzx8(RDX, Mem(RAX, 0, RCX, 1))
        a.test(RDX, RDX)
        a.jcc("e", "rt_cmdline_got_len")
        a.alu_imm("add", RCX, 1)
        a.jmp("rt_cmdline_len")
        a.label("rt_cmdline_got_len")
        a.mov(Mem(RSP, 40), RCX)
        a.mov(RAX, RCX)                                   # 1 + (len + 7) / 8 cells
        a.alu_imm("add", RAX, 7)
        a.mov_imm(RCX, 3)
        a.shift_cl("sar", RAX)
        a.alu_imm("add", RAX, 1)
        a.mov(RCX, RAX)
        a.call("rt_alloc")
        a.mov(Mem(RSP, 48), RAX)
        a.mov(RCX, Mem(RSP, 40))
        a.mov(Mem(R15, 0, RAX, 8), RCX)
        a.lea(R10, Mem(R15, 8, RAX, 8))                   # the new string's bytes
        a.mov(RDX, Mem(RSP, 32))
        a.mov(R11, Mem(RSP, 40))
        a.mov_imm(R8, 0)
        a.label("rt_cmdline_copy")
        a.alu("cmp", R8, R11)
        a.jcc("ge", "rt_cmdline_done")
        a.movzx8(RAX, Mem(RDX, 0, R8, 1))
        a.store8(Mem(R10, 0, R8, 1), RAX)
        a.alu_imm("add", R8, 1)
        a.jmp("rt_cmdline_copy")
        a.label("rt_cmdline_done")
        a.mov(RAX, Mem(RSP, 48))
        a.alu_imm("add", RSP, 56)
        a.ret()


def build_exe(prog: TacProgram, path: str, regalloc: bool = True, cpu: int | None = None, fast: bool = False) -> str:
    """Generate code and link `path`. Returns the --asm listing.
    regalloc=False keeps every value in its stack slot (the Phase 4 code generator)."""
    from .pe_writer import IMAGE_BASE, SECTION_ALIGN, STACK_RESERVE, write_pe
    cg = CodeGen(prog, regalloc, cpu, fast)
    text, relocs, entry, rdata, rdata_symbols = cg.generate()
    # enough stack for MAX_DEPTH nested calls of the largest frame (+ return address and rbp),
    # so the depth limit always triggers before Windows runs out of stack
    reserve = max(STACK_RESERVE, MAX_DEPTH * (cg.max_frame + 16) + (1 << 20))
    linked = write_pe(path, text, relocs, entry, rdata, rdata_symbols, DATA_SIZE, DATA, reserve)
    return cg.a.format_listing(IMAGE_BASE + SECTION_ALIGN, linked)
