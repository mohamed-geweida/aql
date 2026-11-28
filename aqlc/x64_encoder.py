"""x86-64 instruction encoder: our own assembler (Phase 4a).

An instruction is bytes:  [prefix] [REX] opcode [ModRM] [SIB] [displacement] [immediate]
  * REX = 0100WRXB: W = 64-bit operand, R/X/B = 4th bit of the reg / index / base register
    numbers (needed for r8-r15).
  * ModRM = mod(2) reg(3) rm(3): mod 11 = register operand; mod 00/10 = memory, rm says how.
  * SIB = scale(2) index(3) base(3), for [base + index*scale] and for rsp/r12 bases.
We always use 32-bit displacements, which keeps the encoder simple (and still valid code).

Labels are resolved when `finish()` is called (rel32 jumps and calls). References to other
sections (`[rip + symbol]`) are left as relocations for the PE writer (our linker).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 = range(16)
REG_NAMES = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
BYTE_NAMES = ["al", "cl", "dl", "bl"]
CC = {"o": 0, "no": 1, "b": 2, "ae": 3, "e": 4, "ne": 5, "be": 6, "a": 7,
      "s": 8, "ns": 9, "p": 10, "np": 11, "l": 12, "ge": 13, "le": 14, "g": 15}
ALU = {"add": (0x01, 0), "or": (0x09, 1), "and": (0x21, 4), "sub": (0x29, 5), "xor": (0x31, 6), "cmp": (0x39, 7)}
SSE = {"addsd": 0x58, "mulsd": 0x59, "subsd": 0x5C, "divsd": 0x5E, "sqrtsd": 0x51}
PACKED = {"addpd": 0x58, "mulpd": 0x59, "xorpd": 0x57, "unpcklpd": 0x14, "movapd": 0x28}
# AVX (VEX-encoded, 256-bit ymm registers, 4 doubles): name -> (opcode map 1 = 0F / 2 = 0F38, opcode, W)
VEX_OPS = {"vaddpd": (1, 0x58, 0), "vmulpd": (1, 0x59, 0), "vxorpd": (1, 0x57, 0), "vfmadd231pd": (2, 0xB8, 1),
           "vsubpd": (1, 0x5C, 0), "vdivpd": (1, 0x5E, 0)}


@dataclass(frozen=True)
class Mem:
    """A memory operand: [base + index*scale + disp] or [rip + symbol]."""
    base: int | None = None
    disp: int = 0
    index: int | None = None
    scale: int = 1
    symbol: str | None = None

    def __str__(self) -> str:
        if self.symbol is not None:
            return f"[rip+{self.symbol}]"
        s = REG_NAMES[self.base]
        if self.index is not None:
            s += f"+{REG_NAMES[self.index]}*{self.scale}"
        if self.disp:
            s += f"{self.disp:+d}"
        return f"[{s}]"


def rip(symbol: str) -> Mem:
    return Mem(symbol=symbol)


def fits32(n: int) -> bool:
    return -2 ** 31 <= n < 2 ** 31


class Asm:
    def __init__(self) -> None:
        self.code = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str]] = []           # rel32 to a label in this code
        self.relocs: list[tuple[int, str]] = []           # rel32 to a symbol in another section
        self.listing: list[tuple[int, int, str]] = []     # (offset, length, text)

    # ---- low level ----

    def emit(self, data: bytes | list[int], text: str) -> None:
        self.listing.append((len(self.code), len(data), text))
        self.code += bytes(data)

    def label(self, name: str) -> None:
        assert name not in self.labels, name
        self.labels[name] = len(self.code)
        self.listing.append((len(self.code), 0, f"{name}:"))

    @staticmethod
    def rex(w: bool, reg: int, index: int, base: int) -> list[int]:
        v = 0x40 | (8 if w else 0) | ((reg >> 3) << 2) | ((index >> 3) << 1) | (base >> 3)
        return [v] if v != 0x40 else []

    def rm(self, prefix: list[int], opcode: list[int], reg: int, operand: int | Mem, w: bool, text: str,
           imm: bytes = b"") -> None:
        """Encode an instruction with a ModRM byte. `reg` is a register number or an opcode digit."""
        if isinstance(operand, int):                                   # register-direct: mod = 11
            body = self.rex(w, reg, 0, operand) + opcode + self.modrm(reg, operand)
            self.emit(prefix + body + list(imm), text)
            return
        m = operand
        if m.symbol is not None:                                       # [rip + disp32]
            assert not imm, "no immediate after a rip-relative displacement"
            body = self.rex(w, reg, 0, 0) + opcode + [(reg & 7) << 3 | 5]
            start = len(self.code) + len(prefix) + len(body)
            self.emit(prefix + body + [0, 0, 0, 0], text)
            self.relocs.append((start, m.symbol))
            return
        body = self.rex(w, reg, m.index or 0, m.base) + opcode + self.modrm(reg, m)
        self.emit(prefix + body + list(imm), text)

    @staticmethod
    def modrm(reg: int, operand: int | Mem) -> list[int]:
        """The ModRM byte (+ SIB + disp32) for a register or a [base + index*scale + disp] operand."""
        if isinstance(operand, int):
            return [0xC0 | (reg & 7) << 3 | (operand & 7)]
        m = operand
        if m.index is None:
            if m.base & 7 == 4:                                        # rsp/r12 need a SIB byte
                return [0x80 | (reg & 7) << 3 | 4, 0x24] + list(struct.pack("<i", m.disp))
            return [0x80 | (reg & 7) << 3 | (m.base & 7)] + list(struct.pack("<i", m.disp))
        sib = {1: 0, 2: 1, 4: 2, 8: 3}[m.scale] << 6 | (m.index & 7) << 3 | (m.base & 7)
        if m.disp == 0 and m.base & 7 != 5:
            return [(reg & 7) << 3 | 4, sib]
        return [0x80 | (reg & 7) << 3 | 4, sib] + list(struct.pack("<i", m.disp))

    def rel32(self, opcode: list[int], target: str, text: str) -> None:
        self.emit(opcode + [0, 0, 0, 0], text)
        self.fixups.append((len(self.code) - 4, target))

    def finish(self) -> bytes:
        """Patch label references: rel32 = target - address of the next instruction."""
        for pos, name in self.fixups:
            self.code[pos:pos + 4] = struct.pack("<i", self.labels[name] - (pos + 4))
        return bytes(self.code)

    # ---- integer instructions (64-bit) ----

    def mov(self, dst: int | Mem, src: int | Mem) -> None:
        text = f"mov {name(dst)}, {name(src)}"
        if isinstance(src, Mem):
            self.rm([], [0x8B], dst, src, True, text)
        else:
            self.rm([], [0x89], src, dst, True, text)

    def mov_imm(self, dst: int, value: int) -> None:
        if fits32(value):
            self.rm([], [0xC7], 0, dst, True, f"mov {REG_NAMES[dst]}, {value}", struct.pack("<i", value))
        else:
            self.emit(self.rex(True, 0, 0, dst) + [0xB8 + (dst & 7)] + list(struct.pack("<q", value)),
                      f"mov {REG_NAMES[dst]}, {value}")

    def alu(self, op: str, dst: int | Mem, src: int) -> None:
        self.rm([], [ALU[op][0]], src, dst, True, f"{op} {name(dst)}, {REG_NAMES[src]}")

    def alu_imm(self, op: str, dst: int | Mem, value: int) -> None:
        self.rm([], [0x81], ALU[op][1], dst, True, f"{op} {name(dst)}, {value}", struct.pack("<i", value))

    def test(self, a: int, b: int) -> None:
        self.rm([], [0x85], b, a, True, f"test {REG_NAMES[a]}, {REG_NAMES[b]}")

    def imul(self, dst: int, src: int) -> None:
        self.rm([], [0x0F, 0xAF], dst, src, True, f"imul {REG_NAMES[dst]}, {REG_NAMES[src]}")

    def cqo(self) -> None:
        self.emit([0x48, 0x99], "cqo")

    def idiv(self, src: int) -> None:
        self.rm([], [0xF7], 7, src, True, f"idiv {REG_NAMES[src]}")

    def shift_cl(self, op: str, dst: int) -> None:
        """shl/sar dst, cl (the CPU uses only the low 6 bits of the count)."""
        self.rm([], [0xD3], {"shl": 4, "sar": 7}[op], dst, True, f"{op} {REG_NAMES[dst]}, cl")

    def neg(self, dst: int) -> None:
        self.rm([], [0xF7], 3, dst, True, f"neg {REG_NAMES[dst]}")

    def lea(self, dst: int, src: Mem) -> None:
        self.rm([], [0x8D], dst, src, True, f"lea {REG_NAMES[dst]}, {src}")

    def lea_label(self, dst: int, target: str) -> None:
        """dst = the address of a label in this code ([rip + rel32], patched by finish())."""
        self.emit(self.rex(True, dst, 0, 0) + [0x8D, (dst & 7) << 3 | 5, 0, 0, 0, 0],
                  f"lea {REG_NAMES[dst]}, [rip+{target}]")
        self.fixups.append((len(self.code) - 4, target))

    def setcc(self, cc: str, dst: int) -> None:
        assert dst < 4, "only al/cl/dl/bl (no REX needed)"
        self.rm([], [0x0F, 0x90 + CC[cc]], 0, dst, False, f"set{cc} {BYTE_NAMES[dst]}")

    def and8(self, dst: int, src: int) -> None:
        self.rm([], [0x20], src, dst, False, f"and {BYTE_NAMES[dst]}, {BYTE_NAMES[src]}")

    def or8(self, dst: int, src: int) -> None:
        self.rm([], [0x08], src, dst, False, f"or {BYTE_NAMES[dst]}, {BYTE_NAMES[src]}")

    def movzx8(self, dst: int, src: int | Mem) -> None:
        src_text = BYTE_NAMES[src] if isinstance(src, int) else f"byte {src}"
        self.rm([], [0x0F, 0xB6], dst, src, True, f"movzx {REG_NAMES[dst]}, {src_text}")

    def store8(self, dst: Mem, src: int) -> None:
        assert src < 4
        self.rm([], [0x88], src, dst, False, f"mov byte {dst}, {BYTE_NAMES[src]}")

    def push(self, r: int) -> None:
        self.emit(self.rex(False, 0, 0, r) + [0x50 + (r & 7)], f"push {REG_NAMES[r]}")

    def pop(self, r: int) -> None:
        self.emit(self.rex(False, 0, 0, r) + [0x58 + (r & 7)], f"pop {REG_NAMES[r]}")

    def ret(self) -> None:
        self.emit([0xC3], "ret")

    def jmp(self, target: str) -> None:
        self.rel32([0xE9], target, f"jmp {target}")

    def jcc(self, cc: str, target: str) -> None:
        self.rel32([0x0F, 0x80 + CC[cc]], target, f"j{cc} {target}")

    def call(self, target: str) -> None:
        self.rel32([0xE8], target, f"call {target}")

    def call_mem(self, m: Mem) -> None:
        self.rm([], [0xFF], 2, m, False, f"call qword {m}")

    # ---- SSE2 (scalar doubles) ----

    def movq_to_xmm(self, x: int, r: int) -> None:
        self.rm([0x66], [0x0F, 0x6E], x, r, True, f"movq xmm{x}, {REG_NAMES[r]}")

    def movq_from_xmm(self, r: int, x: int) -> None:
        self.rm([0x66], [0x0F, 0x7E], x, r, True, f"movq {REG_NAMES[r]}, xmm{x}")

    def sse(self, op: str, x: int, y: int) -> None:
        self.rm([0xF2], [0x0F, SSE[op]], x, y, False, f"{op} xmm{x}, xmm{y}")

    def cvtsi2sd(self, x: int, r: int) -> None:
        self.rm([0xF2], [0x0F, 0x2A], x, r, True, f"cvtsi2sd xmm{x}, {REG_NAMES[r]}")

    def cvttsd2si(self, r: int, x: int) -> None:
        self.rm([0xF2], [0x0F, 0x2C], r, x, True, f"cvttsd2si {REG_NAMES[r]}, xmm{x}")

    def ucomisd(self, x: int, y: int) -> None:
        self.rm([0x66], [0x0F, 0x2E], x, y, False, f"ucomisd xmm{x}, xmm{y}")

    def movsd_load(self, x: int, m: Mem) -> None:
        self.rm([0xF2], [0x0F, 0x10], x, m, False, f"movsd xmm{x}, {m}")

    def movsd_store(self, m: Mem, x: int) -> None:
        self.rm([0xF2], [0x0F, 0x11], x, m, False, f"movsd {m}, xmm{x}")

    # ---- packed doubles: SSE2 (xmm, 2 lanes) and AVX (ymm, 4 lanes), for the matrix kernel ----

    def pd(self, op: str, x: int, y: int) -> None:
        self.rm([0x66], [0x0F, PACKED[op]], x, y, False, f"{op} xmm{x}, xmm{y}")

    def movupd_load(self, x: int, m: Mem) -> None:
        self.rm([0x66], [0x0F, 0x10], x, m, False, f"movupd xmm{x}, {m}")

    def movupd_store(self, m: Mem, x: int) -> None:
        self.rm([0x66], [0x0F, 0x11], x, m, False, f"movupd {m}, xmm{x}")

    def cpuid(self) -> None:
        self.emit([0x0F, 0xA2], "cpuid")

    def xgetbv(self) -> None:
        self.emit([0x0F, 0x01, 0xD0], "xgetbv")

    def vzeroupper(self) -> None:
        self.emit([0xC5, 0xF8, 0x77], "vzeroupper")

    def vex(self, mmmmm: int, w: int, opcode: int, reg: int, vvvv: int, operand: int | Mem, text: str) -> None:
        """A 256-bit VEX instruction with the 66 prefix (pp = 01, L = 1). The 2-byte form (C5) is used
        when it can be: map 0F, W = 0, no high index/base register; otherwise the 3-byte form (C4)."""
        if isinstance(operand, int):
            x_bit, b_bit = 0, operand >> 3
        else:
            x_bit, b_bit = (operand.index or 0) >> 3, operand.base >> 3
        r_bit = reg >> 3
        if mmmmm == 1 and w == 0 and x_bit == 0 and b_bit == 0:
            head = [0xC5, (1 - r_bit) << 7 | (15 - vvvv) << 3 | 4 | 1]
        else:
            head = [0xC4, (1 - r_bit) << 7 | (1 - x_bit) << 6 | (1 - b_bit) << 5 | mmmmm,
                    w << 7 | (15 - vvvv) << 3 | 4 | 1]
        self.emit(head + [opcode] + self.modrm(reg, operand), text)

    def vop(self, op: str, d: int, s1: int, s2: int) -> None:
        """d = s1 (op) s2 on ymm registers (vfmadd231pd: d = d + s1 * s2)."""
        mmmmm, opcode, w = VEX_OPS[op]
        self.vex(mmmmm, w, opcode, d, s1, s2, f"{op} ymm{d}, ymm{s1}, ymm{s2}")

    def vload(self, y: int, m: Mem) -> None:
        self.vex(1, 0, 0x10, y, 0, m, f"vmovupd ymm{y}, {m}")

    def vstore(self, m: Mem, y: int) -> None:
        self.vex(1, 0, 0x11, y, 0, m, f"vmovupd {m}, ymm{y}")

    def vbroadcast(self, y: int, m: Mem) -> None:
        self.vex(2, 0, 0x19, y, 0, m, f"vbroadcastsd ymm{y}, {m}")

    def format_listing(self, base: int = 0, code: bytes | None = None) -> str:
        """Address, bytes, instruction. Pass the linked `code` to show patched rip offsets."""
        code = self.code if code is None else code
        lines = []
        for off, n, text in self.listing:
            if n == 0:
                lines.append(f"{text}")
            else:
                data = " ".join(f"{b:02X}" for b in code[off:off + n])
                lines.append(f"  {base + off:08X}  {data:<33} {text}")
        return "\n".join(lines)


def name(x: int | Mem) -> str:
    return REG_NAMES[x] if isinstance(x, int) else str(x)
