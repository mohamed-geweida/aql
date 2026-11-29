"""PE32+ .exe writer: our own linker (Phase 4b).

File layout (file alignment 0x200, memory/section alignment 0x1000):
  DOS header ("MZ") + DOS stub, PE signature, COFF header, PE32+ optional header with
  16 data directories, 4 section headers, then the sections:
    .text   machine code                    (execute, read)
    .rdata  read-only data (constant bytes) (read)
    .data   variables, zero-initialized     (read, write)
    .idata  import table for kernel32.dll   (read, write: the loader fills in the IAT)
The image has no relocation table, so it must load at its preferred base (ImageBase) and every
reference inside it is RIP-relative. The loader reads the import table and writes the real
addresses of GetStdHandle, WriteFile, ExitProcess and VirtualAlloc into the IAT, which the code
calls through `call [rip + IAT slot]`.
"""
from __future__ import annotations

import struct

IMAGE_BASE = 0x140000000
SECTION_ALIGN = 0x1000
FILE_ALIGN = 0x200
IMPORTS = ["GetStdHandle", "WriteFile", "ExitProcess", "VirtualAlloc",
           "CreateFileA", "ReadFile", "CloseHandle", "GetCommandLineA",   # Phase 8d: files, arguments
           "CreateThread", "WaitForSingleObject",                                 # Phase 9a: matmul threads
           "GetSystemInfo"]                                                       # Phase 9f: how many threads
DLL = "KERNEL32.dll"
STACK_RESERVE = 1 << 30            # SPEC "Recursion limit": at least 1 GB of stack address space

DOS_STUB = (bytes([0x0E, 0x1F, 0xBA, 0x0E, 0x00, 0xB4, 0x09, 0xCD, 0x21, 0xB8, 0x01, 0x4C, 0xCD, 0x21])
            + b"This program cannot be run in DOS mode.\r\r\n$")


def align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def build_idata(rva: int) -> tuple[bytes, dict[str, int], tuple[int, int], tuple[int, int]]:
    """Import directory, lookup table (ILT), address table (IAT), hint/name entries, DLL name.
    Returns (bytes, IAT slot RVA per function, (import dir RVA, size), (IAT RVA, size))."""
    n = len(IMPORTS)
    dir_size = 20 * 2                          # one DLL + an all-zero terminator entry
    ilt_off = dir_size
    iat_off = ilt_off + 8 * (n + 1)
    names_off = iat_off + 8 * (n + 1)
    names = bytearray()
    name_rvas = []
    for f in IMPORTS:
        name_rvas.append(rva + names_off + len(names))
        names += struct.pack("<H", 0) + f.encode() + b"\0"
        if len(names) % 2:
            names += b"\0"
    dll_off = names_off + len(names)
    data = bytearray()
    data += struct.pack("<IIIII", rva + ilt_off, 0, 0, rva + dll_off, rva + iat_off)
    data += bytes(20)
    for table in range(2):                     # ILT and IAT start out identical
        for r in name_rvas:
            data += struct.pack("<Q", r)
        data += struct.pack("<Q", 0)
    data += names + DLL.encode() + b"\0"
    slots = {f: rva + iat_off + 8 * i for i, f in enumerate(IMPORTS)}
    return bytes(data), slots, (rva, dir_size), (rva + iat_off, 8 * (n + 1))


def write_pe(path: str, text: bytes, relocs: list[tuple[int, str]], entry: int,
             rdata: bytes, rdata_symbols: dict[str, int], data_size: int, data_symbols: dict[str, int],
             stack_reserve: int = STACK_RESERVE) -> bytes:
    """Link and write the .exe. `relocs` are (offset in text, symbol) rel32 fields to patch;
    symbols are offsets in .rdata / .data, or kernel32 function names (IAT slots)."""
    text_rva = SECTION_ALIGN
    rdata_rva = text_rva + align(len(text), SECTION_ALIGN)
    data_rva = rdata_rva + align(max(len(rdata), 1), SECTION_ALIGN)
    idata_rva = data_rva + align(max(data_size, 1), SECTION_ALIGN)
    idata, iat_slots, import_dir, iat_dir = build_idata(idata_rva)
    image_size = idata_rva + align(len(idata), SECTION_ALIGN)

    targets: dict[str, int] = {}
    for s, off in rdata_symbols.items():
        targets[s] = rdata_rva + off
    for s, off in data_symbols.items():
        targets[s] = data_rva + off
    targets.update(iat_slots)
    code = bytearray(text)
    for pos, sym in relocs:                    # rel32 = target - address of the next byte
        code[pos:pos + 4] = struct.pack("<i", targets[sym] - (text_rva + pos + 4))

    sections = [                               # name, RVA, data, virtual size, characteristics
        (b".text", text_rva, bytes(code), len(code), 0x60000020),
        (b".rdata", rdata_rva, rdata, len(rdata), 0x40000040),
        (b".data", data_rva, bytes(data_size), data_size, 0xC0000040),
        (b".idata", idata_rva, idata, len(idata), 0xC0000040),
    ]
    e_lfanew = 0x80
    headers_size = align(e_lfanew + 4 + 20 + 240 + 40 * len(sections), FILE_ALIGN)

    out = bytearray()
    out += b"MZ" + bytes(0x3A) + struct.pack("<I", e_lfanew)
    out += DOS_STUB
    out += bytes(e_lfanew - len(out))
    out += b"PE\0\0"
    # COFF header: AMD64, 4 sections, no symbols, 240-byte optional header,
    # characteristics: relocations stripped | executable | large address aware
    out += struct.pack("<HHIIIHH", 0x8664, len(sections), 0, 0, 0, 240, 0x0023)

    code_size = align(len(code), FILE_ALIGN)
    init_size = sum(align(len(s[2]), FILE_ALIGN) for s in sections[1:])
    opt = struct.pack("<HBBIIIII", 0x20B, 1, 0, code_size, init_size, 0, text_rva + entry, text_rva)
    opt += struct.pack("<QII", IMAGE_BASE, SECTION_ALIGN, FILE_ALIGN)
    opt += struct.pack("<HHHHHH", 6, 0, 0, 0, 6, 0)          # OS, image, subsystem versions
    opt += struct.pack("<IIII", 0, image_size, headers_size, 0)
    opt += struct.pack("<HH", 3, 0x8100)                     # console subsystem; NX compatible, TS aware
    opt += struct.pack("<QQQQ", align(stack_reserve, 0x10000), 0x1000, 0x100000, 0x1000)
    opt += struct.pack("<II", 0, 16)
    dirs = [(0, 0)] * 16
    dirs[1] = import_dir
    dirs[12] = iat_dir
    for d in dirs:
        opt += struct.pack("<II", *d)
    assert len(opt) == 240
    out += opt

    file_off = headers_size
    raw = []
    for name, rva, data, vsize, flags in sections:
        raw_size = align(len(data), FILE_ALIGN)
        out += struct.pack("<8sIIIIIIHHI", name, max(vsize, 1), rva, raw_size, file_off if raw_size else 0,
                           0, 0, 0, 0, flags)
        raw.append((file_off, data, raw_size))
        file_off += raw_size
    out += bytes(headers_size - len(out))
    for off, data, raw_size in raw:
        assert len(out) == off
        out += data + bytes(raw_size - len(data))
    with open(path, "wb") as fh:
        fh.write(out)
    return bytes(code)                         # the linked .text (for the --asm listing)
