"""Phase 4b: structure of the .exe our PE writer produces (runs on any OS)."""
import os
import struct
import tempfile
import unittest

from aqlc.pe_writer import IMAGE_BASE, write_pe
from aqlc.x64_encoder import RCX, Asm, rip


class TestPE(unittest.TestCase):
    def test_headers_sections_and_imports(self):
        a = Asm()
        a.label("start")
        a.mov_imm(RCX, 0)
        a.call_mem(rip("ExitProcess"))
        path = os.path.join(tempfile.mkdtemp(), "t.exe")
        write_pe(path, a.finish(), a.relocs, 0, b"x", {"x": 0}, 8, {"y": 0})
        with open(path, "rb") as fh:
            img = fh.read()
        self.assertEqual(img[:2], b"MZ")
        pe = struct.unpack_from("<I", img, 0x3C)[0]
        self.assertEqual(img[pe:pe + 4], b"PE\0\0")
        machine, nsections = struct.unpack_from("<HH", img, pe + 4)
        self.assertEqual((machine, nsections), (0x8664, 4))
        opt = pe + 24
        self.assertEqual(struct.unpack_from("<H", img, opt)[0], 0x20B)               # PE32+
        self.assertEqual(struct.unpack_from("<Q", img, opt + 24)[0], IMAGE_BASE)
        self.assertEqual(struct.unpack_from("<H", img, opt + 68)[0], 3)              # console subsystem
        sec = opt + 240
        sections = {}
        for i in range(4):
            name, vsize, rva, raw_size, raw_off = struct.unpack_from("<8sIIII", img, sec + 40 * i)
            sections[name.rstrip(b"\0")] = (rva, raw_off)
            self.assertEqual(raw_off % 0x200, 0)
            self.assertEqual(rva % 0x1000, 0)
        self.assertEqual(list(sections), [b".text", b".rdata", b".data", b".idata"])
        import_rva = struct.unpack_from("<I", img, opt + 112 + 8)[0]
        rva, off = sections[b".idata"]
        self.assertEqual(import_rva, rva)
        name_rva = struct.unpack_from("<I", img, off + 12)[0]
        dll = img[off + name_rva - rva:].split(b"\0")[0]
        self.assertEqual(dll, b"KERNEL32.dll")
        self.assertEqual(img[off + 20:off + 40], bytes(20))                            # only one DLL
        self.assertIn(b"VirtualAlloc", img)


if __name__ == "__main__":
    unittest.main()
