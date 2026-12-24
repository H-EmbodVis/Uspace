"""Minimal read-only reader for SPLIT zip archives (<name>.z01 .. .zNN + <name>.zip),
as shipped for the large WildRGBD categories. Python's zipfile cannot open multi-disk
archives and `7z x @list` on them streamed at ~3 MB/s from network storage; this reader parses
the (zip64) central directory from the last volume once and then reads single members
by seeking, exactly like zipfile does for single-part archives.

Supports compression methods 0 (stored) and 8 (deflate); zip64 sizes/offsets/disk ids.
Member offsets are per-disk (spec 4.4.16/4.4.13); global offset = start of that volume
in the virtual concatenation + relative offset.
"""
from __future__ import annotations

import glob
import os
import struct
import zlib


class SplitZip:
    def __init__(self, zip_path: str):
        base = zip_path[:-4]
        self.parts = sorted(glob.glob(base + ".z[0-9][0-9]")) + [zip_path]
        self.sizes = [os.path.getsize(p) for p in self.parts]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.parts))]
        self._fh = {}
        self._index = self._read_central_directory()

    # ------------------------------------------------------------------ io
    def _f(self, i):
        f = self._fh.get(i)
        if f is None:
            f = self._fh[i] = open(self.parts[i], "rb")
        return f

    def _read_disk(self, disk: int, off: int, n: int) -> bytes:
        """Read n bytes starting at (disk, off), continuing into following volumes."""
        out = bytearray()
        while n > 0:
            f = self._f(disk)
            f.seek(off)
            b = f.read(min(n, self.sizes[disk] - off))
            if not b:
                raise EOFError(f"short read in {self.parts[disk]} at {off}")
            out += b
            n -= len(b)
            disk, off = disk + 1, 0
        return bytes(out)

    def close(self):
        for f in self._fh.values():
            f.close()
        self._fh = {}

    def __getstate__(self):  # picklable without open handles (ProcessPool initargs)
        d = dict(self.__dict__)
        d["_fh"] = {}
        return d

    # ------------------------------------------------------------------ directory
    def _read_central_directory(self):
        last = len(self.parts) - 1
        tail_n = min(self.sizes[last], 1 << 20)
        tail = self._read_disk(last, self.sizes[last] - tail_n, tail_n)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError(f"no EOCD in {self.parts[last]}")
        (_, _disk, cd_disk, _n_here, n_total, cd_size, cd_off, _c) = struct.unpack("<4s4H2LH", tail[i:i + 22])
        j = tail.rfind(b"PK\x06\x06", 0, i)
        if j >= 0:  # zip64 end of central directory record
            (_, _sz, _vm, _vn, _disk, cd_disk, _nh, n_total, cd_size, cd_off) = struct.unpack(
                "<4sQ2H2L4Q", tail[j:j + 56])
        cd = self._read_disk(cd_disk, cd_off, cd_size)
        index, p = {}, 0
        for _ in range(n_total):
            if cd[p:p + 4] != b"PK\x01\x02":
                raise ValueError(f"bad central directory entry at {p}")
            (method, csize, usize, nlen, xlen, clen, disk, lho) = (
                struct.unpack("<H", cd[p + 10:p + 12])[0],
                *struct.unpack("<2L3H", cd[p + 20:p + 34]),
                struct.unpack("<H", cd[p + 34:p + 36])[0],
                struct.unpack("<L", cd[p + 42:p + 46])[0])
            # reorder: struct above yields csize, usize, nlen, xlen, clen
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            q = 0
            while q + 4 <= len(extra):
                tag, sz = struct.unpack("<2H", extra[q:q + 4])
                if tag == 0x0001:
                    vals, r = extra[q + 4:q + 4 + sz], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<L", vals[r:r + 4])[0]; r += 4
                    break
                q += 4 + sz
            index[name] = (method, csize, usize, disk, lho)
            p += 46 + nlen + xlen + clen
        return index

    # ------------------------------------------------------------------ api
    def namelist(self):
        return list(self._index)

    def __contains__(self, name):
        return name in self._index

    def read(self, name: str) -> bytes:
        method, csize, usize, disk, lho = self._index[name]
        hdr = self._read_disk(disk, lho, 30)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header for {name}")
        nlen, xlen = struct.unpack("<2H", hdr[26:30])
        # data may start in the next volume if the header ends exactly at a boundary
        off = lho + 30 + nlen + xlen
        d = disk
        while off >= self.sizes[d]:
            off -= self.sizes[d]
            d += 1
        data = self._read_disk(d, off, csize)
        if method == 0:
            return data
        if method == 8:
            return zlib.decompressobj(-15).decompress(data)
        raise NotImplementedError(f"compression method {method} for {name}")
