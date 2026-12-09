"""Small libzstd ctypes adapter: independent lossless frames, no installation.

Contexts are private to a PID and a codec object. Forked workers allocate a new
context before use; input buffers and the shared compressed cache are immutable.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
from pathlib import Path

_LIB = None


def _library():
    global _LIB
    if _LIB is None:
        name = ctypes.util.find_library("zstd")
        if not name:
            raise RuntimeError("System libzstd is required; no package is installed automatically")
        lib = ctypes.CDLL(name)
        size = ctypes.c_size_t
        signatures = {
            "ZSTD_versionString": (ctypes.c_char_p, []),
            "ZSTD_compressBound": (size, [size]),
            "ZSTD_isError": (ctypes.c_uint, [size]),
            "ZSTD_getErrorName": (ctypes.c_char_p, [size]),
            "ZSTD_createCCtx": (ctypes.c_void_p, []),
            "ZSTD_createDCtx": (ctypes.c_void_p, []),
            "ZSTD_freeCCtx": (size, [ctypes.c_void_p]),
            "ZSTD_freeDCtx": (size, [ctypes.c_void_p]),
            "ZSTD_compressCCtx": (size, [ctypes.c_void_p, ctypes.c_void_p, size,
                                        ctypes.c_void_p, size, ctypes.c_int]),
            "ZSTD_decompressDCtx": (size, [ctypes.c_void_p, ctypes.c_void_p, size,
                                          ctypes.c_void_p, size]),
            "ZSTD_findFrameCompressedSize": (size, [ctypes.c_void_p, size]),
        }
        for symbol, (restype, argtypes) in signatures.items():
            function = getattr(lib, symbol)
            function.restype, function.argtypes = restype, argtypes
        _LIB = lib
    return _LIB


class ZstdCodec:
    """One frame in, one exact raw byte string out; contexts never shared by PID."""
    def __init__(self, level=3):
        if not -5 <= int(level) <= 22:
            raise ValueError("Unsupported Zstandard compression level")
        self.lib, self.level = _library(), int(level)
        self.pid, self.cctx, self.dctx = None, None, None

    @property
    def provenance(self):
        paths = set()
        # Resolve the actual mapped ELF rather than hashing a search-path guess.
        with Path("/proc/self/maps").open() as handle:
            for line in handle:
                fields = line.rstrip().split(maxsplit=5)
                if len(fields) == 6 and "/libzstd.so" in fields[5]:
                    paths.add(str(Path(fields[5]).resolve()))
        if len(paths) != 1:
            raise RuntimeError("Cannot authenticate the loaded libzstd ELF")
        path = Path(next(iter(paths)))
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return {"implementation": "system_libzstd_ctypes_context_per_pid",
                "version": self.lib.ZSTD_versionString().decode("ascii"),
                "library_path": str(path), "library_sha256": digest.hexdigest(),
                "compression_level": self.level, "lossless": True}

    def _context(self, compress):
        pid = os.getpid()
        if self.pid != pid:
            # An inherited C context is deliberately never reused or freed here.
            self.pid, self.cctx, self.dctx = pid, None, None
        field = "cctx" if compress else "dctx"
        result = getattr(self, field)
        if result is None:
            result = self.lib.ZSTD_createCCtx() if compress else self.lib.ZSTD_createDCtx()
            if not result:
                raise MemoryError("libzstd context allocation failed")
            setattr(self, field, result)
        return result

    def _checked(self, value):
        if self.lib.ZSTD_isError(value):
            raise ValueError("Zstandard: " + self.lib.ZSTD_getErrorName(value).decode("utf8"))
        return int(value)

    def compress(self, raw):
        if not isinstance(raw, bytes):
            raw = bytes(raw)
        capacity = int(self.lib.ZSTD_compressBound(len(raw)))
        output = ctypes.create_string_buffer(capacity)
        count = self._checked(self.lib.ZSTD_compressCCtx(
            self._context(True), output, capacity, raw, len(raw), self.level))
        return output.raw[:count]

    def decompress(self, frame, expected_bytes):
        if not isinstance(frame, bytes):
            frame = bytes(frame)
        if int(expected_bytes) <= 0:
            raise ValueError("Exact positive uncompressed row size is required")
        consumed = self._checked(self.lib.ZSTD_findFrameCompressedSize(frame, len(frame)))
        if consumed != len(frame):
            raise ValueError("Expected exactly one independent Zstandard frame")
        output = ctypes.create_string_buffer(int(expected_bytes))
        count = self._checked(self.lib.ZSTD_decompressDCtx(
            self._context(False), output, int(expected_bytes), frame, len(frame)))
        if count != expected_bytes:
            raise ValueError("Decompressed row has a different exact byte length")
        return output.raw[:count]

    def close(self):
        if self.pid == os.getpid():
            for field, free in (("cctx", self.lib.ZSTD_freeCCtx), ("dctx", self.lib.ZSTD_freeDCtx)):
                context = getattr(self, field)
                if context:
                    free(context)
                    setattr(self, field, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
