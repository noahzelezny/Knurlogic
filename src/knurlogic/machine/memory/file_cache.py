"""The files macOS keeps cached in memory, and dropping them.

A model's weights are read through the file cache, so a load holds what it has
read twice. For a model near this machine's memory the copies meet: nothing
is free halfway through, and macOS compresses and swaps the model rather than
drop the files (75 GiB compressed, 2 GB swapped, loading 104 GiB on a 128 GiB
M4 Max). Told to, it drops them at once: they are clean.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import sys
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

_PROT_READ, _MAP_SHARED, _MS_INVALIDATE = 0x01, 0x0001, 0x0002
_FAILED = ctypes.c_void_p(-1).value


class Cached:
    """`files` held mapped, so `drop()` can put their pages out of memory
    whenever it is called; a context manager. Off macOS, and for a file that
    cannot be mapped, nothing is dropped."""

    def __init__(self, files: Iterable[Path]):
        self._maps: list[tuple[int, int]] = []
        if sys.platform != "darwin":
            return
        self._libc = ctypes.CDLL(ctypes.util.find_library("c"))
        self._libc.mmap.restype = ctypes.c_void_p
        self._libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_longlong]
        self._libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                     ctypes.c_int]
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        for f in files:
            try:
                fd = os.open(f, os.O_RDONLY)
            except OSError:
                logger.debug("not dropping %s from the file cache", f,
                             exc_info=True)
                continue
            try:
                size = os.fstat(fd).st_size
                at = self._libc.mmap(None, size, _PROT_READ, _MAP_SHARED, fd,
                                     0)       # an empty file is refused
                if at is not None and at != _FAILED:
                    self._maps.append((int(at), size))
            finally:
                os.close(fd)

    def drop(self) -> None:
        """Put the files' pages out of memory; read again, they come from
        the disk."""
        for at, size in self._maps:
            self._libc.msync(at, size, _MS_INVALIDATE)

    def __enter__(self) -> Cached:
        return self

    def __exit__(self, *exc) -> None:
        for at, size in self._maps:
            self._libc.munmap(at, size)
        self._maps.clear()
