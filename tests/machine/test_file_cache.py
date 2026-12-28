"""machine/memory/file_cache.py: dropping a file from macOS's file cache."""
import ctypes
import ctypes.util
import mmap
import sys

import pytest

from knurlogic.machine.memory.file_cache import Cached

PAGES = 256


def _resident(path) -> int:
    """How many of the file's pages are in memory (mincore)."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    size = path.stat().st_size
    n = -(-size // mmap.PAGESIZE)
    seen = (ctypes.c_char * n)()
    with path.open("rb") as f:
        at = libc.mmap(None, size, 1, 1, f.fileno(), 0)
    try:
        assert libc.mincore(ctypes.c_void_p(at), ctypes.c_size_t(size),
                            seen) == 0
    finally:
        libc.munmap(ctypes.c_void_p(at), ctypes.c_size_t(size))
    return sum(b & 1 for b in bytes(seen))


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS's file cache")
def test_a_dropped_file_leaves_memory_and_reads_the_same(tmp_path):
    f = tmp_path / "w"
    data = bytes(range(256)) * (PAGES * mmap.PAGESIZE // 256)
    f.write_bytes(data)
    assert f.read_bytes() == data
    import os
    fd = os.open(f, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    assert _resident(f) == PAGES
    with Cached([f]) as cached:
        cached.drop()
        assert _resident(f) == 0
        assert f.read_bytes() == data
        cached.drop()
        assert _resident(f) == 0


def test_a_file_that_cannot_be_mapped_is_left_alone(tmp_path):
    (tmp_path / "empty").touch()
    with Cached([tmp_path / "gone", tmp_path / "empty"]) as cached:
        cached.drop()
