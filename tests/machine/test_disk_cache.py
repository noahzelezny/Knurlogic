"""machine/disk_cache: one file, read and written by several processes."""
import pytest

from knurlogic.machine.disk_cache import DiskCache


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def test_a_reader_sees_what_another_process_wrote_since(tmp_path):
    """The page read the measured lines once: a model server's new ones did
    not show until the page restarted."""
    page, server = DiskCache("x.json"), DiskCache("x.json")
    key = str(tmp_path)
    assert page.get(key, 1) is None
    for value in ("first", "second"):
        server.put(key, 1, value)
        server.flush()
        assert page.get(key, 1) == value


def test_a_write_keeps_what_another_process_wrote_since(tmp_path):
    one, two = DiskCache("x.json"), DiskCache("x.json")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert one.get(str(a), 1) is None and two.get(str(b), 1) is None
    one.put(str(a), 1, "a")
    one.flush()
    two.put(str(b), 1, "b")
    two.flush()
    assert (one.get(str(a), 1), one.get(str(b), 1)) == ("a", "b")


def test_an_unwritten_entry_is_not_dropped_for_the_files(tmp_path):
    one, two = DiskCache("x.json"), DiskCache("x.json")
    key = str(tmp_path)
    one.put(key, 1, "mine")
    two.put(key, 1, "theirs")
    two.flush()
    assert one.get(key, 1) == "mine"
    one.flush()
    assert two.get(key, 1) == "mine"
