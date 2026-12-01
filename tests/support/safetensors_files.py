"""Tiny real safetensors files for tests that read headers, not tensors."""
from __future__ import annotations

import json
import struct
from pathlib import Path


def write_safetensors(path: Path, keys, metadata: dict | None = None,
                      size: int = 0) -> Path:
    """A length-prefixed JSON header naming `keys` (one F32 each), extended
    sparsely to `size` bytes when that is larger (so GiB sizes cost no
    disk). Written, not mocked: the code under test parses the header and
    stats the file."""
    hdr: dict = {k: {"dtype": "F32", "shape": [1],
                     "data_offsets": [4 * i, 4 * i + 4]}
                 for i, k in enumerate(keys)}
    if metadata:
        hdr["__metadata__"] = metadata
    blob = json.dumps(hdr).encode()
    body = struct.pack("<Q", len(blob)) + blob + b"\0" * (4 * len(keys))
    with open(path, "wb") as fh:
        fh.write(body)
        fh.truncate(max(size, len(body)))
    return path
