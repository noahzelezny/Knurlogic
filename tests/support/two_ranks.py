"""The environment of a two-process ring on 127.0.0.1 (not a test module).

`as_cluster` gives both ranks what a cluster rank gets from its page
(cluster/starting.RANK_MLX_ENV): a test ring run without it passed while
every real ring computed the Qwen4 split's n-gram lookup differently run
to run (vendored edit 15, families/qwen/architecture/PROVENANCE.md).
Those rings share xdist_group("fast_synch_rings") and run one at a time:
every ring test run with it at once under pytest -n 8 was followed by the
test Mac rebooting (2026-12-08; a guess at the cause, no panic report was
written)."""
import json
import os
import sys
from pathlib import Path

from fake_cluster import free_port

from knurlogic.cluster.starting import RANK_MLX_ENV

#: tests/support, where the ring workers live
SUPPORT = Path(__file__).resolve().parent


def ring_env(tmp_path: Path, hosts_name: str = "hosts.json", *,
             as_cluster: bool = False, **extra: str) -> dict:
    """os.environ plus a two-rank hostfile written under `tmp_path`, `src`
    and tests/support on PYTHONPATH, `extra`, and -- `as_cluster` -- the
    ranks' mlx environment. Each rank adds its own MLX_RANK. A test passing
    `as_cluster` is marked xdist_group("fast_synch_rings"): fast synch spins a
    core per rank on the GPU, and a dozen such rings at once timed out."""
    hosts = tmp_path / hosts_name
    hosts.write_text(json.dumps([[f"127.0.0.1:{free_port()}"],
                                 [f"127.0.0.1:{free_port()}"]]))
    path = [str(SUPPORT.parents[1] / "src"), str(SUPPORT), *sys.path]
    mlx_env = RANK_MLX_ENV if as_cluster else {}
    return dict(os.environ, **mlx_env, **extra, MLX_HOSTFILE=str(hosts),
                PYTHONPATH=os.pathsep.join(path))
