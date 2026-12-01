"""Drafting: an artifact's MTP head, bound to the loaded model.

The batch engine (engine/mtp/batch_generator.MTPBatchGenerator) drafts
with it; the scheduler hands it the head when one is bound. DRAFT is the
process's drafting state; every module reaches it by attribute at call
time (`binding.DRAFT[...]`), never a copy taken at import, which is also
what lets a test swap it out. Imports no mlx.
"""

from __future__ import annotations

#: Drafting: the bound head and its counters.
#: `sidecar` is the bound head's file ({name, bytes}, read by
#: prompt_cache/disk.draft_of): a saved head cache made by another file of
#: the same class is not reused.
DRAFT: dict = {"head": None, "spec": None, "sidecar": None, "why": "",
               "on": False,
               "requests": 0, "steps": 0, "accepted": 0,
               "committed_drafts": 0,
               "batch_installed": False}

# An artifact that ships a multi-token-prediction head carries weights mlx-lm
# will never run: it has no MTP path at all, and neither does upstream exo.
# knurlogic does, so a head beside the weights is simply used -- no flag, no
# environment variable, no mode file.


def drafting_status() -> dict:
    """What drafting is doing, for `/status.json` and the startup line."""
    d = dict(DRAFT)
    d.pop("head", None)
    d.pop("sidecar", None)
    spec = d.pop("spec", None)
    d.pop("batch_installed", None)
    d["family"] = getattr(spec, "name", "")
    # the head's hit rate, and the drafts that went out as tokens per step
    # (lower in a batch: one row's rejection rolls every row back)
    d["acceptance"] = (d["accepted"] / d["steps"]) if d["steps"] else None
    d["committed_per_step"] = ((d["committed_drafts"] / d["steps"])
                               if d["steps"] else None)
    d["drafts_now"] = bool(d["on"])
    return d


def bind_head(model_path: str):
    """Load the drafting head beside this artifact, if there is one.

    Absent is the ordinary case and not an error: sidecars are named outside
    mlx-lm's `model*.safetensors` glob precisely so a directory carrying one
    still loads normally through the stock loader.
    """
    from knurlogic.engine.model import state
    from knurlogic.engine.mtp import find_head, unarmed_sidecars

    # a new model's counters start at zero: after a switch to one with no
    # head, /status.json showed the previous model's acceptance as current
    DRAFT.update(steps=0, accepted=0, committed_drafts=0)
    found = find_head(model_path)
    if found is None:
        DRAFT.update(on=False, why="; ".join(
            unarmed_sidecars(model_path).values())
            or "no drafting head beside the weights")
        return None
    prov = state.SERVED.get("provider")
    model = getattr(prov, "model", None) if prov else None
    if model is None:
        DRAFT.update(on=False, why="model not loaded yet")
        return None
    try:
        from knurlogic.engine.mtp.registry import load_head
        head, spec = load_head(model, sidecar=found.path)
    # a head that will not bind is reported, not a crash; the model serves without one
    except Exception as e:
        # A head that will not bind is a fact worth printing, not a crash:
        # the model serves perfectly well without one.
        DRAFT.update(on=False, why=f"{type(e).__name__}: {e}")
        return None
    DRAFT.update(head=head, spec=spec, on=True,
                 sidecar={"name": found.path.name,
                          "bytes": found.bytes_on_disk},
                 why=f"{found.path.name}, {found.gib:.2f} GiB")
    return head
