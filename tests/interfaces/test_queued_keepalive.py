"""A streamed request still queued is kept alive, and cancelled when its
client goes away (interfaces/http/server.py queued).

Before: nothing was written until the job's first event, so a client that
hung up or timed out while its request waited in the queue could not be
noticed, and the job prefilled for nobody ahead of live requests.
"""
import queue

from knurlogic.interfaces.http import server as S


class _Job:
    def __init__(self):
        self.outbox = queue.Queue()
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


class _Reply:
    def __init__(self, job):
        self.job = job

    def first(self, timeout=None):
        return self.job.outbox.get(timeout=timeout)

    def events(self, first):
        yield b"data: " + first[1] + b"\n\n"
        yield b"data: [DONE]\n\n"


def test_keepalives_while_queued_then_the_reply(monkeypatch):
    monkeypatch.setattr(S, "QUEUED_KEEPALIVE_S", 0.01)
    job = _Job()
    gen = S.queued(job, _Reply(job))
    assert next(gen) == b": keepalive queued\n\n"
    assert next(gen) == b": keepalive queued\n\n"
    job.outbox.put(("delta", b"hi"))
    rest = list(gen)
    assert rest[-2:] == [b"data: hi\n\n", b"data: [DONE]\n\n"]
    assert all(c.startswith(b": keepalive") for c in rest[:-2])


def test_a_client_that_left_cancels_the_queued_job(monkeypatch):
    monkeypatch.setattr(S, "QUEUED_KEEPALIVE_S", 0.01)
    job = _Job()
    gen = S.queued(job, _Reply(job))
    next(gen)
    # the handler's write failed: it closes the iterator
    gen.close()
    assert job.cancelled


def test_a_refusal_after_the_200_is_an_error_event(monkeypatch):
    monkeypatch.setattr(S, "QUEUED_KEEPALIVE_S", 0.01)
    job = _Job()
    job.outbox.put(("error", ValueError("prompt too long")))
    out = list(S.queued(job, _Reply(job)))
    assert out[-1] == b"data: [DONE]\n\n"
    assert b"error" in out[-2]
    assert job.cancelled


def _decoding(monkeypatch, *events):
    """A real chat stream (openai.Reply.events) whose reasoning the client
    excludes, fed `events` in turn: ("wait", s) sleeps first."""
    import threading
    import time

    from knurlogic.engine.runtime.request import Delta
    from knurlogic.interfaces.http import openai as O
    monkeypatch.setattr(O, "KEEPALIVE_S", 0.05)
    job, ctx = O.build_job({"messages": [{"role": "user", "content": "hi"}],
                            "stream": True, "reasoning": {"exclude": True}},
                           chat=True, translate=lambda body, kw: (kw, None))
    reply = O.Reply(job, ctx)

    def feed():
        for e in events:
            if e[0] == "wait":
                time.sleep(e[1])
            else:
                job.outbox.put(e)
    threading.Thread(target=feed, daemon=True).start()
    first = job.outbox.get(timeout=5)
    return list(reply.events(first)), Delta


def test_a_silent_decode_is_kept_alive(monkeypatch):
    """Excluded reasoning shows nothing and a tool call being parsed puts
    nothing in the outbox; either way, past KEEPALIVE_S without bytes the
    stream writes a keepalive comment, so a client's idle-read timeout
    never fires on a request that is generating (Chuck, 2026-11-03)."""
    from knurlogic.engine.runtime.request import Delta
    think = ("delta", Delta(reasoning="hmm "))
    out, _ = _decoding(monkeypatch, think, ("wait", 0.08), think,
                       ("wait", 0.2),                 # nothing at all
                       ("delta", Delta(content="ok", finish="stop")),
                       ("done", {"prompt_tokens": 1, "completion_tokens": 3}))
    keep = [c for c in out if c.startswith(b": keepalive generating")]
    assert len(keep) >= 2
    assert not any(b"hmm" in c for c in out)          # still excluded
    assert out[-1] == b"data: [DONE]\n\n"
    assert any(b'"ok"' in c for c in out)


def test_a_talking_stream_writes_no_keepalives(monkeypatch):
    from knurlogic.engine.runtime.request import Delta
    out, _ = _decoding(monkeypatch, ("delta", Delta(content="a")),
                       ("delta", Delta(content="b", finish="stop")),
                       ("done", {"prompt_tokens": 1, "completion_tokens": 2}))
    assert not any(c.startswith(b": keepalive") for c in out)
