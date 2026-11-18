"""The OpenAI chat body -> a Job: request fields read by build_job."""

import pytest

from knurlogic.interfaces.http import openai as O


def _job(**body):
    job, _ = O.build_job({"messages": [{"role": "user", "content": "hi"}],
                          **body}, chat=True, sampling_defaults={})
    return job


def test_continue_final_message_reaches_the_prompt_request():
    assert _job(continue_final_message=True).request.continue_final is True
    assert _job().request.continue_final is False


@pytest.mark.parametrize("value", ["yes", 1])
def test_a_non_boolean_continue_final_message_is_a_400(value):
    with pytest.raises(O.ApiError) as e:
        _job(continue_final_message=value)
    assert e.value.status == 400


def test_prompt_logprobs_reaches_the_job():
    assert _job(prompt_logprobs=5).prompt_logprobs == 5
    assert _job().prompt_logprobs == 0


@pytest.mark.parametrize("value", [0, -2, "3", True, 1.5])
def test_a_bad_prompt_logprobs_is_a_400(value):
    with pytest.raises(O.ApiError) as e:
        _job(prompt_logprobs=value)
    assert e.value.status == 400 and e.value.param == "prompt_logprobs"


def test_prompt_logprobs_with_images_is_a_400():
    img = {"type": "image_url",
           "image_url": {"url": "data:image/png;base64,AAAA"}}
    with pytest.raises(O.ApiError) as e:
        O.build_job({"messages": [{"role": "user", "content": [img]}],
                     "prompt_logprobs": 2}, chat=True, sampling_defaults={},
                    has_vision=lambda: True)
    assert e.value.status == 400 and e.value.param == "prompt_logprobs"


SCORED = [(7, -0.5, [(7, -0.5), (9, -1.25)]), (8, -2.0, [(4, -0.1),
                                                          (8, -2.0)])]


def _reply(stream: bool):
    import queue
    from types import SimpleNamespace

    from knurlogic.engine.runtime.request import Delta
    q: queue.Queue = queue.Queue()
    for d in (Delta(prompt_logprobs=list(SCORED)), Delta(content="ok"),
              Delta(finish="stop")):
        q.put(("delta", d))
    q.put(("done", {}))
    ctx = {"chat": True, "exclude": False, "model": "m", "stream": stream,
           "include_usage": False, "applied": []}
    return O.Reply(SimpleNamespace(outbox=q), ctx, decode=lambda t: f"<{t}>")


WANT = [{"token": "<7>", "id": 7, "logprob": -0.5,
         "top_logprobs": [{"token": "<7>", "id": 7, "logprob": -0.5},
                          {"token": "<9>", "id": 9, "logprob": -1.25}]},
        {"token": "<8>", "id": 8, "logprob": -2.0,
         "top_logprobs": [{"token": "<4>", "id": 4, "logprob": -0.1},
                          {"token": "<8>", "id": 8, "logprob": -2.0}]}]


def test_prompt_logprobs_are_on_the_choice_oldest_first():
    r = _reply(False)
    choice = r.complete(r.first())["choices"][0]
    assert choice["prompt_logprobs"] == WANT
    assert choice["message"]["content"] == "ok"


def test_a_stream_sends_prompt_logprobs_in_a_chunk_before_the_reply():
    import json
    r = _reply(True)
    chunks = [json.loads(c.decode()[6:])["choices"][0]
              for c in r.events(r.first()) if c.startswith(b"data: {")]
    have = [i for i, c in enumerate(chunks) if "prompt_logprobs" in c]
    text = [i for i, c in enumerate(chunks) if c["delta"].get("content")]
    assert len(have) == 1 and chunks[have[0]]["prompt_logprobs"] == WANT
    assert have[0] < text[0]
