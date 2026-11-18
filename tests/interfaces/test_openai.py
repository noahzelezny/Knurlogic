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
