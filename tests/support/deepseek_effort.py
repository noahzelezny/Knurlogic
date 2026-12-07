"""DeepSeek's encoders put the reasoning-effort text at index 0; knurlogic's
template ends the generation prompt's user turn with it instead, before the
assistant tag (past the conversation checkpoint, so the next turn's prompt
extends it; families/deepseek/templates/PROVENANCE.md, "effort"). `moved`
turns an encoder's prompt into that one, so a parity test still compares
every other byte with the maker's."""

#: the assistant turn's tag (its bars are FULLWIDTH VERTICAL LINE, U+FF5C)
ASSISTANT = "<\uff5cAssistant\uff5c>"


def moved(prompt: str, effort_text: str, bos: str) -> str:
    """`prompt` (an encoder's, `effort_text` right after `bos`) with the
    effort text moved to the end of its last user turn, before the
    generation prompt's assistant tag, after a blank line."""
    if not effort_text:
        return prompt
    head = bos + effort_text
    assert prompt.startswith(head), "the encoder's effort text is not first"
    rest = bos + prompt[len(head):]
    i = rest.rindex(ASSISTANT)
    return rest[:i] + "\n\n" + effort_text.strip() + rest[i:]
