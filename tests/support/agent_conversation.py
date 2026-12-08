"""A coding agent's conversation and a transformers-style render, shared by
the chat-template tests (test_deepseek_v4, test_template_cache_prefix)."""
import copy

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"},
                                  "lines": {"type": "integer"}},
                   "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search.",
        "parameters": {"type": "object",
                       "properties": {"pattern": {"type": "string"},
                                      "flags": {"type": "array"}}}}}]


def render(template, messages, tools=None, gen=True, bos="", **kw):
    """`messages` through `template` the way transformers renders a chat
    template."""
    from transformers.utils import chat_template_utils as cu
    extra = {"tools": tools} if tools else {}
    out, _ = cu.render_jinja_template(
        conversations=[copy.deepcopy(messages)], chat_template=template,
        add_generation_prompt=gen, bos_token=bos, **extra, **kw)
    return out[0]


def call(i, name="read_file", **args):
    return {"id": f"t{i}", "type": "function",
            "function": {"name": name, "arguments": args or {"path": f"f{i}"}}}


def agent(rounds=3, reasoning=True):
    """goal, then tool rounds (one parallel), then the answer."""
    h = [{"role": "system", "content": "You are a coding agent."},
         {"role": "user", "content": "Goal: read the files."}]
    for i in range(rounds):
        a = {"role": "assistant", "content": "" if i else "Reading.",
             "tool_calls": [call(i, lines=5 * i, path=f"f{i}")]}
        if i == 1:
            a["tool_calls"].append(call(10 + i, "grep", pattern="x|y",
                                         flags=["-n", True, None]))
        if reasoning:
            a["reasoning_content"] = f"step {i}"
        h.append(a)
        if i == 1:     # results out of call order: sorted back
            h.append({"role": "tool", "tool_call_id": "t11",
                      "content": "grep hit"})
        h.append({"role": "tool", "tool_call_id": f"t{i}",
                  "content": f"contents of f{i}"})
    h.append({"role": "assistant", "content": "Done: three files.",
              **({"reasoning_content": "all read"} if reasoning else {})})
    return h


def steps(history):
    """The lengths at which an agent asks for its next turn: after each
    tool round's last result."""
    return [i + 1 for i, m in enumerate(history) if m["role"] == "tool"
            and (i + 1 == len(history) or history[i + 1]["role"] != "tool")]
