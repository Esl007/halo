"""Free check: does the training text Halo would render match what our exam server sends the model?

For every lesson: (1) render as sft3 trained it (enable_thinking=False), (2) render with the template's defaults (what a
trainer that passes no kwargs sees), (3) for every assistant turn k, render the SERVING prompt for messages[:k] with
add_generation_prompt=True, enable_thinking=False (exactly what vLLM is asked at eval) and require it to be a prefix of the
training text. Uses plain jinja2 with transformers' render settings (trim_blocks, lstrip_blocks, tojson)."""
import json
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment


def make_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise ValueError(msg)
    env.globals["raise_exception"] = raise_exception
    return env


def main(template_path, lesson_files):
    tpl = make_env().from_string(open(template_path).read())
    r = lambda msgs, tools, **kw: tpl.render(messages=msgs, tools=tools, bos_token="", eos_token="<|im_end|>", **kw)
    n = bad_default = bad_prefix = turns = 0
    first_bad = None
    for f in lesson_files:
        for line in open(f):
            les = json.loads(line)
            msgs, tools = les["messages"], les.get("tools") or None
            t_off = r(msgs, tools, enable_thinking=False, add_generation_prompt=False)
            t_def = r(msgs, tools, add_generation_prompt=False)
            n += 1
            if t_off != t_def:
                bad_default += 1
                first_bad = first_bad or ("default-vs-off", f, les["meta"], t_off[:0])
            for k, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                turns += 1
                p = r(msgs[:k], tools, enable_thinking=False, add_generation_prompt=True)
                if not t_off.startswith(p):
                    bad_prefix += 1
                    if first_bad is None:
                        i = next(i for i, (a, b) in enumerate(zip(p, t_off)) if a != b)
                        first_bad = ("prefix", f, les["meta"].get("trial_seed"), k, repr(p[i - 80:i + 80]), repr(t_off[i - 80:i + 80]))
    print(f"lessons {n}, assistant turns {turns}")
    print(f"default render != thinking-off render: {bad_default}")
    print(f"serving prompt NOT a prefix of training text: {bad_prefix}")
    if first_bad:
        print("first problem:", first_bad)
    # show what one assistant turn looks like at the boundary
    les = json.loads(open(lesson_files[0]).readline())
    msgs, tools = les["messages"], les.get("tools") or None
    k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    p = r(msgs[:k], tools, enable_thinking=False, add_generation_prompt=True)
    t = r(msgs, tools, enable_thinking=False)
    print("serving prompt tail:", repr(p[-60:]))
    print("training text at that point:", repr(t[len(p) - 60:len(p) + 160]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
