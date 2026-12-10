"""Switches "select" and "agree" for code (CodeT idea): candidates that give the same output on the same inputs are
more likely right. Inputs come from the task (codecheck seeds), never from the model, so this costs no extra AI call.
Candidates run in a separate Python process (isolated mode, empty temporary folder, time limit), after the owner said yes."""
import json
import subprocess
import sys
import tempfile

HARNESS = r'''
import json, sys
src, fn, inputs = json.loads(sys.stdin.read())
g = {"__name__": "atlas_codet"}
out = []
try:
    exec(compile(src, "code", "exec"), g)
    f = g.get(fn)
except BaseException as e:
    f = None
for x in inputs:
    try:
        out.append("ok:" + repr(f(x)) if f else "!missing")
    except BaseException as e:
        out.append("!" + type(e).__name__)
print(json.dumps(out))
'''


def outputs(code: str, fn: str, inputs: list, timeout=20) -> list:
    """One entry per input: 'ok:<repr>' or '!ErrorName'. A crash or timeout gives '!crash' for every input."""
    bad = ["!crash"] * len(inputs)
    if not fn or not inputs:
        return bad
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", HARNESS], input=json.dumps([code, fn, inputs]),
                               cwd=d, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
            got = json.loads(r.stdout.strip().splitlines()[-1])
            return got if isinstance(got, list) and len(got) == len(inputs) else bad
        except Exception:
            return bad


def agreement(codes: list, fn: str, inputs: list, run=outputs) -> list:
    """For each candidate: on how many (input, other candidate) pairs the two outputs are equal. Crashes never agree.
    Returns zeros when there is nothing to compare. With exactly 2 candidates both scores are always equal (the relation is
    symmetric), so the result cannot tell them apart: callers use it only with 3 or more candidates."""
    if len(codes) < 2 or not inputs:
        return [0] * len(codes)
    outs = [run(c, fn, inputs) for c in codes]
    score = []
    for i, a in enumerate(outs):
        s = 0
        for j, b in enumerate(outs):
            if i != j:
                s += sum(1 for x, y in zip(a, b) if x == y and x not in ("!crash", "!missing"))
        score.append(s)
    return score
