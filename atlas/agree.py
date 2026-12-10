"""Switch "agree" for text (self-consistency): after every other check passed, one short extra call lists the numbers,
dates and times a correct answer commits to, WITHOUT seeing the answer. If the answer states a figure that this second
list does not contain, while the list holds a different figure of the same kind that the answer lacks, the answer is
marked "unsure: ...". Never repairs, only tells. Conservative on purpose: names are not compared, figures the request
itself gives are ignored, and figures are compared only with figures of the same kind (a plain "3" in "Room 3" never meets "$30"),
and a figure must also appear in the material to count as something the answer committed to."""
import re

from . import ledger as L

AGREE_TOKENS = 170
KINDS = ("number", "money", "date", "time")
MAX_MESSAGES = 2
AGREE_TEXT = ("(Atlas checking step: do not write the text yet.) List the numbers, amounts, dates and times that a correct "
              "answer to this task would state, each as a short string written exactly the way the material writes it. "
              "Include only what the task needs, nothing else.")


def _items(text: str, drop_years=True):
    text = L.LISTLINE.sub("", text)                    # "1. Step" is a list marker, not a figure
    out = []
    for kind, label, payload, _ in L.scan(text):
        it = L.Item(kind, label, payload)
        if kind in KINDS and not (drop_years and L._bare_year((kind, label, payload, None))):
            out.append(it)
    return out


def compare(answer: str, request: str, sources, independent) -> list[str]:
    """-> ["unsure: ..."] (at most two messages), [] when the two reads agree or cannot be compared."""
    ind_text = "\n".join(x for x in independent if isinstance(x, str))
    ind = _items(ind_text)
    if not ind:
        return []
    f_ind, f_ans = L._facts_of(ind_text), L._facts_of(L.LISTLINE.sub("", answer))
    f_req, f_src = L._facts_of(request), L._facts_of("\n".join(sources))
    out = []
    for a in _items(answer):
        if L.matches(a, f_ind) or L.matches(a, f_req) or not L.matches(a, f_src):
            continue
        rivals = [r for r in ind if r.kind == a.kind and not L.matches(r, f_ans)]
        if rivals:
            msg = f"unsure: the answer says {a.label.strip()} but a second read of the material gives {rivals[0].label.strip()}"
            if msg not in out:
                out.append(msg)
    return out[:MAX_MESSAGES]
