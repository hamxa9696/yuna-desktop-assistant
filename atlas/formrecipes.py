"""Form recipes on disk (skill crystals for forms): learn once, replay with no AI, repair when the page changes.

Ladder for "fill this form from this note":
  1. recipe on disk?  -> code fills email/phone/amount; AI pulls only the other blanks (or none, if data is structured)
  2. no recipe        -> AI reads the form map once; after the owner confirms the result, a recipe is learned
  3. recipe broken (a label vanished) -> code tries a close label match; if none, AI re-maps only the missing fields
Never clicks submit / send / pay.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from atlas import formfill as ff
from atlas.pagemap import EXTRACT_JS

ROOT = Path(__file__).resolve().parent.parent / "workspace" / "recipes" / "forms"
TYPE_OF_ROLE = {"textbox:email": "email", "textbox:tel": "phone", "textbox:number": "amount",
                "textbox:multiline": "note"}


def key_for(url: str) -> str:
    u = urlparse(url)
    raw = (u.netloc + u.path) if u.netloc else Path(u.path).name
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")[:80] or "page"


def slot_name(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40] or "field"


def path_for(url: str, root: Path = ROOT) -> Path:
    return root / (key_for(url) + ".json")


def load(url: str, root: Path = ROOT) -> dict | None:
    p = path_for(url, root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(recipe: dict, root: Path = ROOT) -> Path:
    p = path_for(recipe["url"], root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recipe, indent=1), encoding="utf-8")
    return p


def learn(url: str, items: list[dict], hints: dict | None = None) -> dict:
    """Recipe from the form's own controls: every fillable field becomes a named blank.
    Email/phone/number fields are filled by code; checkboxes need a quote; selects keep their options."""
    fields, types, checks, options = {}, {}, [], {}
    for it in items:
        name = slot_name(it["label"])
        while name in fields:
            name += "_2"
        fields[name] = it["label"]
        if it["role"] in TYPE_OF_ROLE:
            types[name] = TYPE_OF_ROLE[it["role"]]
        elif it["role"] == "checkbox":
            checks.append(name)
        elif it["role"] == "select" and it.get("options"):
            options[name] = [o for o in it["options"] if o]
    r = ff.make_recipe(url, {}, fields, types=types, hints=hints or {}, checks=checks)
    r["options"] = options
    r["uses"] = 0
    return r


def repair(page, recipe: dict, missing: list[str], use_ai: bool = True) -> list[str]:
    """Re-point blanks whose label vanished. Code first (close spelling), AI only for what is left.
    Returns the labels that could not be repaired."""
    items = ff.form_items(page.evaluate(EXTRACT_JS))
    labels = [i["label"] for i in items]
    taken = set(recipe["fields"].values())
    left = []
    for old in missing:
        free = [l for l in labels if l not in taken]
        m = difflib.get_close_matches(old, free, n=1, cutoff=0.6)
        if m:
            slot = next(s for s, l in recipe["fields"].items() if l == old)
            recipe["fields"][slot] = m[0]
            taken.add(m[0])
        else:
            left.append(old)
    if left and use_ai:
        free_items = [i for i in items if i["label"] not in taken]
        if free_items:
            ids = [i["id"] for i in free_items]
            schema = {"type": "object", "properties": {"map": {"type": "array", "items": {"type": "object", "properties": {
                "old": {"type": "string", "enum": left}, "id": {"type": "integer", "enum": ids}}, "required": ["old", "id"]}}},
                "required": ["map"]}
            prompt = ("A form changed. For each old field name, pick the new field that means the same thing. "
                      "Skip it if none does.\nOLD: %s\nNEW FORM:\n%s" % (", ".join(left), ff.form_map(free_items)))
            ans, _ = ff.ask_model(prompt, schema, 200)
            by_id = {i["id"]: i for i in free_items}
            for m in ans.get("map", []):
                if m.get("old") in left and m.get("id") in by_id:
                    slot = next(s for s, l in recipe["fields"].items() if l == m["old"])
                    recipe["fields"][slot] = by_id[m["id"]]["label"]
                    left.remove(m["old"])
    return left


def ask_console(question: str) -> bool:
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


def fill(page, url: str, note: str | None = None, data: dict | None = None, root: Path = ROOT,
         confirm=ask_console, hints: dict | None = None) -> dict:
    """The ladder. Give a free-text note, or structured data (slot -> value) for a zero-AI fill."""
    recipe = load(url, root)
    if recipe is None:
        if note is None:
            raise ValueError("no recipe yet for this form: give a note the first time")
        res = ff.fill_with_ai(page, note, hints=" ".join((hints or {}).values()))
        res["gate"] = "ai-first-time"
        shown = "\n".join("  %s = %s" % (k, v) for k, v in res["read_back"].items() if v and v != "no")
        if not res.get("broken") and not res["mismatched"] and confirm("Filled (NOT submitted):\n%s\nIs this right? Save as a recipe?" % shown):
            r = learn(url, ff.form_items(page.evaluate(EXTRACT_JS)), hints)
            res["recipe_saved"] = str(save(r, root))
        return res
    if data is None:
        data, stats = ff.slots_from_note(recipe, note or "", recipe.get("options"), fast=True)
        gate = "recipe+ai-blanks"
    else:
        stats, gate = {"read_tok": 0, "write_tok": 0, "model_s": 0}, "recipe-no-ai"
    res = ff.fill_with_recipe(page, recipe, data)
    if res["missing"]:
        still = repair(page, recipe, res["missing"])
        res["repaired"] = [m for m in res["missing"] if m not in still]
        res["unrepaired"] = still
        if res["repaired"]:
            save(recipe, root)
            res = dict(ff.fill_with_recipe(page, recipe, data), repaired=res["repaired"], unrepaired=still)
    recipe["uses"] = recipe.get("uses", 0) + 1
    save(recipe, root)
    res.update(stats)
    res["seconds"] = round(res["seconds"] + stats.get("model_s", 0), 2)
    res["gate"] = gate
    return res
