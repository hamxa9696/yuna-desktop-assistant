"""Run Atlas:   python -m atlas            (interactive)
               python -m atlas "request"  (one request)
Commands inside: /stats  /skills  /quit
"""
import json
import sys

from .ladder import Atlas

LABEL = {"seen-before": "gate 0 seen-before", "crystal": "gate 1 saved skill",
         "reflex": "gate 2 reflex (0.6B)", "brain": "gate 3 brain (8B)"}


def show(r):
    print(f"\n{r.answer}")
    for n in r.notes:
        print(f"  - {n}")
    status = "ok" if r.ok else "NOT DONE"
    print(f"  [{LABEL.get(r.gate, r.gate)} | {status} | {r.seconds:.2f} s | "
          f"AI read {r.prompt_tokens} / wrote {r.gen_tokens} words | ~{r.energy_wh * 1000:.2f} mWh est.]")


def cases_add(args) -> int:
    """Add an answer the owner approves to the case library (source 'approved'). Returns the exit code."""
    from pathlib import Path
    from . import cases, config
    from .contracts import Contract
    if len(args) != 2:
        print("usage: python -m atlas --cases-add <request.txt> <output-file>")
        return 2
    try:
        request = Path(args[0]).read_text(encoding="utf-8").strip()
        output = Path(args[1]).read_text(encoding="utf-8")
    except OSError as e:
        print(f"cannot read: {e}")
        return 2
    lib = cases.Cases(config.CASES_DIR)
    name = Path(args[1]).name
    kind = cases.kind_of(Contract(request, name, [], {}, [name]), name)
    got, cid = lib.add(request, name, output, kind, "approved")
    print(got + (f" (case {cid}, kind {kind})" if cid else ""))
    return 0 if got in ("saved", "duplicate") else 1


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--cache-stats" in sys.argv[1:]:                # the SSD cache's numbers; no engine is started
        from . import cache, config
        print(cache.Cache(config.CACHE_DIR).report())
        return
    if "--cases-stats" in sys.argv[1:]:                # the case library's numbers; no engine is started
        from . import cases, config
        print(cases.Cases(config.CASES_DIR).report())
        return
    if "--form" in sys.argv[1:]:                       # fill a web form from a note, stop before Submit
        from . import formcli
        sys.exit(formcli.run(sys.argv[sys.argv.index("--form") + 1:]))
    if "--cases-add" in sys.argv[1:]:                  # the owner approves a good answer: python -m atlas --cases-add req.txt out.md
        sys.exit(cases_add(sys.argv[sys.argv.index("--cases-add") + 1:][:2]))
    atlas = Atlas()
    atlas.warm_up()
    try:
        if len(sys.argv) > 1:
            show(atlas.handle(" ".join(sys.argv[1:])))
            return
        print("Atlas v0 - type a request (/stats, /skills, /quit). Brains are warming up in the background.")
        while True:
            try:
                req = input("\natlas> ").strip()
            except EOFError:
                break
            if not req:
                continue
            if req == "/quit":
                break
            if req == "/stats":
                print(json.dumps(atlas.memory.stats(), indent=2))
                print(f"  reflex: {atlas.reflex.restore_note} | brain: {atlas.brain.restore_note}")
                continue
            if req == "/skills":
                for c in atlas.store.items.values():
                    pat = " ".join(t if isinstance(t, str) else "{p%d}" % t["p"] for t in c.template)
                    print(f"  {c.id}  '{pat}'  uses={c.uses} fails={c.fails} {c.status}")
                continue
            show(atlas.handle(req))
    finally:
        atlas.shutdown()


if __name__ == "__main__":
    main()
