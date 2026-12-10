"""The 8B backup brain by SWAP (fix 1 of round 2).

While the 4B brain and the reflex run, only 1-2.5 GB of RAM is free: the 8B (4.9 GB) can never be loaded next to them.
So all the escalations of one task are collected and run in one swap:

  1. save the 4B's slot (its reading) to the SSD            -> swap_out_s (with step 2)
  2. stop the 4B and the reflex
  3. check the free RAM (only the share of the 8B that sits on the CPU counts) and start the 8B split across the
     card and the processor                                  -> load_s
  4. run the escalations
  5. stop the 8B, start the 4B (and the reflex) again, load the saved reading back   -> swap_back_s

Anything that fails is a clear note and the escalations are skipped; the 4B is always started again.
"""
import time
import uuid
from dataclasses import dataclass, field

from . import config
from .engine import Engine, free_ram_gb

CPU_MARGIN_GB = 0.5          # spare RAM wanted beyond what the 8B's processor share needs
TOTAL_LAYERS = config.CARD_MODELS["8b"]["layers"]


def cpu_share_gb(model_size_bytes: float, args, total_layers: int = TOTAL_LAYERS) -> float:
    """RAM the 8B needs on the processor: file size x (layers on the processor / all layers). -ngl N puts N of the
    layers on the card ("-ngl 0" or no -ngl: everything on the processor)."""
    a = [str(x) for x in args]
    try:
        on_card = int(a[a.index("-ngl") + 1]) if "-dev" in a and a[a.index("-dev") + 1] not in ("none", "cpu") else 0
    except (ValueError, IndexError):
        on_card = 0
    on_card = max(0, min(on_card, total_layers))
    return model_size_bytes / 1e9 * (total_layers - on_card) / total_layers


@dataclass
class SwapReport:
    ok: bool = False
    note: str = ""
    swap_out_s: float = 0.0
    load_s: float = 0.0
    run_s: float = 0.0
    swap_back_s: float = 0.0
    slot_saved: bool = False
    slot_restored: bool = False
    notes: list = field(default_factory=list)

    def timings(self) -> dict:
        return {"swap_out_s": self.swap_out_s, "load_s": self.load_s, "run_s": self.run_s, "swap_back_s": self.swap_back_s}


class Swapper:
    def __init__(self, brain, reflex, model, args=None, port=None, free_ram=None, make_engine=None, clock=time.time):
        self.brain, self.reflex, self.model = brain, reflex, model
        self.args = list(args if args is not None else config.big_args())
        self.port = port or config.BIG_PORT
        self.free_ram = free_ram or free_ram_gb
        self.make_engine = make_engine or (lambda m, p, a: Engine("escalate", m, p, a))
        self.clock = clock

    def need_gb(self) -> float:
        try:
            size = self.model.stat().st_size
        except OSError:
            size = 0
        extra = 0.0
        if "-md" in self.args:                      # the drafter lives on the processor too
            try:
                extra = config.REFLEX_MODEL.stat().st_size / 1e9
            except OSError:
                extra = 0.7
        return cpu_share_gb(size, self.args) + extra + CPU_MARGIN_GB

    @staticmethod
    def _running(engine) -> bool:
        p = getattr(engine, "proc", None)
        return bool(p is not None and p.poll() is None) or bool(getattr(engine, "external", False))

    def run(self, jobs):
        """jobs: callables taking the running 8B engine. -> (results, SwapReport); results[i] is the job's return value
        or None when it did not run or raised (the reason is in report.notes)."""
        rep, results = SwapReport(), [None] * len(jobs)
        brain_was, reflex_was = self._running(self.brain), self._running(self.reflex)
        name = f"swap-{uuid.uuid4().hex[:12]}.bin"
        big = None
        t0 = self.clock()
        try:
            if brain_was:
                try:
                    self.brain.save_slot(name)
                    rep.slot_saved = True
                except Exception as e:
                    rep.notes.append(f"the 4B's reading was not saved ({type(e).__name__}: {str(e)[:80]}); it will be read again")
            for eng in (self.reflex, self.brain):
                try:
                    eng.stop()
                except Exception as e:
                    rep.notes.append(f"{getattr(eng, 'name', 'engine')} did not stop cleanly ({type(e).__name__})")
            rep.swap_out_s = round(self.clock() - t0, 2)
            free, need = self.free_ram(), self.need_gb()
            if free is not None and free < need:
                rep.note = f"not enough free memory for the 8B: {free:.1f} GB free, {need:.1f} GB needed"
                return results, rep
            t1 = self.clock()
            try:
                big = self.make_engine(self.model, self.port, self.args)
                big.start()
            except Exception as e:
                rep.load_s = round(self.clock() - t1, 2)
                rep.note = f"the 8B did not start ({type(e).__name__}: {str(e)[:120]})"
                return results, rep
            rep.load_s = round(getattr(big, "load_seconds", None) or (self.clock() - t1), 2)
            t2 = self.clock()
            for i, job in enumerate(jobs):
                try:
                    results[i] = job(big)
                except Exception as e:
                    rep.notes.append(f"escalation {i + 1} failed ({type(e).__name__}: {str(e)[:100]})")
            rep.run_s = round(self.clock() - t2, 2)
            rep.ok = True
            return results, rep
        finally:
            if big is not None:
                try:
                    big.stop()
                except Exception:
                    pass
            t3 = self.clock()
            try:
                if brain_was:
                    self.brain.start()
                    if rep.slot_saved:
                        try:
                            self.brain.restore_slot(name)
                            rep.slot_restored = True
                        except Exception as e:
                            rep.notes.append(f"the 4B's reading was not restored ({type(e).__name__}: {str(e)[:80]})")
                if reflex_was:
                    self.reflex.start()
            except Exception as e:
                rep.notes.append(f"the 4B did not come back at once ({type(e).__name__}: {str(e)[:100]}); it starts at the next request")
            if rep.slot_saved:
                try:
                    (config.KV / name).unlink()           # Atlas's own temporary file
                except OSError:
                    pass
            rep.swap_back_s = round(self.clock() - t3, 2)
