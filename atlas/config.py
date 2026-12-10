"""Atlas settings: paths, models and engine options (values measured in Tests A and C)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CRYSTALS = DATA / "crystals"
# Learned state (plans, lessons, cases, SSD cache). ATLAS_STATE gives each experiment arm its own, so one arm never
# profits from what another arm learned (four-arm comparison, bench/run_four_arms.sh).
STATE = (ROOT / os.environ["ATLAS_STATE"]) if os.environ.get("ATLAS_STATE") else DATA     # relative = under the project
if os.environ.get("ATLAS_STATE"):
    STATE.mkdir(parents=True, exist_ok=True)
PLANS = STATE / "plans.json"            # switch "compile": plans of requests that passed every check (compiler.py)
CASES_DIR = STATE / "cases"            # switch "cases": library of good past answers (atlas/cases.py)
LESSONS = STATE / "lessons.json"       # switch "lessons": short generic rules learned from repaired mistakes
KV = DATA / "kv"
LOGS = DATA / "logs"
DB = DATA / "atlas.db"
WORKSPACE = Path(os.environ.get("ATLAS_WORKSPACE", ROOT / "workspace"))
SERVER = ROOT / "engine" / "vulkan" / "llama-server.exe"


def ollama_model(name: str, tag: str) -> Path:
    """Find the GGUF file Ollama stored for e.g. qwen3:8b (reused, no download)."""
    base = Path(os.environ["USERPROFILE"]) / ".ollama" / "models"
    manifest = base / "manifests" / "registry.ollama.ai" / "library" / name / tag
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(l["digest"] for l in layers if l["mediaType"].endswith(".model"))
    return base / "blobs" / digest.replace(":", "-")


REFLEX_MODEL = Path(os.environ.get("ATLAS_REFLEX", ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"))


BRAIN_4B = ROOT / "models" / "qwen3-4b" / "Qwen3-4B-Q4_K_M.gguf"      # official Qwen/Qwen3-4B-GGUF (2.5 GB)


def brain_model(profile=None, env=None) -> Path:
    """Which brain: ATLAS_BRAIN = a .gguf path, or the short names 8b / 4b. Without it: the 4B when the
    4b-card engine profile is on, otherwise the qwen3:8b file Ollama already has."""
    env = os.environ if env is None else env
    want = env.get("ATLAS_BRAIN", "").strip()
    if not want:
        want = "4b" if "4b-card" in (engine_profile(env) if profile is None else set(profile)) else "8b"
    if want.lower() in ("4b", "qwen3-4b", "qwen3:4b"):
        return BRAIN_4B
    if want.lower() in ("8b", "qwen3-8b", "qwen3:8b"):
        return ollama_model("qwen3", "8b")
    return Path(want)


# ---- Engine switches (design/HARDWARE-DESIGN.md). With none of these variables set, the engines start with exactly
# the options used until 2026-12-05, so nothing changes before a profile has been measured (bench/engine_ab.py).
#   ATLAS_ENGINE_PROFILE  comma list of profiles:
#       diet       smaller short-term memory: -c 8192 -np 2 --cache-ram 1024. While ATLAS_K > 1 (best-of-K writing
#                  needs K+1 slots) it keeps -c 20480 -np 5 and only caps the prompt cache.
#       kv8        8-bit short-term memory: -fa on -ctk q8_0 -ctv q8_0. Saved readings made without it are read again once.
#       split      part of the brain on the AMD card: -dev Vulkan1 -ngl N. N = ATLAS_BRAIN_NGL, else the most layers
#                  that fit the card for this memory size (20 with diet + kv8). The reflex moves to the processor
#                  and the drafter stays there (-ngld 0 -devd none), so the card belongs to the brain.
#       candidate  = split + kv8 + diet: the set-up measured best on 2026-12-05 (llama-bench: reads 16.5, writes 5.18
#                  words/s against 13.1 / 3.87 today):  -dev Vulkan1 -ngl 20 -t 8 -tb 8 -fa on -ctk q8_0 -ctv q8_0 --no-op-offload
#       4b-card    Qwen3-4B entirely on the card (-ngl 37 = all 36 layers + output; measured 2026-12-05: reads 46,
#                  writes 8.7 words/s). One 4,096-word slot, so best-of-K writing is off (K = 1). Add kv8 for more
#                  spare card memory (about 3.0 GB used instead of 3.3). Model: models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf.
#                  For a first quality check:  ATLAS_ENGINE_PROFILE=4b-card,kv8,diet  ATLAS_DRAFT=off  ATLAS_K=1
#   ATLAS_BRAIN           brain model: a .gguf path, or 8b / 4b
#   ATLAS_BRAIN_NGL       layers on the card (first try; the launcher steps down by 2 when the card runs out of memory)
#   ATLAS_BRAIN_EXPERTS   MoE brain: experts called per word (e.g. 6; unset = model default).
#   ATLAS_BRAIN_OPOFF     1 = let the card help the processor layers (reads faster, writes slower). Default 0 = --no-op-offload.
#   ATLAS_BRAIN_THREADS   default 8
#   ATLAS_DRAFT           on (default) | off;  ATLAS_DRAFT_N_MAX / _N_MIN / _P_MIN -> --spec-draft-n-max / -n-min / -p-min;
#                         ATLAS_DRAFT_POLL=0 -> --poll 0 --spec-draft-poll 0 (HARDWARE-DESIGN action 3)
#   ATLAS_ENGINE_GUARD    what the launcher does when another engine is in the way (atlas/engine.py):
#       refuse (default) = stop with a clear message · free = use another free port · reuse = use the engine that
#       is already there, on purpose · legacy = no check (as before 2026-12-05: Atlas may talk to an old engine)
#   ATLAS_ENGINE_JOB      1 (default) = Windows also stops the engines when this Python process is killed
#   ATLAS_KV_LIB          1 = saved-reading library on (atlas/kvlib.py): beginnings of prompts that are sent again
#                         are kept on the SSD and loaded instead of read. ATLAS_KV_LIB_MB = its size cap (default 2048).
KV_LIB = os.environ.get("ATLAS_KV_LIB", "0").strip().lower() in ("1", "on", "true")
KV_LIB_MB = float(os.environ.get("ATLAS_KV_LIB_MB", "2048"))
ENGINE_GUARD = os.environ.get("ATLAS_ENGINE_GUARD", "refuse").strip().lower()
ENGINE_JOB = os.environ.get("ATLAS_ENGINE_JOB", "1").strip().lower() not in ("0", "off", "")
CACHE_DIR = STATE / "cache"                 # the organised SSD cache (atlas/cache.py), feature "cache"
CACHE_MB = float(os.environ.get("ATLAS_CACHE_MB", "2048"))      # size cap for its prefix blobs
ENGINE_PIDS = DATA / "engines.json"      # engines started by Atlas, so that a later run can report leftovers
NGL_RETRIES = 2                          # card out of memory at start: try again with 2 layers fewer, this many times

# Card memory (AMD WX3200), in GB. Weights follow llama.cpp's -ngl order (output layer first, then the last layers),
# sizes from design/hwsim.py. Working buffer: 0.32 GB measured for the 8B on 2026-12-05; the 4B's is scaled by its
# width (not measured). Known on this laptop: 3.32 GB worked (22 layers, Test A), 3.51 GB failed (24 layers with 8-bit
# memory: ErrorOutOfDeviceMemory). The budget sits between the two.
CARD_BUDGET_GB = float(os.environ.get("ATLAS_CARD_GB", "3.40"))
CARD_MODELS = {"8b": {"out": 0.511, "layer": 0.1159, "layers": 36, "buffer": 0.32, "tries": (20, 18, 16, 14, 12, 10, 8)},
               "4b": {"out": 0.319, "layer": 0.0603, "layers": 36, "buffer": 0.22, "tries": (37, 35, 33, 31, 29, 27, 25)}}
KV_WORD_BYTES = 147456                   # short-term memory per word at 16 bits (8B and 4B: 36 layers x 2 x 1024 x 2 bytes)


def card_need_gb(model: str, ngl: int, ctx: int, kv_bits: int = 16) -> float:
    """Estimated card memory for -ngl layers of a model with ctx words of short-term memory."""
    m = CARD_MODELS[model]
    n = max(0, min(int(ngl), m["layers"] + 1))
    if n == 0:
        return 0.0
    kv = ctx * KV_WORD_BYTES * (kv_bits / 16.0) * (n - 1) / m["layers"] / 1e9
    return m["out"] + (n - 1) * m["layer"] + kv + m["buffer"]


def card_layers(model: str, ctx: int, kv_bits: int = 16) -> int:
    """The most layers expected to fit on the card."""
    tries = CARD_MODELS[model]["tries"]
    return next((n for n in tries if card_need_gb(model, n, ctx, kv_bits) <= CARD_BUDGET_GB), tries[-1])


def free_ram_gb():
    """Free physical memory in GB, or None when it cannot be read (the caller then just tries)."""
    try:
        import ctypes
        import sys
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                            ("tot", "avail", "tpf", "apf", "tv", "av", "ext")]
            m = MS()
            m.l = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.avail / 1e9
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return None


def cache_ram_mb(env=None, default: int = 1024) -> int:
    """llama-server keeps old prompts in RAM ("--cache-ram", default 8 GB when the option is not given). Atlas always
    passes a cap: ATLAS_CACHE_RAM_MB, else `default` (1024), less when free RAM is low (< 2 GB: 512, < 1 GB: 256)."""
    env = os.environ if env is None else env
    try:
        if env.get("ATLAS_CACHE_RAM_MB", "").strip():
            return max(0, int(float(env["ATLAS_CACHE_RAM_MB"])))
    except ValueError:
        pass
    free = free_ram_gb()
    if free is not None and free < 1.0:
        return min(default, 256)
    if free is not None and free < 2.0:
        return min(default, 512)
    return default


# ---- Sampling (fix 4). ATLAS_SAMPLING=qwen (default): Qwen3's recommendation for non-thinking mode (pure greedy
# decoding makes loops likelier). greedy = the old behaviour (temperature 0). One named setting so that runs can compare.
SAMPLING_QWEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 1.0}
SAMPLING_SEED = 1234
SAMPLING = os.environ.get("ATLAS_SAMPLING", "qwen").strip().lower()
if SAMPLING not in ("qwen", "greedy"):
    SAMPLING = "qwen"


def sampling_params(name=None, seed_offset: int = 0) -> dict:
    """The sampling fields of a /completion request for the named setting (default: config.SAMPLING)."""
    name = SAMPLING if name is None else name
    if name == "greedy":
        return {"temperature": 0}
    return {**SAMPLING_QWEN, "seed": SAMPLING_SEED + seed_offset}


# Saved readings are keyed by the engine fingerprint (engine.Engine.fingerprint); bump this when the layout of the
# prompts changes, so that readings of the old layout are never offered again.
PROMPT_FORMAT = "2"


class EngineArgs(list):
    """Launch options, plus spare option sets the launcher may try when the engine does not start with these."""
    fallbacks = ()


def engine_profile(env=None) -> set:
    env = os.environ if env is None else env
    return _expand(filter(None, env.get("ATLAS_ENGINE_PROFILE", "").replace(" ", "").lower().split(",")))


def _expand(profile) -> set:
    prof = set(profile)
    if "candidate" in prof:
        prof |= {"split", "kv8", "diet"}
    return prof


def brain_on_card(profile=None, env=None) -> bool:
    prof = engine_profile(env) if profile is None else _expand(profile)
    return bool(prof & {"split", "4b-card"})


def brain_args(profile=None, env=None) -> list:
    """llama-server options for the brain. An empty profile gives exactly the options measured in Tests A and C:
    8B on the CPU; --no-op-offload avoids the Vulkan-build slowdown (Test C fix); Qwen3-0.6B drafting on the CPU
    was the best overall setup (+10% new code, +21% edits)."""
    env = os.environ if env is None else env
    prof = engine_profile(env) if profile is None else _expand(profile)
    k = int(env.get("ATLAS_K", "4"))
    four, card, kv8 = "4b-card" in prof, brain_on_card(prof), "kv8" in prof
    threads = env.get("ATLAS_BRAIN_THREADS", "8")
    opoff = env.get("ATLAS_BRAIN_OPOFF", "").strip().lower() in ("1", "on", "true")
    if four:
        ctx, slots = 4096, 1                     # one writing slot: the most room to spare on the card
    elif "diet" in prof and k <= 1:
        ctx, slots = 8192, 2
    else:
        ctx, slots = 20480, 5
    if card:
        ngl = env.get("ATLAS_BRAIN_NGL") or card_layers("4b" if four else "8b", ctx, 8 if kv8 else 16)
        a = EngineArgs(["-dev", "Vulkan1", "-ngl", str(ngl)])
    else:
        a = EngineArgs(["-ngl", "0"])
    a += ["-t", threads, "-tb", threads, "-c", str(ctx), "-np", str(slots)]
    a += ["--cache-ram", str(cache_ram_mb(env))]          # always capped (the server default is 8 GB)
    if not opoff:
        a += ["--no-op-offload"]
    if kv8:
        a += ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    if env.get("ATLAS_BRAIN_EXPERTS", "").strip():     # MoE brain only: experts called per word (Qwen3-30B-A3B default 8)
        a += ["--override-kv", "qwen3moe.expert_used_count=int:%d" % int(env["ATLAS_BRAIN_EXPERTS"])]
    if env.get("ATLAS_DRAFT", "on").strip().lower() not in ("0", "off"):
        a += ["-md", str(REFLEX_MODEL), "-ngld", "0"]
        if card:
            a += ["-devd", "none"]               # the drafter never touches the card
        a += ["--spec-type", "draft-simple"]
        for var, flag in (("ATLAS_DRAFT_N_MAX", "--spec-draft-n-max"), ("ATLAS_DRAFT_N_MIN", "--spec-draft-n-min"),
                          ("ATLAS_DRAFT_P_MIN", "--spec-draft-p-min")):
            if env.get(var):
                a += [flag, env[var]]
        if env.get("ATLAS_DRAFT_POLL"):
            a += ["--poll", env["ATLAS_DRAFT_POLL"], "--spec-draft-poll", env["ATLAS_DRAFT_POLL"]]
    if "-devd" in a:                             # "-devd none" is in this build's help text but was never run here:
        i = a.index("-devd")                     # if the engine rejects it, the same options without it are tried
        a.fallbacks = [a[:i] + a[i + 2:]]
    return a


BRAIN_PORT = 8091
BRAIN_ARGS = brain_args()

# Reflex: 0.6B fully on the AMD card, so it doesn't compete with the brain for system RAM. When a profile puts
# the brain on the card (split / candidate / 4b-card), the reflex runs on the processor instead (its fallback options).
REFLEX_PORT = 8092
REFLEX_ARGS_FALLBACK = ["-dev", "none", "-ngl", "0", "-t", "2", "-c", "4096", "-np", "1", "--cache-ram", "256"]


def reflex_args(profile=None, env=None) -> list:
    return list(REFLEX_ARGS_FALLBACK) if brain_on_card(profile, env) else ["-dev", "Vulkan1", "-ngl", "99", "-c", "4096", "-np", "1", "--cache-ram", "256"]


REFLEX_ARGS = reflex_args()

# Rough power draw while each path runs (ESTIMATES until the battery-sensor receipt exists).
WATTS = {"seen-before": 8.0, "crystal": 8.0, "reflex": 20.0, "brain": 25.0}

OBSERVATION_LIMIT = 1500   # characters of tool output shown back to the model
MAX_BRAIN_STEPS = 6
TOURNAMENT_K = int(os.environ.get("ATLAS_K", "4"))         # candidates written at once for each piece of text (best-of-K)
if "4b-card" in engine_profile():
    TOURNAMENT_K = 1                                       # the card has room for one writing slot
WRITE_TOKENS = 700

# 8B backup brain for the "escalate" switch. It cannot sit in RAM next to the 4B and the reflex (1-2.5 GB free), so atlas/swap.py
# runs all escalations of a task in one SWAP: save the 4B's reading to the SSD, stop the 4B and the reflex, run the 8B split
# across the card and the processor (the measured best profile, "GPU test 2": -ngl 20 + flash attention + 8-bit memory,
# 16.5 words/s read, 5.2 written), stop it, start the 4B again and load its reading back.
#   ATLAS_BIG_MODE  swap (default) | resident (old: the 8B stays loaded next to the 4B; needs file size + ATLAS_BIG_MIN_FREE_GB free)
#   ATLAS_BIG_CTX (default 8192) · ATLAS_BIG_NGL (layers on the card; default: the most that fit; 0 = processor only) ·
#   ATLAS_BIG_MIN_FREE_GB (resident mode only, default 1.0) · ATLAS_BIG_DRAFT on (default) | off
BIG_PORT = 8093
BIG_MODE = os.environ.get("ATLAS_BIG_MODE", "swap").strip().lower()
# Time guard for the 8B (measured 2026-12-07: single 8B calls took 26 min to 1.8 h for a few hundred words when the laptop ran
# short of memory; normal is 1.5-4 min). ATLAS_BIG_MAX_S = most writing seconds per 8B call (default 300; 0 = no limit);
# ATLAS_BIG_BUDGET_S = most 8B seconds per task, all its calls together (default 600); ATLAS_BIG_MIN_TPS = slower than this
# many words-pieces per second = the laptop is grinding: the 8B answer is dropped and the rest of the task's 8B calls skipped.
BIG_MAX_S = float(os.environ.get("ATLAS_BIG_MAX_S", "300") or 0)
BIG_BUDGET_S = float(os.environ.get("ATLAS_BIG_BUDGET_S", "600") or 0)
BIG_MIN_TPS = float(os.environ.get("ATLAS_BIG_MIN_TPS", "1.0") or 0)
# Older code self-test (used when "codecheck" is off): how many blind full-code repairs to try after its tests fail.
# Run 1a: each cost 1-3 min and none was ever kept ("self_test: fail" on every coding task), so the default is 0.
SELFTEST_REPAIRS = int(os.environ.get("ATLAS_SELFTEST_REPAIRS", "0") or 0)


def big_model(env=None) -> Path:
    env = dict(os.environ if env is None else env)
    env["ATLAS_BRAIN"] = "8b"
    return brain_model(set(), env)


def big_args(env=None, on_card=None) -> list:
    """Launch options of the 8B backup. on_card: True = split across the card (the swap), False = processor only
    (resident mode, next to the 4B on the card); default: split unless ATLAS_BIG_MODE=resident or ATLAS_BIG_NGL=0."""
    env = os.environ if env is None else env
    threads = env.get("ATLAS_BRAIN_THREADS", "8")
    ctx = env.get("ATLAS_BIG_CTX", "8192")
    ngl = env.get("ATLAS_BIG_NGL", "").strip()
    if on_card is None:
        on_card = env.get("ATLAS_BIG_MODE", "swap").strip().lower() != "resident" and ngl != "0"
    if on_card:
        ngl = ngl or str(card_layers("8b", int(ctx), 8))
        a = EngineArgs(["-dev", "Vulkan1", "-ngl", ngl, "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", ctx, "-np", "1",
                        "-t", threads, "-tb", threads])
    else:
        a = EngineArgs(["-dev", "none", "-ngl", "0", "-t", threads, "-tb", threads, "-c", ctx, "-np", "1"])
    a += ["--cache-ram", str(min(512, cache_ram_mb(env))), "--no-op-offload"]
    if env.get("ATLAS_BIG_DRAFT", "on").strip().lower() not in ("0", "off") and REFLEX_MODEL.exists():
        a += ["-md", str(REFLEX_MODEL), "-ngld", "0", "-devd", "none", "--spec-type", "draft-simple"]
        i = a.index("-devd")                     # an engine that rejects "-devd none" gets the same options without it
        a.fallbacks = [a[:i] + a[i + 2:]]
    return a


# v0.7 switches (design/NIGHT-DESIGN.md): fast = planner (C1), codecheck (C2), figures (C3), limits (C4), merge (C6), ledger (fact ledger + honest certificate).
# An empty set runs the old v0.6 code unchanged.
# Off by default (step 2; add to ATLAS_FEATURES to turn on): types = typed steps (formcheck.py: form of the output),
# escalate = the 8B rewrites an output that still fails after the 4B's repair, rows = data tasks computed by code (rows.py).
# step 3 (also off): lessons = remember repaired mistakes and show the 3 most relevant before writing (lessons.py),
# agree = a cheap second read of the key figures; a disagreement is reported as "unsure: ..." (agree.py),
# select = code: 2 candidates, kept by running the task's examples + agreement between them (codet.py).
# step 4 (also off): compile = Intelligence Compiler v1 (compiler.py): text outputs by plan, CODE sections written by code, the AI fills
# only the blanks, a failing section is rewritten alone, plans of passed runs are cached in data/plans.json (needs limits).
# round 2 (also off): cache = the organised SSD cache (atlas/cache.py): reused extractions (facts), finished pieces, saved readings of
# the materials; numbers with `python -m atlas --cache-stats`.
# cases = (also off) library of good past answers shown to the writer as worked examples (atlas/cases.py; needs ledger to learn).
# All of them: ATLAS_FEATURES=fast,codecheck,figures,limits,merge,ledger,types,escalate,rows,lessons,agree,select,compile,cache,cases

FEATURES = set(filter(None, os.environ.get("ATLAS_FEATURES", "fast,codecheck,figures,limits,merge,ledger").split(",")))
