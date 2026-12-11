"""Direct use of llama.cpp's own library (llama.dll from the official b13098 Windows release) from Python, no server.

Why (2026-12-11): writing word by word through llama-server costs ~150-170 ms per word on the AMD card, because each
request goes through the server's prompt path; the engine's own writing path takes ~119 ms. Calling the library directly
keeps every word on the fast path and gives the full word scores (all 248k), which contrastive writing needs.

Only the handful of functions we need are bound, with the struct layouts of llama.h at tag b13098. Windows x64.
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TUNED = ROOT / "engine" / "b13098-atlas"   # llama.cpp b13098 built here with tuning switches (engine/src/build_atlas.bat)
ENGINE = Path(os.environ.get("ATLAS_ENGINE_DIR") or (TUNED if (TUNED / "llama.dll").is_file() else ROOT / "engine" / "b13098" / "vulkan"))
# Measured on the AMD WX3200 (2026-12-11): 8 rows per mul_mat_vec job for every quant type and one L2_NORM op instead
# of RMS_NORM + SCALE: 119.5 -> 112.5 ms per word, same words. Only the tuned build reads these switches.
TUNING = {"GGML_VK_RM_KQ": "8", "GGML_VK_RM_STDQ": "8", "ATLAS_GDN_L2_NORM": "1"}

llama_token = C.c_int32


class ModelParams(C.Structure):
    _fields_ = [("devices", C.c_void_p), ("tensor_buft_overrides", C.c_void_p), ("n_gpu_layers", C.c_int32),
                ("split_mode", C.c_int), ("load_mode", C.c_int), ("lazy_mode", C.c_int), ("main_gpu", C.c_int32),
                ("tensor_split", C.c_void_p), ("progress_callback", C.c_void_p), ("progress_callback_user_data", C.c_void_p),
                ("kv_overrides", C.c_void_p), ("vocab_only", C.c_bool), ("check_tensors", C.c_bool),
                ("use_extra_bufts", C.c_bool), ("no_host", C.c_bool), ("no_alloc", C.c_bool), ("load_mtp", C.c_bool)]


class ContextParams(C.Structure):
    _fields_ = [("n_ctx", C.c_uint32), ("n_batch", C.c_uint32), ("n_ubatch", C.c_uint32), ("n_seq_max", C.c_uint32),
                ("n_rs_seq", C.c_uint32), ("n_outputs_max", C.c_uint32), ("n_outputs_max_per_seq", C.c_uint32),
                ("n_threads", C.c_int32), ("n_threads_batch", C.c_int32),
                ("ctx_type", C.c_int), ("rope_scaling_type", C.c_int), ("pooling_type", C.c_int),
                ("attention_type", C.c_int), ("flash_attn_type", C.c_int),
                ("rope_freq_base", C.c_float), ("rope_freq_scale", C.c_float), ("yarn_ext_factor", C.c_float),
                ("yarn_attn_factor", C.c_float), ("yarn_beta_fast", C.c_float), ("yarn_beta_slow", C.c_float),
                ("yarn_orig_ctx", C.c_uint32), ("cb_eval", C.c_void_p), ("cb_eval_user_data", C.c_void_p),
                ("type_k", C.c_int), ("type_v", C.c_int), ("moe_cache_size", C.c_size_t), ("moe_cache_cpu_share", C.c_float),
                ("abort_callback", C.c_void_p), ("abort_callback_data", C.c_void_p),
                ("embeddings", C.c_bool), ("offload_kqv", C.c_bool), ("no_perf", C.c_bool), ("op_offload", C.c_bool),
                ("swa_full", C.c_bool), ("kv_unified", C.c_bool),
                ("samplers", C.c_void_p), ("n_samplers", C.c_size_t), ("ctx_other", C.c_void_p)]


class Batch(C.Structure):
    _fields_ = [("n_tokens", C.c_int32), ("token", C.POINTER(llama_token)), ("embd", C.c_void_p),
                ("pos", C.POINTER(C.c_int32)), ("n_seq_id", C.POINTER(C.c_int32)),
                ("seq_id", C.POINTER(C.POINTER(C.c_int32))), ("logits", C.POINTER(C.c_int8))]


_lib = None



def lib(vulkan_devices: str | None = "1"):
    """Load llama.dll once. vulkan_devices: which Vulkan cards ggml may use ("1" = the AMD WX3200, not the Intel iGPU)."""
    global _lib
    if _lib is not None:
        return _lib
    if vulkan_devices is not None:
        os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", vulkan_devices)
    if ENGINE == TUNED:
        for k, v in TUNING.items():
            os.environ.setdefault(k, v)
    os.add_dll_directory(str(ENGINE))
    ggml = C.CDLL(str(ENGINE / "ggml.dll"))
    L = C.CDLL(str(ENGINE / "llama.dll"))
    ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
    ggml.ggml_backend_load_all_from_path.restype = None
    ggml.ggml_backend_load_all_from_path(str(ENGINE).encode())  # the release keeps CPU/Vulkan backends in separate DLLs
    L.llama_backend_init.restype = None
    L.llama_backend_init()
    L.llama_model_default_params.restype = ModelParams
    L.llama_context_default_params.restype = ContextParams
    L.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]
    L.llama_model_load_from_file.restype = C.c_void_p
    L.llama_init_from_model.argtypes = [C.c_void_p, ContextParams]
    L.llama_init_from_model.restype = C.c_void_p
    L.llama_model_get_vocab.argtypes = [C.c_void_p]
    L.llama_model_get_vocab.restype = C.c_void_p
    L.llama_vocab_n_tokens.argtypes = [C.c_void_p]
    L.llama_vocab_n_tokens.restype = C.c_int32
    L.llama_vocab_is_eog.argtypes = [C.c_void_p, llama_token]
    L.llama_vocab_is_eog.restype = C.c_bool
    L.llama_batch_get_one.argtypes = [C.POINTER(llama_token), C.c_int32]
    L.llama_batch_get_one.restype = Batch
    L.llama_decode.argtypes = [C.c_void_p, Batch]
    L.llama_decode.restype = C.c_int32
    L.llama_get_logits_ith.argtypes = [C.c_void_p, C.c_int32]
    L.llama_get_logits_ith.restype = C.POINTER(C.c_float)
    L.llama_get_memory.argtypes = [C.c_void_p]
    L.llama_get_memory.restype = C.c_void_p
    L.llama_memory_clear.argtypes = [C.c_void_p, C.c_bool]
    L.llama_memory_clear.restype = None
    L.llama_tokenize.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(llama_token), C.c_int32, C.c_bool, C.c_bool]
    L.llama_tokenize.restype = C.c_int32
    L.llama_detokenize.argtypes = [C.c_void_p, C.POINTER(llama_token), C.c_int32, C.c_char_p, C.c_int32, C.c_bool, C.c_bool]
    L.llama_detokenize.restype = C.c_int32
    L.llama_state_seq_get_size.argtypes = [C.c_void_p, C.c_int32]
    L.llama_state_seq_get_size.restype = C.c_size_t
    L.llama_state_seq_get_data.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int32]
    L.llama_state_seq_get_data.restype = C.c_size_t
    L.llama_state_seq_set_data.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int32]
    L.llama_state_seq_set_data.restype = C.c_size_t
    L.llama_batch_init.argtypes = [C.c_int32, C.c_int32, C.c_int32]
    L.llama_batch_init.restype = Batch
    L.llama_batch_free.argtypes = [Batch]
    L.llama_batch_free.restype = None
    L.llama_memory_seq_rm.argtypes = [C.c_void_p, C.c_int32, C.c_int32, C.c_int32]
    L.llama_memory_seq_rm.restype = C.c_bool
    L.llama_free.argtypes = [C.c_void_p]
    L.llama_free.restype = None
    L.llama_model_free.argtypes = [C.c_void_p]
    L.llama_model_free.restype = None
    _lib = L
    return L


class Model:
    """One model + one context. gpu_layers=99: all on the graphics card; 0: all on the processor."""

    def __init__(self, path: str | Path, gpu_layers: int = 99, n_ctx: int = 8192, threads: int = 2,
                 op_offload: bool = False, flash_attn: bool = True, batch: int = 512, n_seq: int = 1):
        L = self.L = lib()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = gpu_layers
        self.model = L.llama_model_load_from_file(str(path).encode(), mp)
        if not self.model:
            raise RuntimeError("could not load " + str(path))
        cp = L.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch = n_ctx, batch, batch
        cp.n_threads = cp.n_threads_batch = threads
        cp.n_outputs_max = n_seq        # only the last word's scores per answer (248k floats each), not one row per batch token
        cp.n_outputs_max_per_seq = 1
        cp.n_seq_max = n_seq            # several answers written side by side, sharing one memory pool (kv_unified)
        cp.kv_unified = True
        cp.flash_attn_type = 1 if flash_attn else 0
        cp.op_offload = op_offload          # --no-op-offload: keeps CPU writing fast with the Vulkan build
        cp.offload_kqv = gpu_layers > 0
        cp.no_perf = True
        self.ctx = L.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("could not create a context for " + str(path))
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        self.batch = batch
        self.n_past = 0
        self.n_seq = n_seq

    def tokenize(self, text: str, special: bool = True) -> list[int]:
        b = text.encode("utf-8")
        n = len(b) + 16
        buf = (llama_token * n)()
        k = self.L.llama_tokenize(self.vocab, b, len(b), buf, n, False, special)
        if k < 0:
            buf = (llama_token * -k)()
            k = self.L.llama_tokenize(self.vocab, b, len(b), buf, -k, False, special)
        return list(buf[:k])

    def detokenize(self, tokens: list[int]) -> str:
        arr = (llama_token * len(tokens))(*tokens)
        n = max(64, len(tokens) * 16)
        buf = C.create_string_buffer(n)
        k = self.L.llama_detokenize(self.vocab, arr, len(tokens), buf, n, False, False)
        if k < 0:
            buf = C.create_string_buffer(-k)
            k = self.L.llama_detokenize(self.vocab, arr, len(tokens), buf, -k, False, False)
        return buf.raw[:k].decode("utf-8", "replace")

    def is_end(self, token: int) -> bool:
        return bool(self.L.llama_vocab_is_eog(self.vocab, token))

    def reset(self) -> None:
        self.L.llama_memory_clear(self.L.llama_get_memory(self.ctx), True)
        self.n_past = 0

    def eval(self, tokens: list[int]):
        """Feed tokens (continuing what is in memory); return the next-word scores as a numpy array (all words)."""
        import numpy as np
        for i in range(0, len(tokens), self.batch):
            part = tokens[i:i + self.batch]
            arr = (llama_token * len(part))(*part)
            rc = self.L.llama_decode(self.ctx, self.L.llama_batch_get_one(arr, len(part)))
            if rc != 0:
                raise RuntimeError("llama_decode failed (%d)" % rc)
            self.n_past += len(part)
        ptr = self.L.llama_get_logits_ith(self.ctx, -1)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def write_many(self, prompts: list[list[int]], max_tokens: int = 200, choose=None) -> list[list[int]]:
        """Write up to n_seq answers at the same time: one engine pass per word for ALL answers (the card reads the
        model's weights once per pass, so 4 answers cost far less than 4x one answer). choose(i, logits) -> token
        (default: top word). Returns the written tokens of each answer (end-of-text not included)."""
        import numpy as np
        if not 0 < len(prompts) <= self.n_seq:
            raise ValueError("between 1 and %d prompts" % self.n_seq)
        L, n = self.L, len(prompts)
        choose = choose or (lambda i, lg: int(np.argmax(lg)))
        self.reset()
        mem = L.llama_get_memory(self.ctx)
        b = L.llama_batch_init(max(self.batch, n), 0, 1)
        try:
            nxt, pos = [], []
            for s, toks in enumerate(prompts):            # read each prompt into its own sequence
                for i in range(0, len(toks), self.batch):
                    part = toks[i:i + self.batch]
                    for j, t in enumerate(part):
                        b.token[j], b.pos[j], b.n_seq_id[j], b.logits[j] = t, i + j, 1, 0
                        b.seq_id[j][0] = s
                    b.logits[len(part) - 1] = 1 if i + len(part) == len(toks) else 0
                    b.n_tokens = len(part)
                    if L.llama_decode(self.ctx, b) != 0:
                        raise RuntimeError("llama_decode failed while reading prompt %d" % s)
                lg = np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, len(part) - 1), shape=(self.n_vocab,))
                nxt.append(choose(s, lg))
                pos.append(len(toks))
            out = [[] for _ in prompts]
            live = list(range(n))
            import time
            t_write, steps = time.time(), 0
            for _ in range(max_tokens):
                live = [s for s in live if not self.is_end(nxt[s])]
                if not live:
                    break
                for j, s in enumerate(live):               # one word for every unfinished answer, one pass
                    out[s].append(nxt[s])
                    b.token[j], b.pos[j], b.n_seq_id[j], b.logits[j] = nxt[s], pos[s], 1, 1
                    b.seq_id[j][0] = s
                    pos[s] += 1
                b.n_tokens = len(live)
                steps += 1
                if L.llama_decode(self.ctx, b) != 0:
                    raise RuntimeError("llama_decode failed")
                for j, s in enumerate(live):
                    lg = np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, j), shape=(self.n_vocab,))
                    nxt[s] = choose(s, lg)
            self.last_stats = {"write_s": time.time() - t_write, "passes": steps, "words": sum(map(len, out))}
            return out
        finally:
            L.llama_batch_free(b)
            self.reset()

    def get_state(self) -> bytes:
        """The model's memory of everything read so far (for saved reading)."""
        n = self.L.llama_state_seq_get_size(self.ctx, 0)
        buf = (C.c_uint8 * n)()
        k = self.L.llama_state_seq_get_data(self.ctx, buf, n, 0)
        return bytes(buf[:k])

    def set_state(self, data: bytes) -> None:
        self.reset()
        buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        if self.L.llama_state_seq_set_data(self.ctx, buf, len(data), 0) == 0:
            raise RuntimeError("could not restore the saved reading")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.L.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.L.llama_model_free(self.model)
            self.model = None
