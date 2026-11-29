"""ctypes binding to libllamaclassify / llamaclassify.dll."""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Sequence


class HeadType(IntEnum):
    POINTER = 1
    LINEAR = 2


class PoolingType(IntEnum):
    NONE = 0
    LAST = 1
    MEAN = 2
    FIRST = 3


class ExecMode(IntEnum):
    BASELINE_FULL_EMBED = 0
    SPARSE_FULL_ROW = 1
    SPARSE_PREFIX_COW = 2


class _LcConfig(ctypes.Structure):
    _fields_ = [
        ("n_threads", ctypes.c_int32),
        ("n_ctx", ctypes.c_int32),
        ("n_batch", ctypes.c_int32),
        ("n_ubatch", ctypes.c_int32),
        ("n_outputs_max", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("repack", ctypes.c_int32),
        ("exec_mode", ctypes.c_int32),
    ]


class _LcQuestion(ctypes.Structure):
    _fields_ = [
        ("instr_utf8", ctypes.c_char_p),
        ("instr_len", ctypes.c_int32),
        ("options_utf8", ctypes.POINTER(ctypes.c_char_p)),
        ("option_lens", ctypes.POINTER(ctypes.c_int32)),
        ("n_options", ctypes.c_int32),
    ]


class _LcStats(ctypes.Structure):
    _fields_ = [
        ("load_ms", ctypes.c_double),
        ("last_state_prefill_ms", ctypes.c_double),
        ("last_branch_decode_ms", ctypes.c_double),
        ("last_head_ms", ctypes.c_double),
        ("last_state_tokens", ctypes.c_int32),
        ("last_branch_tokens", ctypes.c_int32),
        ("prefix_cache_hits", ctypes.c_uint64),
        ("prefix_cache_misses", ctypes.c_uint64),
        ("output_buffer_bytes", ctypes.c_uint64),
        ("compute_buffer_bytes", ctypes.c_uint64),
        ("kv_recurrent_bytes", ctypes.c_uint64),
        ("model_buffer_bytes", ctypes.c_uint64),
        ("used_nextn_fastpath", ctypes.c_int32),
    ]


@dataclass
class EngineStats:
    load_ms: float
    last_state_prefill_ms: float
    last_branch_decode_ms: float
    last_head_ms: float
    last_state_tokens: int
    last_branch_tokens: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    output_buffer_bytes: int
    compute_buffer_bytes: int
    kv_recurrent_bytes: int
    model_buffer_bytes: int
    used_nextn_fastpath: bool


def find_native_library(explicit_path: str | Path | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Native library not found: {p}")
        return p

    env_lib = os.environ.get("LLAMACLASSIFY_LIB")
    if env_lib and Path(env_lib).exists():
        return Path(env_lib)

    system = platform.system()
    if system == "Windows":
        names = ["llamaclassify.dll"]
        dist_sub = "windows-x64"
    elif system == "Darwin":
        names = ["libllamaclassify.dylib"]
        dist_sub = "macos"
    else:
        names = ["libllamaclassify.so"]
        dist_sub = "linux-x64"

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    candidates = [
        *(repo_root / "dist" / dist_sub / n for n in names),
        *(here.parent / n for n in names),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not locate {names[0]}. Build native library or set LLAMACLASSIFY_LIB."
    )


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.lc_default_config.argtypes = []
    lib.lc_default_config.restype = _LcConfig

    lib.lc_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_LcConfig)]
    lib.lc_open.restype = ctypes.c_void_p

    lib.lc_close.argtypes = [ctypes.c_void_p]
    lib.lc_close.restype = None

    lib.lc_last_error.argtypes = [ctypes.c_void_p]
    lib.lc_last_error.restype = ctypes.c_char_p

    lib.lc_embd_dim.argtypes = [ctypes.c_void_p]
    lib.lc_embd_dim.restype = ctypes.c_int32

    lib.lc_head_type.argtypes = [ctypes.c_void_p]
    lib.lc_head_type.restype = ctypes.c_int32

    lib.lc_out_dim.argtypes = [ctypes.c_void_p]
    lib.lc_out_dim.restype = ctypes.c_int32

    lib.lc_pooling_type.argtypes = [ctypes.c_void_p]
    lib.lc_pooling_type.restype = ctypes.c_int32

    lib.lc_tokenize.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
    ]
    lib.lc_tokenize.restype = ctypes.c_int32

    lib.lc_sanitize_and_tokenize.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
    ]
    lib.lc_sanitize_and_tokenize.restype = ctypes.c_int32

    lib.lc_score_pointer_ids.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.lc_score_pointer_ids.restype = ctypes.c_int32

    lib.lc_classify_pointer.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.POINTER(_LcQuestion), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.lc_classify_pointer.restype = ctypes.c_int32

    lib.lc_classify_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.lc_classify_linear.restype = ctypes.c_int32

    lib.lc_clear_prefix_cache.argtypes = [ctypes.c_void_p]
    lib.lc_clear_prefix_cache.restype = None

    lib.lc_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LcStats)]
    lib.lc_get_stats.restype = ctypes.c_int32
    return lib


class LlamaClassifier:
    """High-level Python interface to libllamaclassify."""

    def __init__(
        self,
        gguf_path: str | Path,
        head_path: str | Path,
        *,
        n_threads: int = 4,
        n_ctx: int = 1024,
        n_batch: int = 512,
        n_ubatch: int = 512,
        n_outputs_max: int = 16,
        load_mode: int = 0,
        repack: bool = True,
        exec_mode: ExecMode = ExecMode.SPARSE_PREFIX_COW,
        lib_path: str | Path | None = None,
    ) -> None:
        resolved_lib = find_native_library(lib_path)
        self._lib = _bind(ctypes.CDLL(str(resolved_lib)))
        cfg = self._lib.lc_default_config()
        cfg.n_threads = n_threads
        cfg.n_ctx = n_ctx
        cfg.n_batch = n_batch
        cfg.n_ubatch = n_ubatch
        cfg.n_outputs_max = n_outputs_max
        cfg.load_mode = load_mode
        cfg.repack = 1 if repack else 0
        cfg.exec_mode = int(exec_mode)

        self._handle = self._lib.lc_open(
            str(gguf_path).encode("utf-8"),
            str(head_path).encode("utf-8"),
            ctypes.byref(cfg),
        )
        if not self._handle:
            msg = self._lib.lc_last_error(None).decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to open llama-classify engine: {msg}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.lc_close(self._handle)
            self._handle = None

    def __enter__(self) -> LlamaClassifier:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def embd_dim(self) -> int:
        return int(self._lib.lc_embd_dim(self._handle))

    @property
    def head_type(self) -> HeadType:
        return HeadType(int(self._lib.lc_head_type(self._handle)))

    @property
    def out_dim(self) -> int:
        return int(self._lib.lc_out_dim(self._handle))

    @property
    def pooling_type(self) -> PoolingType:
        return PoolingType(int(self._lib.lc_pooling_type(self._handle)))

    def tokenize(self, text: str, *, add_special: bool = False, parse_special: bool = False, sanitize: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        if sanitize:
            n = self._lib.lc_sanitize_and_tokenize(self._handle, raw, len(raw), None, 0)
        else:
            n = self._lib.lc_tokenize(self._handle, raw, len(raw), None, 0, int(add_special), int(parse_special))
        if n < 0:
            raise RuntimeError(self._lib.lc_last_error(self._handle).decode("utf-8", errors="replace"))
        if n == 0:
            return []
        buf = (ctypes.c_int32 * n)()
        if sanitize:
            got = self._lib.lc_sanitize_and_tokenize(self._handle, raw, len(raw), buf, n)
        else:
            got = self._lib.lc_tokenize(self._handle, raw, len(raw), buf, n, int(add_special), int(parse_special))
        if got < 0:
            raise RuntimeError(self._lib.lc_last_error(self._handle).decode("utf-8", errors="replace"))
        return [int(buf[i]) for i in range(got)]

    def score_pointer_ids(
        self,
        ids: Sequence[int],
        decide_idx: int,
        opt_idxs: Sequence[int],
    ) -> tuple[list[float], list[float]]:
        n_ids = len(ids)
        n_opts = len(opt_idxs)
        ids_arr = (ctypes.c_int32 * n_ids)(*ids)
        opts_arr = (ctypes.c_int32 * n_opts)(*opt_idxs)
        probs_arr = (ctypes.c_float * n_opts)()
        logits_arr = (ctypes.c_float * n_opts)()
        rc = self._lib.lc_score_pointer_ids(
            self._handle, ids_arr, n_ids, decide_idx, opts_arr, n_opts, probs_arr, logits_arr
        )
        if rc != 0:
            raise RuntimeError(self._lib.lc_last_error(self._handle).decode("utf-8", errors="replace"))
        return [float(probs_arr[i]) for i in range(n_opts)], [float(logits_arr[i]) for i in range(n_opts)]

    def classify_pointer(
        self,
        state: str,
        questions: Sequence[tuple[str, Sequence[str]]],
        *,
        max_state_tokens: int = 384,
    ) -> list[list[float]]:
        if not questions:
            return []
        state_bytes = state.encode("utf-8")
        n_q = len(questions)
        q_arr = (_LcQuestion * n_q)()
        keepalive: list[object] = [state_bytes]
        total_opts = 0

        for idx, (instr, opts) in enumerate(questions):
            instr_b = instr.encode("utf-8")
            opts_b = [o.encode("utf-8") for o in opts]
            opt_ptrs = (ctypes.c_char_p * len(opts_b))(*opts_b)
            opt_lens = (ctypes.c_int32 * len(opts_b))(*(len(b) for b in opts_b))
            keepalive.extend([instr_b, opts_b, opt_ptrs, opt_lens])
            q_arr[idx].instr_utf8 = instr_b
            q_arr[idx].instr_len = len(instr_b)
            q_arr[idx].options_utf8 = opt_ptrs
            q_arr[idx].option_lens = opt_lens
            q_arr[idx].n_options = len(opts_b)
            total_opts += len(opts_b)

        probs_flat = (ctypes.c_float * total_opts)()
        rc = self._lib.lc_classify_pointer(
            self._handle, state_bytes, len(state_bytes), max_state_tokens,
            None, q_arr, n_q, probs_flat, None,
        )
        if rc != 0:
            raise RuntimeError(self._lib.lc_last_error(self._handle).decode("utf-8", errors="replace"))

        out: list[list[float]] = []
        off = 0
        for _, opts in questions:
            k = len(opts)
            out.append([float(probs_flat[off + j]) for j in range(k)])
            off += k
        return out

    def classify_linear(
        self,
        text: str,
        *,
        max_tokens: int = 512,
        add_special: bool = True,
        multi_label_sigmoid: bool = False,
    ) -> list[float]:
        raw = text.encode("utf-8")
        nc = self.out_dim
        scores = (ctypes.c_float * nc)()
        rc = self._lib.lc_classify_linear(
            self._handle, raw, len(raw), max_tokens, int(add_special), int(multi_label_sigmoid), scores, None
        )
        if rc != 0:
            raise RuntimeError(self._lib.lc_last_error(self._handle).decode("utf-8", errors="replace"))
        return [float(scores[i]) for i in range(nc)]

    def clear_prefix_cache(self) -> None:
        self._lib.lc_clear_prefix_cache(self._handle)

    def stats(self) -> EngineStats:
        s = _LcStats()
        if self._lib.lc_get_stats(self._handle, ctypes.byref(s)) != 0:
            raise RuntimeError("lc_get_stats failed")
        return EngineStats(
            load_ms=s.load_ms,
            last_state_prefill_ms=s.last_state_prefill_ms,
            last_branch_decode_ms=s.last_branch_decode_ms,
            last_head_ms=s.last_head_ms,
            last_state_tokens=s.last_state_tokens,
            last_branch_tokens=s.last_branch_tokens,
            prefix_cache_hits=s.prefix_cache_hits,
            prefix_cache_misses=s.prefix_cache_misses,
            output_buffer_bytes=s.output_buffer_bytes,
            compute_buffer_bytes=s.compute_buffer_bytes,
            kv_recurrent_bytes=s.kv_recurrent_bytes,
            model_buffer_bytes=s.model_buffer_bytes,
            used_nextn_fastpath=bool(s.used_nextn_fastpath),
        )
