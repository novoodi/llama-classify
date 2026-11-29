"""LCHD v1 binary format, legacy head.bin reader, manifest schema, and NumPy head evaluators."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LCHD_MAGIC = b"LCHD"
LCHD_VERSION = 1

HEAD_TYPE_POINTER = 1
HEAD_TYPE_LINEAR = 2

POOL_NONE = 0
POOL_LAST = 1
POOL_MEAN = 2
POOL_FIRST = 3

_LCHD_HEADER = struct.Struct("<4sIIIIiff")
_LEGACY_HEADER = struct.Struct("<iiff")
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")

DEFAULT_SPECIAL_TOKENS: dict[str, str] = {
    "state_prefix": "<|fim_prefix|>",
    "question_prefix": "<|fim_middle|>",
    "opt_start": "<|box_start|>",
    "opt_end": "<|box_end|>",
    "decide": "<|fim_suffix|>",
}


def sanitize_user_text(text: str) -> str:
    """Rewrites control-like <|name|> sequences to <¦name¦> so user text cannot forge delimiter tokens."""
    return _SPECIAL_RE.sub(r"<¦\1¦>", text)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).astype(np.float32)


@dataclass
class HeadSpec:
    head_type: int
    pooling: int
    d_model: int
    d_out: int
    scale: float
    temperature: float
    # POINTER weights
    q_w: np.ndarray | None = None
    q_b: np.ndarray | None = None
    k_w: np.ndarray | None = None
    k_b: np.ndarray | None = None
    # LINEAR weights
    w: np.ndarray | None = None
    b: np.ndarray | None = None
    is_legacy: bool = False

    def validate(self) -> None:
        if self.d_model <= 0 or self.d_out <= 0:
            raise ValueError(f"Invalid dimensions: d_model={self.d_model}, d_out={self.d_out}")
        if not math.isfinite(self.scale) or not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"Invalid scale/temperature: scale={self.scale}, temperature={self.temperature}")
        if self.head_type == HEAD_TYPE_POINTER:
            expected_w = (self.d_out, self.d_model)
            expected_b = (self.d_out,)
            for name, arr, shape in (
                ("q_w", self.q_w, expected_w),
                ("q_b", self.q_b, expected_b),
                ("k_w", self.k_w, expected_w),
                ("k_b", self.k_b, expected_b),
            ):
                if arr is None or arr.shape != shape:
                    raise ValueError(f"POINTER weight {name} must have shape {shape}, got {None if arr is None else arr.shape}")
        elif self.head_type == HEAD_TYPE_LINEAR:
            if self.w is None or self.w.shape != (self.d_out, self.d_model):
                raise ValueError(f"LINEAR weight w must have shape {(self.d_out, self.d_model)}")
            if self.b is None or self.b.shape != (self.d_out,):
                raise ValueError(f"LINEAR weight b must have shape {(self.d_out,)}")
        else:
            raise ValueError(f"Unsupported head_type: {self.head_type}")


def read_head_bytes(raw: bytes) -> HeadSpec:
    if len(raw) < 16:
        raise ValueError(f"Head buffer too short: {len(raw)} bytes")

    if raw[:4] == LCHD_MAGIC:
        if len(raw) < _LCHD_HEADER.size:
            raise ValueError("Truncated LCHD header")
        magic, version, htype, pooling, d_model, d_out, scale, temp = _LCHD_HEADER.unpack_from(raw, 0)
        if magic != LCHD_MAGIC or version != LCHD_VERSION:
            raise ValueError(f"Unsupported LCHD version: {version}")
        if pooling not in (POOL_NONE, POOL_LAST, POOL_MEAN, POOL_FIRST):
            raise ValueError(f"Invalid pooling id: {pooling}")

        payload = raw[_LCHD_HEADER.size :]
        n_mat = d_out * d_model
        n_vec = d_out
        if htype == HEAD_TYPE_POINTER:
            expected = (2 * n_mat + 2 * n_vec) * 4
            if len(payload) != expected:
                raise ValueError(f"LCHD POINTER payload size mismatch: {len(payload)} != {expected}")
            arr = np.frombuffer(payload, dtype="<f4")
            off = 0
            q_w = arr[off : off + n_mat].reshape(d_out, d_model).astype(np.float32, copy=True); off += n_mat
            q_b = arr[off : off + n_vec].astype(np.float32, copy=True); off += n_vec
            k_w = arr[off : off + n_mat].reshape(d_out, d_model).astype(np.float32, copy=True); off += n_mat
            k_b = arr[off : off + n_vec].astype(np.float32, copy=True)
            spec = HeadSpec(htype, pooling, d_model, d_out, float(scale), float(temp), q_w=q_w, q_b=q_b, k_w=k_w, k_b=k_b)
        elif htype == HEAD_TYPE_LINEAR:
            expected = (n_mat + n_vec) * 4
            if len(payload) != expected:
                raise ValueError(f"LCHD LINEAR payload size mismatch: {len(payload)} != {expected}")
            arr = np.frombuffer(payload, dtype="<f4")
            w = arr[:n_mat].reshape(d_out, d_model).astype(np.float32, copy=True)
            b = arr[n_mat : n_mat + n_vec].astype(np.float32, copy=True)
            spec = HeadSpec(htype, pooling, d_model, d_out, float(scale), float(temp), w=w, b=b)
        else:
            raise ValueError(f"Unknown LCHD head_type: {htype}")
        spec.validate()
        return spec

    # Legacy head.bin (<iiff)
    d_model, d_proj, scale, temp = _LEGACY_HEADER.unpack_from(raw, 0)
    if d_model <= 0 or d_proj <= 0:
        raise ValueError(f"Invalid legacy head dims: d_model={d_model}, d_proj={d_proj}")
    n_mat = d_proj * d_model
    n_vec = d_proj
    expected = _LEGACY_HEADER.size + (2 * n_mat + 2 * n_vec) * 4
    if len(raw) != expected:
        raise ValueError(f"Legacy head.bin size mismatch: {len(raw)} != {expected}")
    arr = np.frombuffer(raw[_LEGACY_HEADER.size :], dtype="<f4")
    off = 0
    q_w = arr[off : off + n_mat].reshape(d_proj, d_model).astype(np.float32, copy=True); off += n_mat
    q_b = arr[off : off + n_vec].astype(np.float32, copy=True); off += n_vec
    k_w = arr[off : off + n_mat].reshape(d_proj, d_model).astype(np.float32, copy=True); off += n_mat
    k_b = arr[off : off + n_vec].astype(np.float32, copy=True)
    spec = HeadSpec(
        HEAD_TYPE_POINTER, POOL_NONE, d_model, d_proj, float(scale), float(temp),
        q_w=q_w, q_b=q_b, k_w=k_w, k_b=k_b, is_legacy=True,
    )
    spec.validate()
    return spec


def read_head_file(path: str | Path) -> HeadSpec:
    return read_head_bytes(Path(path).read_bytes())


def write_lchd_bytes(spec: HeadSpec) -> bytes:
    spec.validate()
    header = _LCHD_HEADER.pack(
        LCHD_MAGIC,
        LCHD_VERSION,
        spec.head_type,
        spec.pooling,
        spec.d_model,
        spec.d_out,
        float(spec.scale),
        float(spec.temperature),
    )
    if spec.head_type == HEAD_TYPE_POINTER:
        parts = [
            np.asarray(spec.q_w, dtype="<f4").tobytes(),
            np.asarray(spec.q_b, dtype="<f4").tobytes(),
            np.asarray(spec.k_w, dtype="<f4").tobytes(),
            np.asarray(spec.k_b, dtype="<f4").tobytes(),
        ]
    else:
        parts = [
            np.asarray(spec.w, dtype="<f4").tobytes(),
            np.asarray(spec.b, dtype="<f4").tobytes(),
        ]
    return header + b"".join(parts)


def write_lchd_file(spec: HeadSpec, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(write_lchd_bytes(spec))
    return out


def convert_legacy_head_file(legacy_path: str | Path, out_lchd_path: str | Path) -> HeadSpec:
    spec = read_head_file(legacy_path)
    spec.is_legacy = False
    write_lchd_file(spec, out_lchd_path)
    return spec


def convert_npz_head_file(npz_path: str | Path, out_lchd_path: str | Path) -> HeadSpec:
    """Converts a legacy head.npz (q_weight, q_bias, k_weight, k_bias, scale, temperature) into LCHD v1."""
    data = np.load(npz_path)
    q_w = np.asarray(data["q_weight"], dtype=np.float32)
    q_b = np.asarray(data["q_bias"], dtype=np.float32)
    k_w = np.asarray(data["k_weight"], dtype=np.float32)
    k_b = np.asarray(data["k_bias"], dtype=np.float32)
    d_proj, d_model = q_w.shape
    scale = float(data["scale"]) if "scale" in data else (1.0 / math.sqrt(d_proj))
    temp = float(data["temperature"]) if "temperature" in data else 1.0
    spec = HeadSpec(
        HEAD_TYPE_POINTER, POOL_NONE, d_model, d_proj, scale, temp,
        q_w=q_w, q_b=q_b, k_w=k_w, k_b=k_b,
    )
    write_lchd_file(spec, out_lchd_path)
    return spec


class PointerHeadNumpy:
    """Pure NumPy reference evaluator for PointerHead."""

    def __init__(self, spec: HeadSpec) -> None:
        if spec.head_type != HEAD_TYPE_POINTER:
            raise ValueError("Expected POINTER HeadSpec")
        self.spec = spec

    def logits(self, h_decide: np.ndarray, h_opts: np.ndarray) -> np.ndarray:
        q = self.spec.q_w @ h_decide.astype(np.float32) + self.spec.q_b
        k = h_opts.astype(np.float32) @ self.spec.k_w.T + self.spec.k_b
        return ((k @ q) * (self.spec.scale / self.spec.temperature)).astype(np.float32)

    def probs(self, h_decide: np.ndarray, h_opts: np.ndarray) -> np.ndarray:
        return _softmax(self.logits(h_decide, h_opts))


class LinearHeadNumpy:
    """Pure NumPy reference evaluator for LinearHead."""

    def __init__(self, spec: HeadSpec) -> None:
        if spec.head_type != HEAD_TYPE_LINEAR:
            raise ValueError("Expected LINEAR HeadSpec")
        self.spec = spec

    def logits(self, h_pooled: np.ndarray) -> np.ndarray:
        z = self.spec.w @ h_pooled.astype(np.float32) + self.spec.b
        return (z / self.spec.temperature).astype(np.float32)

    def scores(self, h_pooled: np.ndarray, multi_label: bool = False) -> np.ndarray:
        z = self.logits(h_pooled)
        if multi_label:
            return (1.0 / (1.0 + np.exp(-z.astype(np.float64)))).astype(np.float32)
        return _softmax(z)


@dataclass
class ClassifierManifest:
    head_file: str
    head_type: str
    pooling: str = "none"
    activation: str = "softmax"
    max_state_tokens: int = 384
    special_tokens: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SPECIAL_TOKENS))
    labels: list[str] = field(default_factory=lambda: ["Yes", "No"])
    tasks: dict[str, str] = field(default_factory=dict)
    format_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "head_file": self.head_file,
            "head_type": self.head_type,
            "pooling": self.pooling,
            "activation": self.activation,
            "max_state_tokens": self.max_state_tokens,
            "special_tokens": self.special_tokens,
            "labels": self.labels,
            "tasks": self.tasks,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> ClassifierManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            format_version=int(raw.get("format_version", 1)),
            head_file=str(raw["head_file"]),
            head_type=str(raw["head_type"]),
            pooling=str(raw.get("pooling", "none")),
            activation=str(raw.get("activation", "softmax")),
            max_state_tokens=int(raw.get("max_state_tokens", 384)),
            special_tokens=dict(raw.get("special_tokens", DEFAULT_SPECIAL_TOKENS)),
            labels=list(raw.get("labels", ["Yes", "No"])),
            tasks=dict(raw.get("tasks", {})),
        )
