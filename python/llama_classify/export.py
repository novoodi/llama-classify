"""Export HuggingFace sequence classifiers and PointerHead checkpoints to LCHD v1 + GGUF-ready backbones."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np

from .format import (
    HEAD_TYPE_LINEAR,
    HEAD_TYPE_POINTER,
    POOL_FIRST,
    POOL_LAST,
    POOL_MEAN,
    POOL_NONE,
    ClassifierManifest,
    HeadSpec,
    convert_legacy_head_file,
    convert_npz_head_file,
    write_lchd_file,
)

POOLING_MAP = {
    "none": POOL_NONE,
    "last": POOL_LAST,
    "mean": POOL_MEAN,
    "first": POOL_FIRST,
    "cls": POOL_FIRST,
}

_CANDIDATE_HEAD_KEYS: tuple[tuple[str, str | None], ...] = (
    ("score.weight", "score.bias"),
    ("classifier.weight", "classifier.bias"),
    ("classifier.out_proj.weight", "classifier.out_proj.bias"),
    ("head.weight", "head.bias"),
)


def _iter_safetensor_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        files = sorted({model_dir / fname for fname in idx["weight_map"].values()})
        return files
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    found = sorted(model_dir.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return found


def _to_float32_numpy(tensor) -> np.ndarray:
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            return tensor.detach().to(torch.float32).cpu().numpy()
    except ImportError:
        pass
    return np.asarray(tensor, dtype=np.float32)


def export_hf_sequence_classifier(
    model_dir: str | Path,
    out_dir: str | Path,
    pooling: str = "last",
    activation: str = "softmax",
    temperature: float = 1.0,
    copy_backbone: bool = True,
) -> tuple[Path, Path]:
    """
    Splits a HuggingFace ForSequenceClassification checkpoint directory into:
      - `<out_dir>/head.lchd`: LCHD v1 LINEAR head (`score.*` / `classifier.*` / `head.*`)
      - `<out_dir>/manifest.json`: labels & pooling metadata
      - `<out_dir>/backbone/` (if copy_backbone=True): stripped CausalLM weights ready for convert_hf_to_gguf.py
    """
    from safetensors import safe_open
    from safetensors.numpy import save_file as save_numpy_safetensors

    src = Path(model_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    pool_key = pooling.lower()
    if pool_key not in POOLING_MAP or POOLING_MAP[pool_key] == POOL_NONE:
        raise ValueError(f"pooling must be one of last|mean|first|cls, got: {pooling}")

    config_path = src / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {src}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    st_files = _iter_safetensor_files(src)
    tensors: dict[str, np.ndarray] = {}
    framework = "pt"
    try:
        import torch  # noqa: F401
    except ImportError:
        framework = "np"

    for st_file in st_files:
        with safe_open(str(st_file), framework=framework) as f:
            for k in f.keys():
                tensors[k] = _to_float32_numpy(f.get_tensor(k))

    w_key = b_key = None
    for wk, bk in _CANDIDATE_HEAD_KEYS:
        if wk in tensors:
            w_key = wk
            b_key = bk if (bk and bk in tensors) else None
            break
    if w_key is None:
        raise KeyError(f"Could not find classification head weight among {[k for k, _ in _CANDIDATE_HEAD_KEYS]}")

    w = tensors.pop(w_key)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D head weight for {w_key}, got shape {w.shape}")
    num_classes, d_model = w.shape
    b = tensors.pop(b_key) if b_key is not None else np.zeros((num_classes,), dtype=np.float32)

    spec = HeadSpec(
        head_type=HEAD_TYPE_LINEAR,
        pooling=POOLING_MAP[pool_key],
        d_model=d_model,
        d_out=num_classes,
        scale=1.0,
        temperature=float(temperature),
        w=w.astype(np.float32),
        b=b.astype(np.float32),
    )
    head_path = write_lchd_file(spec, dst / "head.lchd")

    id2label = config.get("id2label", {})
    if id2label:
        labels = [str(id2label.get(str(i), id2label.get(i, f"LABEL_{i}"))) for i in range(num_classes)]
    else:
        labels = [f"LABEL_{i}" for i in range(num_classes)]

    manifest = ClassifierManifest(
        head_file="head.lchd",
        head_type="linear",
        pooling=pool_key,
        activation=activation,
        max_state_tokens=int(config.get("max_position_embeddings", 512)),
        labels=labels,
        tasks={},
    )
    manifest_path = manifest.save(dst / "manifest.json")

    if copy_backbone:
        bb_dir = dst / "backbone"
        bb_dir.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
                shutil.copyfile(item, bb_dir / item.name)
        bb_cfg = dict(config)
        archs: Iterable[str] = bb_cfg.get("architectures", [])
        bb_cfg["architectures"] = [
            a.replace("ForSequenceClassification", "ForCausalLM") for a in archs
        ] or bb_cfg.get("architectures", [])
        (bb_dir / "config.json").write_text(json.dumps(bb_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        save_numpy_safetensors(tensors, str(bb_dir / "model.safetensors"), metadata={"format": "pt"})

    return head_path, manifest_path


def export_pointer_checkpoint(
    head_source: str | Path,
    out_dir: str | Path,
    tasks: dict[str, str] | None = None,
    labels: list[str] | None = None,
    max_state_tokens: int = 384,
) -> tuple[Path, Path]:
    """Packages a legacy head.bin or head.npz into LCHD v1 (head.lchd) + manifest.json."""
    src = Path(head_source)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    head_path = dst / "head.lchd"

    if src.suffix.lower() == ".npz":
        convert_npz_head_file(src, head_path)
    else:
        convert_legacy_head_file(src, head_path)

    manifest = ClassifierManifest(
        head_file="head.lchd",
        head_type="pointer",
        pooling="none",
        activation="softmax",
        max_state_tokens=max_state_tokens,
        labels=labels or ["Yes", "No"],
        tasks=tasks or {},
    )
    manifest_path = manifest.save(dst / "manifest.json")
    return head_path, manifest_path
