"""CLI entrypoint for llama-classify."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .export import export_hf_sequence_classifier
from .format import HEAD_TYPE_POINTER, convert_legacy_head_file, convert_npz_head_file, read_head_file


def _find_lc_bench() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    for sub in ("windows-x64/lc_bench.exe", "linux-x64/lc_bench", "macos/lc_bench"):
        p = repo_root / "dist" / sub
        if p.exists():
            return p
    raise FileNotFoundError("lc_bench binary not found under dist/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llama-classify")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-head", help="Inspect an LCHD v1 or legacy head.bin file")
    p_ins.add_argument("head", type=Path)

    p_conv = sub.add_parser("convert-legacy", help="Convert legacy head.bin or head.npz to LCHD v1")
    p_conv.add_argument("src", type=Path)
    p_conv.add_argument("dst", type=Path)

    p_exp = sub.add_parser("export-hf-seqcls", help="Export HuggingFace ForSequenceClassification to LCHD v1")
    p_exp.add_argument("--model-dir", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--pooling", default="last", choices=["last", "mean", "first", "cls"])
    p_exp.add_argument("--activation", default="softmax", choices=["softmax", "sigmoid"])
    p_exp.add_argument("--temperature", type=float, default=1.0)
    p_exp.add_argument("--no-copy-backbone", action="store_true")

    p_par = sub.add_parser("parity", help="Run native parity check via lc_bench")
    p_par.add_argument("args", nargs=argparse.REMAINDER)

    p_ben = sub.add_parser("bench", help="Run native ablation benchmark via lc_bench")
    p_ben.add_argument("args", nargs=argparse.REMAINDER)

    ns = parser.parse_args(argv)
    if ns.cmd == "inspect-head":
        spec = read_head_file(ns.head)
        print(json.dumps({
            "head_type": "pointer" if spec.head_type == HEAD_TYPE_POINTER else "linear",
            "pooling": spec.pooling,
            "d_model": spec.d_model,
            "d_out": spec.d_out,
            "scale": spec.scale,
            "temperature": spec.temperature,
            "is_legacy": spec.is_legacy,
        }, indent=2))
        return 0
    if ns.cmd == "convert-legacy":
        if ns.src.suffix.lower() == ".npz":
            spec = convert_npz_head_file(ns.src, ns.dst)
        else:
            spec = convert_legacy_head_file(ns.src, ns.dst)
        print(f"Converted {ns.src} -> {ns.dst} (d_model={spec.d_model}, d_out={spec.d_out})")
        return 0
    if ns.cmd == "export-hf-seqcls":
        h, m = export_hf_sequence_classifier(
            ns.model_dir, ns.out_dir,
            pooling=ns.pooling,
            activation=ns.activation,
            temperature=ns.temperature,
            copy_backbone=not ns.no_copy_backbone,
        )
        print(f"Exported head={h} manifest={m}")
        return 0
    if ns.cmd == "parity":
        exe = _find_lc_bench()
        return subprocess.call([str(exe), "parity", *ns.args])
    if ns.cmd == "bench":
        exe = _find_lc_bench()
        return subprocess.call([str(exe), "ablate", *ns.args])
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
