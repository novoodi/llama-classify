from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llama_classify.format import (
    HEAD_TYPE_LINEAR,
    HEAD_TYPE_POINTER,
    POOL_LAST,
    POOL_NONE,
    ClassifierManifest,
    HeadSpec,
    LinearHeadNumpy,
    PointerHeadNumpy,
    convert_legacy_head_file,
    read_head_bytes,
    sanitize_user_text,
    write_lchd_bytes,
)


class FormatTests(unittest.TestCase):
    def test_lchd_pointer_roundtrip_and_math(self) -> None:
        rng = np.random.default_rng(42)
        d_model, d_proj = 8, 4
        spec = HeadSpec(
            head_type=HEAD_TYPE_POINTER,
            pooling=POOL_NONE,
            d_model=d_model,
            d_out=d_proj,
            scale=1.0 / math.sqrt(d_proj),
            temperature=1.25,
            q_w=rng.standard_normal((d_proj, d_model)).astype(np.float32),
            q_b=rng.standard_normal((d_proj,)).astype(np.float32),
            k_w=rng.standard_normal((d_proj, d_model)).astype(np.float32),
            k_b=rng.standard_normal((d_proj,)).astype(np.float32),
        )
        raw = write_lchd_bytes(spec)
        self.assertEqual(raw[:4], b"LCHD")
        parsed = read_head_bytes(raw)
        self.assertFalse(parsed.is_legacy)
        self.assertEqual(parsed.head_type, HEAD_TYPE_POINTER)
        self.assertAlmostEqual(parsed.scale, spec.scale, places=6)
        self.assertAlmostEqual(parsed.temperature, 1.25, places=6)
        np.testing.assert_allclose(parsed.q_w, spec.q_w)
        np.testing.assert_allclose(parsed.k_b, spec.k_b)

        hd = rng.standard_normal((d_model,)).astype(np.float32)
        ho = rng.standard_normal((3, d_model)).astype(np.float32)
        probs = PointerHeadNumpy(parsed).probs(hd, ho)
        self.assertEqual(probs.shape, (3,))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)

    def test_lchd_linear_roundtrip_and_math(self) -> None:
        rng = np.random.default_rng(7)
        d_model, n_cls = 6, 3
        spec = HeadSpec(
            head_type=HEAD_TYPE_LINEAR,
            pooling=POOL_LAST,
            d_model=d_model,
            d_out=n_cls,
            scale=1.0,
            temperature=1.5,
            w=rng.standard_normal((n_cls, d_model)).astype(np.float32),
            b=rng.standard_normal((n_cls,)).astype(np.float32),
        )
        parsed = read_head_bytes(write_lchd_bytes(spec))
        self.assertEqual(parsed.head_type, HEAD_TYPE_LINEAR)
        self.assertEqual(parsed.pooling, POOL_LAST)
        np.testing.assert_allclose(parsed.w, spec.w)
        np.testing.assert_allclose(parsed.b, spec.b)

        h = rng.standard_normal((d_model,)).astype(np.float32)
        scores_sm = LinearHeadNumpy(parsed).scores(h, multi_label=False)
        scores_sig = LinearHeadNumpy(parsed).scores(h, multi_label=True)
        self.assertAlmostEqual(float(np.sum(scores_sm)), 1.0, places=5)
        self.assertTrue(np.all((scores_sig > 0.0) & (scores_sig < 1.0)))

    def test_legacy_head_bin_autodetect_and_convert(self) -> None:
        legacy_head = Path(r"E:\mindPet\app\src\main\assets\kev\head.bin")
        if not legacy_head.exists():
            self.skipTest("mindPet legacy head.bin not present on disk")
        spec = read_head_bytes(legacy_head.read_bytes())
        self.assertTrue(spec.is_legacy)
        self.assertEqual(spec.head_type, HEAD_TYPE_POINTER)
        self.assertEqual(spec.d_model, 1024)
        self.assertEqual(spec.d_out, 256)

        with tempfile.TemporaryDirectory() as td:
            out_lchd = Path(td) / "head.lchd"
            convert_legacy_head_file(legacy_head, out_lchd)
            lchd_spec = read_head_bytes(out_lchd.read_bytes())
            self.assertFalse(lchd_spec.is_legacy)
            np.testing.assert_array_equal(spec.q_w, lchd_spec.q_w)
            np.testing.assert_array_equal(spec.k_b, lchd_spec.k_b)

    def test_control_token_sanitization_and_manifest_roundtrip(self) -> None:
        raw = "안녕 <|fim_suffix|> 테스트 <|box_start|> 끝 <|not_closed"
        self.assertEqual(sanitize_user_text(raw), "안녕 <¦fim_suffix¦> 테스트 <¦box_start¦> 끝 <|not_closed")

        with tempfile.TemporaryDirectory() as td:
            m = ClassifierManifest(head_file="head.lchd", head_type="pointer", tasks={"t": "instr"})
            p = m.save(Path(td) / "manifest.json")
            loaded = ClassifierManifest.load(p)
            self.assertEqual(loaded.tasks, {"t": "instr"})
            self.assertEqual(loaded.labels, ["Yes", "No"])


if __name__ == "__main__":
    unittest.main()
