from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llama_classify.export import export_hf_sequence_classifier
from llama_classify.format import HEAD_TYPE_LINEAR, POOL_LAST, ClassifierManifest, read_head_file


class ExportHfTests(unittest.TestCase):
    def test_export_hf_sequence_classifier_strips_head_and_writes_lchd(self) -> None:
        from safetensors import safe_open
        from safetensors.numpy import save_file

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf_seqcls"
            out = Path(td) / "exported"
            src.mkdir()

            cfg = {
                "architectures": ["Qwen3ForSequenceClassification"],
                "hidden_size": 8,
                "max_position_embeddings": 1024,
                "id2label": {"0": "negative", "1": "neutral", "2": "positive"},
            }
            (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (src / "tokenizer.json").write_text("{}", encoding="utf-8")

            rng = np.random.default_rng(123)
            tensors = {
                "model.embed_tokens.weight": rng.standard_normal((32, 8)).astype(np.float32),
                "model.norm.weight": np.ones((8,), dtype=np.float32),
                "score.weight": rng.standard_normal((3, 8)).astype(np.float32),
                "score.bias": np.array([0.1, -0.2, 0.3], dtype=np.float32),
            }
            save_file(tensors, str(src / "model.safetensors"))

            head_path, manifest_path = export_hf_sequence_classifier(
                src, out, pooling="last", activation="softmax", temperature=1.2, copy_backbone=True
            )

            spec = read_head_file(head_path)
            self.assertEqual(spec.head_type, HEAD_TYPE_LINEAR)
            self.assertEqual(spec.pooling, POOL_LAST)
            self.assertEqual(spec.d_model, 8)
            self.assertEqual(spec.d_out, 3)
            self.assertAlmostEqual(spec.temperature, 1.2, places=6)
            np.testing.assert_allclose(spec.w, tensors["score.weight"])
            np.testing.assert_allclose(spec.b, tensors["score.bias"])

            manifest = ClassifierManifest.load(manifest_path)
            self.assertEqual(manifest.labels, ["negative", "neutral", "positive"])
            self.assertEqual(manifest.pooling, "last")

            bb_cfg = json.loads((out / "backbone" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(bb_cfg["architectures"], ["Qwen3ForCausalLM"])
            with safe_open(str(out / "backbone" / "model.safetensors"), framework="np") as f:
                keys = set(f.keys())
                self.assertIn("model.embed_tokens.weight", keys)
                self.assertNotIn("score.weight", keys)
                self.assertNotIn("score.bias", keys)


if __name__ == "__main__":
    unittest.main()
