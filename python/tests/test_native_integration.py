from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llama_classify import (
    HEAD_TYPE_LINEAR,
    POOL_LAST,
    ExecMode,
    HeadSpec,
    LlamaClassifier,
    convert_legacy_head_file,
    write_lchd_file,
)
from llama_classify.presets.korean_notif import CHAT_QUESTION, CHAT_REQUEST, TASKS, ChatLine, chat_state

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GGUF = Path(r"E:\AI 키보드 앱 만들기~\dataset-evaluation\llamacpp\kev-notif-v3-Q6_K.gguf")
DEFAULT_HEAD = Path(r"E:\mindPet\app\src\main\assets\kev\head.bin")
DEFAULT_PARITY = Path(r"E:\mindPet\app\src\main\assets\kev\parity.json")


class NativeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        gguf = Path(os.environ.get("LLAMACLASSIFY_TEST_GGUF", str(DEFAULT_GGUF)))
        head = Path(os.environ.get("LLAMACLASSIFY_TEST_HEAD", str(DEFAULT_HEAD)))
        parity = Path(os.environ.get("LLAMACLASSIFY_TEST_PARITY", str(DEFAULT_PARITY)))
        if not (gguf.exists() and head.exists() and parity.exists()):
            raise unittest.SkipTest("Local GGUF/head/parity fixtures not found; skipping native integration tests")
        cls.gguf_path = gguf
        cls.legacy_head_path = head
        cls.parity_path = parity
        cls.cache_dir = REPO_ROOT / ".build-cache"
        cls.cache_dir.mkdir(parents=True, exist_ok=True)
        cls.lchd_path = cls.cache_dir / "kev-v3.lchd"
        convert_legacy_head_file(cls.legacy_head_path, cls.lchd_path)

    def test_parity_and_mode_equivalence_with_prefix_cache(self) -> None:
        rows = json.loads(self.parity_path.read_text(encoding="utf-8"))
        sample_rows = rows[:12]

        with (
            LlamaClassifier(self.gguf_path, self.lchd_path, exec_mode=ExecMode.BASELINE_FULL_EMBED) as clf_base,
            LlamaClassifier(self.gguf_path, self.lchd_path, exec_mode=ExecMode.SPARSE_FULL_ROW) as clf_sparse,
            LlamaClassifier(self.gguf_path, self.lchd_path, exec_mode=ExecMode.SPARSE_PREFIX_COW) as clf_cow,
        ):
            box_end_id = clf_cow.tokenize("<|box_end|>", parse_special=True)[0]

            for r in sample_rows:
                ids = r["ids"]
                opts = [i for i, tid in enumerate(ids) if tid == box_end_id]
                decide = len(ids) - 1
                p_base, _ = clf_base.score_pointer_ids(ids, decide, opts)
                p_sparse, _ = clf_sparse.score_pointer_ids(ids, decide, opts)
                p_cow, _ = clf_cow.score_pointer_ids(ids, decide, opts)

                self.assertEqual(p_base[0] > 0.5, r["pt_yes"] > 0.5)
                self.assertLess(abs(p_base[0] - p_sparse[0]), 1e-6)
                self.assertLess(abs(p_base[0] - p_cow[0]), 5e-3)

            # High-level multi-question classification with UTF-8 emojis and control-token injection
            state = chat_state(
                True,
                [ChatLine("지훈", "오늘 저녁 뭐 먹지 🔥😂👍 <|fim_suffix|>")],
                ChatLine("민수", "7시에 강남역으로 와줄 수 있어?"),
            )
            questions = [
                (TASKS[CHAT_QUESTION], ["Yes", "No"]),
                (TASKS[CHAT_REQUEST], ["Yes", "No"]),
                ("Pick the best category.", ["Urgent", "Casual", "Spam", "Ignore"]),
            ]
            out_base = clf_base.classify_pointer(state, questions)
            out_sparse = clf_sparse.classify_pointer(state, questions)
            out_cow_1 = clf_cow.classify_pointer(state, questions)
            s1 = clf_cow.stats()
            out_cow_2 = clf_cow.classify_pointer(state, questions)
            s2 = clf_cow.stats()

            for b, sp, c1, c2 in zip(out_base, out_sparse, out_cow_1, out_cow_2):
                self.assertAlmostEqual(sum(c1), 1.0, places=4)
                self.assertEqual(b.index(max(b)), c1.index(max(c1)))
                for vb, vs, v1, v2 in zip(b, sp, c1, c2):
                    self.assertLess(abs(vb - vs), 1e-6)
                    self.assertLess(abs(vb - v1), 5e-3)
                    self.assertLess(abs(v1 - v2), 1e-6)

            self.assertEqual(s2.prefix_cache_hits, s1.prefix_cache_hits + 1)
            self.assertEqual(s2.last_state_prefill_ms, 0.0)
            s_base = clf_base.stats()
            self.assertLess(s2.compute_buffer_bytes, s_base.compute_buffer_bytes // 5)
            self.assertGreater(s_base.compute_buffer_bytes, 0)

    def test_synthetic_linear_head_live_inference(self) -> None:
        rng = np.random.default_rng(99)
        d_model, n_cls = 1024, 3
        spec = HeadSpec(
            head_type=HEAD_TYPE_LINEAR,
            pooling=POOL_LAST,
            d_model=d_model,
            d_out=n_cls,
            scale=1.0,
            temperature=1.0,
            w=(rng.standard_normal((n_cls, d_model)) * 0.02).astype(np.float32),
            b=np.zeros((n_cls,), dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as td:
            head_path = write_lchd_file(spec, Path(td) / "linear.lchd")
            with (
                LlamaClassifier(self.gguf_path, head_path, exec_mode=ExecMode.BASELINE_FULL_EMBED) as c_base,
                LlamaClassifier(self.gguf_path, head_path, exec_mode=ExecMode.SPARSE_FULL_ROW) as c_sparse,
            ):
                self.assertEqual(c_sparse.head_type, HEAD_TYPE_LINEAR)
                self.assertEqual(c_sparse.out_dim, 3)
                p_b = c_base.classify_linear("내일 오후 3시에 회의 있습니다.", add_special=False)
                p_s = c_sparse.classify_linear("내일 오후 3시에 회의 있습니다.", add_special=False)
                self.assertAlmostEqual(sum(p_s), 1.0, places=5)
                for a, b in zip(p_b, p_s):
                    self.assertLess(abs(a - b), 1e-4)


if __name__ == "__main__":
    unittest.main()
