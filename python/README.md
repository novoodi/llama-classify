# llama-classify (Python Toolkit)

Python bindings, `LCHD` v1 head binary encoder/decoder, Hugging Face `ForSequenceClassification` exporter, and benchmark/CLI tools for [`llama-classify`](https://github.com/novoodi/llama-classify).

## Installation

```bash
pip install -e ./python
# With Hugging Face / PyTorch export dependencies:
pip install -e "./python[export]"
# With test dependencies:
pip install -e "./python[dev]"
```

## Quick Usage

```python
from llama_classify import ExecMode, LlamaClassifier

with LlamaClassifier("model.gguf", "head.lchd", exec_mode=ExecMode.SPARSE_PREFIX_COW) as clf:
    probs = clf.score_pointer_ids(token_ids, decide_pos=len(token_ids) - 1, option_positions=opt_pos)
```

For full documentation, architecture notes, and benchmarks, see the main repository [README](https://github.com/novoodi/llama-classify).
