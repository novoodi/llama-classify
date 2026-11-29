# llama-classify

> **Fast, decoupled, zero-generation on-device classification on `llama.cpp`** — featuring **1-logit sparse `t_h_nextn` readout** (**−91.2% compute buffer**), **Hybrid Copy-on-Write KV + Gated DeltaNet prefix sharing** (up to **3.87× faster** cold / **7.05× faster** warm), and **Android 15+ 16KB-aligned JNI + Python + C11 SDKs**.

[한국어 문서 (README.ko.md)](README.ko.md) · [Head Binary Spec (`LCHD v1`)](spec/lchd-v1.md) · [Why Not ONNX for DeltaNet?](docs/01-why-not-onnx-deltanet.md) · [Engine Optimizations Deep-Dive](docs/02-engine-optimizations.md)

---

## Why `llama-classify`?

Modern small language models such as **Qwen3.5-0.8B** combine standard attention with **Gated DeltaNet** linear-attention blocks. In practice, deploying them for on-device classification hits three structural roadblocks:

1. **ONNX Export Fails on DeltaNet**: `torch.linalg.solve_triangular` unrolls into tens of thousands of nodes (`OrtEnvironment` hang/OOM) and `dynamo=True` fails on `ComplexDouble` / view constraints ([details](docs/01-why-not-onnx-deltanet.md)).
2. **Stock `llama.cpp` `embeddings=true` Wastes ~470 MB & Massive FLOPs**: Setting `cparams.embeddings = true` forces `output_all = true`, reserving **492.0 MiB** of compute buffers for `[n_ubatch × n_vocab]` (`512 × 248,320`) and running the 248k-vocab `lm_head` matmul on **every token** in the prompt—even though classifiers throw away all vocabulary logits.
3. **Multi-Question Recomputation**: Evaluating $Q$ conditional questions over one shared message or document naively recomputes the shared prefix $Q$ times.

`llama-classify` solves all three while keeping the quantized **GGUF backbone** cleanly decoupled from lightweight **FP32 classification heads (`LCHD v1`)**:

- **`PointerHead` (`LC_HEAD_POINTER`)**: Multi-branch conditional $K$-way decision classification ($z_j = \frac{\text{scale}}{T}\langle W_k h_{\text{opt}_j} + b_k, W_q h_{\text{decide}} + b_q \rangle$).
- **`LinearHead` (`LC_HEAD_LINEAR`)**: Standard HuggingFace `AutoModelForSequenceClassification` heads (`LAST`, `MEAN`, `FIRST`/`[CLS]` pooling, softmax or multi-label sigmoid).

---

## Architecture

```mermaid
flowchart LR
    State["Input State / Text<br/>(UTF-8 + Control-Token Sanitizer)"] --> Engine
    subgraph Engine["libllamaclassify (C11 / C++17 on llama.cpp)"]
        direction TB
        Prefill["seq 0: State Prefill<br/>(0 lm_head logits, cached prefix)"] --> CoW["llama_memory_seq_cp(0 -> 1)<br/>Zero-Copy KV + CoW DeltaNet Fork"]
        CoW --> Branch["seq 1: Branch Decode<br/>Sparse t_h_nextn (1 lm_head logit)"]
    end
    Branch --> HeadSelect{"LCHD v1 Head<br/>(or legacy head.bin)"}
    HeadSelect -->|"LC_HEAD_POINTER"| Pointer["PointerHead<br/>K-way Conditional Scoring"]
    HeadSelect -->|"LC_HEAD_LINEAR"| Linear["LinearHead<br/>LAST / MEAN / FIRST Pooling"]
    Pointer --> Bindings["Bindings: C11 API · Python ctypes · Kotlin JVM / Android AAR (16KB ELF)"]
    Linear --> Bindings
```

---

## Measured Benchmarks

All desktop benchmarks were run directly via `lc_bench.exe` on **AMD Ryzen 9 9900X (Windows 11 x64, AVX2, 4 threads)** using `kev-notif-v3-Q6_K.gguf` (Qwen3.5-0.8B hybrid DeltaNet, `Q6_K`), and saved verbatim in [`benchmarks/results/`](benchmarks/results/).

### 1. Engine Optimization Ablation (112-token Korean chat state, median of 10 runs)

| Mode | Compute Buffer | $Q=1$ | $Q=2$ | $Q=4$ | $Q=6$ | Speedup ($Q=6$) |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline_ub512` (`embeddings=true`) | 492.0 MiB (515.9 MB) | 539.1 ms | 1,104.9 ms | 2,069.1 ms | 2,902.8 ms | 1.00× |
| `sparse_ub512` (`t_h_nextn` 1-logit) | **43.2 MiB (45.3 MB, −91.2%)** | 386.6 ms | 781.9 ms | 1,457.0 ms | 2,106.4 ms | **1.38×** |
| `cow_cold` (`sparse` + `seq_cp` prefix) | **43.3 MiB (45.4 MB, −91.2%)** | 415.4 ms | 596.3 ms | 825.5 ms | **985.4 ms** | **2.95×** |
| `cow_warm` (`cached_state_ids` hit) | **43.3 MiB (45.4 MB, −91.2%)** | **178.9 ms** | **358.0 ms** | **578.3 ms** | **750.9 ms** | **3.87×** |

### 2. State Length Scaling ($Q = 4$ tasks, median of 10 runs)

| State Length | `baseline_ub512` | `sparse_ub512` | `cow_cold` | `cow_warm` | `cow_cold` / `cow_warm` Speedup |
| --- | --- | --- | --- | --- | --- |
| 29 tokens | 1,046.1 ms | 774.0 ms | 654.6 ms | 571.7 ms | 1.60× / 1.83× |
| 81 tokens | 1,670.2 ms | 1,225.1 ms | 770.9 ms | 573.2 ms | 2.17× / 2.91× |
| 178 tokens | 2,702.3 ms | 1,987.6 ms | 973.5 ms | 587.7 ms | 2.78× / 4.60× |
| 309 tokens | 4,195.3 ms | 3,065.8 ms | **1,240.1 ms** | **594.7 ms** | **3.38× / 7.05×** |

### 3. PyTorch Parity & Mobile Hardware Measurements

| Benchmark / Device | Model / Quant | Decision Agreement | ID Match | Mean Prob Diff | Latency |
| --- | --- | --- | --- | --- | --- |
| Desktop `pt_reference.json` (`cow`) | `kev-ko-Q8_0` | **64 / 64** | 64 / 64 | 0.00138 | 124.7 ms/row |
| Desktop `pt_reference.json` (`cow`) | `kev-ko-Q6_K` | **64 / 64** | 64 / 64 | 0.00419 | 100.8 ms/row |
| Desktop `pt_reference.json` (`cow`) | `kev-ko-Q4_K_M` | 62 / 64 | 64 / 64 | 0.02703 | 78.1 ms/row |
| Desktop `parity.json` (`cow`) | `kev-notif-v3-Q6_K` | **60 / 60** | 60 / 60 | 0.00235 | 210.4 ms/row |
| Galaxy Z Fold7 (`SM-F966N`, ARM64 `i8mm`, 4 threads, `read+repack`)* | `kev-ko-Q6_K` (647 MB) | **64 / 64** | 64 / 64 | — | **296 ms/row** (1.12 GB PSS, 0.86 s load) |

\*Mobile baseline measured on Galaxy Z Fold7 (Snapdragon 8 Elite) prior to integrating `t_h_nextn` + `seq_cp` optimizations.

---

## Quickstart

### Build Native Libraries
```powershell
# Windows x64 (produces dist/windows-x64/llamaclassify.dll & lc_bench.exe)
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1 -LlamaSrc <path-to-llama.cpp>

# Android arm64-v8a with 16KB ELF page alignment (copies to kotlin/llamaclassify-android/.../jniLibs)
powershell -ExecutionPolicy Bypass -File scripts/build_android.ps1 -LlamaSrc <path-to-llama.cpp>
```

### Python (`pip install -e ./python`)
```python
from llama_classify import LlamaClassifier, ExecMode
from llama_classify.presets.korean_notif import TASKS, CHAT_QUESTION, CHAT_REQUEST, ChatLine, chat_state

state = chat_state(False, [], ChatLine("민수", "내일 몇 시에 역에서 볼래?"))
questions = [
    (TASKS[CHAT_QUESTION], ["Yes", "No"]),
    (TASKS[CHAT_REQUEST], ["Yes", "No"]),
]

with LlamaClassifier("kev-notif-v3-Q6_K.gguf", "head.lchd", exec_mode=ExecMode.SPARSE_PREFIX_COW) as clf:
    probs = clf.classify_pointer(state, questions)
    print(probs)  # [[P(Yes), P(No)], [P(Yes), P(No)]]
```

### Export Any HuggingFace `ForSequenceClassification` Model
```bash
llama-classify export-hf-seqcls \
  --model-dir ./my-qwen-seqcls \
  --out-dir ./exported \
  --pooling last \
  --activation softmax

# Then convert ./exported/backbone with llama.cpp's convert_hf_to_gguf.py
```

### Kotlin / Android SDK
```kotlin
LlamaClassifier.open(ggufFile, headFile, ClassifierConfig(execMode = ExecMode.SPARSE_PREFIX_COW)).use { clf ->
    val results = clf.classifyPointer(
        state = KoreanNotifPreset.chatState(false, emptyList(), KoreanNotifPreset.Line("민수", "내일 몇 시?")),
        questions = listOf(
            PointerQuestion("question", KoreanNotifPreset.TASKS.getValue(KoreanNotifPreset.CHAT_QUESTION)),
            PointerQuestion("request", KoreanNotifPreset.TASKS.getValue(KoreanNotifPreset.CHAT_REQUEST)),
        ),
    )
    println(results["question"]?.yesProb)
}
```

### C11 API
```c
#include "llamaclassify.h"

lc_config_t cfg = lc_default_config();
lc_engine_t * eng = lc_open("model.gguf", "head.lchd", &cfg);
float scores[3];
lc_classify_linear(eng, "Great battery life!", -1, 512, 1, 0, scores, NULL);
lc_close(eng);
```

---

## Repository Structure

```
├── native/
│   ├── include/llamaclassify.h       # Portable C11 public API
│   ├── src/llamaclassify.cpp         # Sparse t_h_nextn, CoW seq_cp, LCHD v1 + legacy loader
│   ├── jni/llamaclassify_jni.cpp     # JNI adapter (io.github.novoodi.llamaclassify.NativeBridge)
│   └── cli/lc_bench.cpp              # Reproducible parity & ablation benchmark CLI
├── python/
│   ├── llama_classify/               # ctypes runtime, HF seqcls exporter, LCHD v1 tools, CLI
│   └── tests/                        # Unit + live native integration tests
├── kotlin/
│   ├── llamaclassify-core/           # JVM Kotlin SDK + live JNI parity tests
│   └── llamaclassify-android/        # Android AAR module (arm64-v8a, 16KB ELF aligned)
├── spec/lchd-v1.md                   # LCHD v1 binary head & manifest.json specification
├── benchmarks/results/               # Verified JSON parity & ablation outputs
└── docs/                             # Architecture & optimization deep-dives
```

## License

MIT — see [LICENSE](LICENSE).
