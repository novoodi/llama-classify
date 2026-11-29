# llama-classify

> **`llama.cpp` 기반의 초경량 온디바이스 텍스트·조건부 분류 SDK & 툴킷** — **1-logit `t_h_nextn` 희소 추출**(컴퓨트 버퍼 **−91.2%**)과 **하이브리드 Copy-on-Write KV + Gated DeltaNet 프리픽스 공유**(Cold **2.95×** / Warm **3.87×** ~ **7.05×** 가속), **Android 15+ 16KB 페이지 정렬 JNI · Python · C11 SDK**를 제공합니다.

[English README](README.md) · [헤드 바이너리 명세 (`LCHD v1`)](spec/lchd-v1.md) · [왜 DeltaNet에서 ONNX가 실패했는가](docs/01-why-not-onnx-deltanet.md) · [엔진 최적화 상세 분석](docs/02-engine-optimizations.md)

---

## 왜 `llama-classify`를 만들었는가?

**Qwen3.5-0.8B** 같은 최신 소형 언어 모델은 일반 어텐션과 **Gated DeltaNet** 선형 어텐션 블록을 결합한 하이브리드 구조를 사용합니다. 이 모델을 온디바이스 분류기로 배포할 때 세 가지 구조적 병목이 발생합니다.

1. **DeltaNet의 ONNX 변환 실패**: `torch.linalg.solve_triangular` 연산이 ONNX 변환 과정에서 수만 개 노드로 루프 전개되어 `OrtEnvironment`가 멈추거나 OOM이 발생하고, `dynamo=True`도 `ComplexDouble` 및 텐서 뷰 제약으로 실패합니다 ([상세 기록](docs/01-why-not-onnx-deltanet.md)).
2. **기존 `llama.cpp` `embeddings=true`의 거대한 낭비**: `cparams.embeddings = true`를 켜면 `output_all = true`가 강제되어 `[n_ubatch × n_vocab]`(`512 × 248,320`) 크기인 **492.0 MiB** 컴퓨트 버퍼가 잡히고, 분류기에서는 버리는 248k 어휘 `lm_head` 행렬곱을 프롬프트의 **모든 토큰**에 대해 실행합니다.
3. **다중 질문 시 컨텍스트 재계산**: 하나의 메시지/문서(`state`)에 대해 $Q$개의 분류 질문을 던질 때 매번 `state`를 처음부터 다시 계산합니다.

`llama-classify`는 양자화된 **GGUF 백본**과 경량 **FP32 분류 헤드(`LCHD v1`)** 를 분리한 채 위 세 문제를 모두 해결합니다.

- **`PointerHead` (`LC_HEAD_POINTER`)**: 공유 컨텍스트에 대한 다지선다 조건부 의사결정 분류 ($z_j = \frac{\text{scale}}{T}\langle W_k h_{\text{opt}_j} + b_k, W_q h_{\text{decide}} + b_q \rangle$).
- **`LinearHead` (`LC_HEAD_LINEAR`)**: 표준 HuggingFace `AutoModelForSequenceClassification` 분류 헤드 (`LAST`, `MEAN`, `FIRST`/`[CLS]` 풀링, softmax / sigmoid).

---

## 아키텍처

```mermaid
flowchart LR
    State["입력 State / 텍스트<br/>(UTF-8 + 제어 토큰 위조 방어)"] --> Engine
    subgraph Engine["libllamaclassify (C11 / C++17 on llama.cpp)"]
        direction TB
        Prefill["seq 0: State 프리필<br/>(lm_head 출력 0개, 프리픽스 캐시)"] --> CoW["llama_memory_seq_cp(0 -> 1)<br/>Zero-Copy KV + CoW DeltaNet 포크"]
        CoW --> Branch["seq 1: 질문 브랜치 디코드<br/>t_h_nextn 희소 추출 (lm_head 1개)"]
    end
    Branch --> HeadSelect{"LCHD v1 헤드<br/>(또는 레거시 head.bin)"}
    HeadSelect -->|"LC_HEAD_POINTER"| Pointer["PointerHead<br/>K-way 조건부 스코어링"]
    HeadSelect -->|"LC_HEAD_LINEAR"| Linear["LinearHead<br/>LAST / MEAN / FIRST 풀링"]
    Pointer --> Bindings["바인딩: C11 API · Python ctypes · Kotlin JVM / Android AAR (16KB ELF)"]
    Linear --> Bindings
```

---

## 실측 벤치마크

모든 데스크톱 수치는 **AMD Ryzen 9 9900X (Windows 11 x64, AVX2, 4 threads)** 에서 `lc_bench.exe`로 `kev-notif-v3-Q6_K.gguf`를 직접 측정한 결과이며, 원본 JSON은 [`benchmarks/results/`](benchmarks/results/)에 보관되어 있습니다.

### 1. 엔진 최적화 어블레이션 (112토큰 한국어 대화 state, 10회 중앙값)

| 모드 | 컴퓨트 버퍼 | $Q=1$ | $Q=2$ | $Q=4$ | $Q=6$ | 가속비 ($Q=6$) |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline_ub512` (`embeddings=true`) | 492.0 MiB (515.9 MB) | 539.1 ms | 1,104.9 ms | 2,069.1 ms | 2,902.8 ms | 1.00× |
| `sparse_ub512` (`t_h_nextn` 1-logit) | **43.2 MiB (45.3 MB, −91.2%)** | 386.6 ms | 781.9 ms | 1,457.0 ms | 2,106.4 ms | **1.38×** |
| `cow_cold` (`sparse` + `seq_cp` 공유) | **43.3 MiB (45.4 MB, −91.2%)** | 415.4 ms | 596.3 ms | 825.5 ms | **985.4 ms** | **2.95×** |
| `cow_warm` (`cached_state_ids` 적중) | **43.3 MiB (45.4 MB, −91.2%)** | **178.9 ms** | **358.0 ms** | **578.3 ms** | **750.9 ms** | **3.87×** |

### 2. 컨텍스트(State) 길이별 스케일링 ($Q = 4$ 태스크, 10회 중앙값)

| State 길이 | `baseline_ub512` | `sparse_ub512` | `cow_cold` | `cow_warm` | `cow_cold` / `cow_warm` 가속비 |
| --- | --- | --- | --- | --- | --- |
| 29 토큰 | 1,046.1 ms | 774.0 ms | 654.6 ms | 571.7 ms | 1.60× / 1.83× |
| 81 토큰 | 1,670.2 ms | 1,225.1 ms | 770.9 ms | 573.2 ms | 2.17× / 2.91× |
| 178 토큰 | 2,702.3 ms | 1,987.6 ms | 973.5 ms | 587.7 ms | 2.78× / 4.60× |
| 309 토큰 | 4,195.3 ms | 3,065.8 ms | **1,240.1 ms** | **594.7 ms** | **3.38× / 7.05×** |

### 3. PyTorch 정합성 & 실기기(Galaxy Z Fold7) 측정치

| 환경 / 벤치마크 | 모델 / 양자화 | 판정 일치 | 토큰 ID 일치 | 평균 확률 차 | 지연 시간 |
| --- | --- | --- | --- | --- | --- |
| 데스크톱 `pt_reference.json` (`cow`) | `kev-ko-Q8_0` | **64 / 64** | 64 / 64 | 0.00138 | 124.7 ms/row |
| 데스크톱 `pt_reference.json` (`cow`) | `kev-ko-Q6_K` | **64 / 64** | 64 / 64 | 0.00419 | 100.8 ms/row |
| 데스크톱 `pt_reference.json` (`cow`) | `kev-ko-Q4_K_M` | 62 / 64 | 64 / 64 | 0.02703 | 78.1 ms/row |
| 데스크톱 `parity.json` (`cow`) | `kev-notif-v3-Q6_K` | **60 / 60** | 60 / 60 | 0.00235 | 210.4 ms/row |
| Galaxy Z Fold7 (`SM-F966N`, ARM64 `i8mm`, 4스레드, `read+repack`)* | `kev-ko-Q6_K` (647 MB) | **64 / 64** | 64 / 64 | — | **296 ms/row** (PSS 1.12 GB, 로드 0.86초) |

\*모바일 수치는 `t_h_nextn` + `seq_cp` 통합 전 `mindPet` 실기기(`SM-F966N`)에서 측정된 기준선입니다.

---

## 빠른 시작 (Quickstart)

### 네이티브 라이브러리 빌드
```powershell
# Windows x64 (dist/windows-x64/llamaclassify.dll 및 lc_bench.exe 생성)
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1 -LlamaSrc <llama.cpp-경로>

# Android arm64-v8a (16KB ELF 정렬 적용 후 kotlin/llamaclassify-android/.../jniLibs로 복사)
powershell -ExecutionPolicy Bypass -File scripts/build_android.ps1 -LlamaSrc <llama.cpp-경로>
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
    print(probs)
```

### HuggingFace `ForSequenceClassification` 변환
```bash
llama-classify export-hf-seqcls \
  --model-dir ./my-qwen-seqcls \
  --out-dir ./exported \
  --pooling last \
  --activation softmax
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

## 라이선스

MIT — [LICENSE](LICENSE) 참고.
