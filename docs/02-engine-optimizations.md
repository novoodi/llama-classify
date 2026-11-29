# Engine Optimizations & Systems Deep-Dive

This document explains the systems-level optimizations that turn `llama.cpp` from an autoregressive text generator into a fast, bounded-memory classification engine in `llama-classify`.

---

## 1. Eliminating the `cparams.embeddings = true` `lm_head` Trap

### The Bottleneck in Stock `llama.cpp`
In `llama.cpp` (`llama-context.cpp`), setting `cp.embeddings = true` sets:

```cpp
const bool output_all = cparams.embeddings;
```

Even when `pooling_type == LLAMA_POOLING_TYPE_NONE` and a caller only needs hidden states at 3 readout positions (`decide`, `opt_0`, `opt_1`), `output_all = true` causes two major costs:
1. **Unnecessary 248k-vocab `lm_head` matmuls**: In architectures like `Qwen3.5` (`qwen35.cpp`), `model.output` (`[1024, 248,320]`) runs on **every token in the batch** (100+ tokens instead of 1).
2. **Oversized Compute Buffers**: `llama_context` reserves `graph_reserve(n_ubatch, ..., n_outputs_pp)` where `n_outputs_pp = min(n_tokens, cparams.n_outputs_max)`. Because `n_outputs_max` defaults to `n_batch` (`512`), `ggml` allocates `512 × 248,320 × 4B ≈ 485 MiB` (total `compute_buffer` **492.0 MiB** / `515,920,363` bytes).

### Our Solution (`LC_EXEC_SPARSE_FULL_ROW`)
Instead of `cparams.embeddings = true`, `llama-classify` sets:
- `cp.embeddings = false`
- `cp.n_outputs_max = 16`, `cp.n_outputs_max_per_seq = 16`
- `llama_set_embeddings_nextn(ctx, true, /*masked=*/false)`
- Only the final token of the batch sets `batch.logits[n - 1] = 1` (so `n_outputs = 1`).

In `qwen35.cpp`, `output_norm` executes for all batch tokens and writes `res->t_h_nextn` **before** `inp_out_ids` subsamples `cur` for `lm_head`. Thus `llama_get_embeddings_nextn_ith(ctx, idx)` reads exact post-RMSNorm hidden vectors at any token index `idx`, while `lm_head` executes on **1 token** instead of the whole batch. (Legacy architectures that do not populate `t_h_nextn` automatically fall back to `llama_set_embeddings(ctx, true)` + `llama_get_embeddings_ith`).

**Measured Impact (`kev-notif-v3-Q6_K.gguf`, Ryzen 9 9900X, 4 threads):**
- `compute_buffer`: **515,920,363 bytes (492.0 MiB) → 45,256,540 bytes (43.2 MiB)** (**−91.2%**)
- Probability difference vs `BASELINE_FULL_EMBED`: **`0.0`** (bit-identical)
- Latency ($Q = 4$, 112-token state): **2,069.1 ms → 1,457.0 ms** (**1.42× speedup**)

---

## 2. Hybrid Copy-on-Write State Prefix Sharing (`LC_EXEC_SPARSE_PREFIX_COW`)

Conditional classification evaluates $Q$ independent questions over the same `state` context:

```
seq 0:  [ <|fim_prefix|> state_tokens (Ls) ]           <- decoded ONCE (0 lm_head outputs)
            │
            ├── llama_memory_seq_cp(mem, 0, 1, 0, Ls)  <- O(1) KV share + CoW DeltaNet cell fork
            ▼
seq 1:  [ shared state ] + [ <|fim_middle|> instr_q <opt> ... <decide> (Lb) ]  <- decoded per Q
```

### How Hybrid Memory CoW Works in `llama.cpp`
A `Qwen3.5` hybrid model uses `llama_memory_hybrid`, which owns both:
1. **`mem_attn` (`llama_kv_cache`)**: Attention KV cache for full-attention layers. `llama_memory_seq_cp(0 -> 1)` shares KV metadata slots without duplicating KV tensors.
2. **`mem_recr` (`llama_memory_recurrent`)**: Conv1D + Gated DeltaNet recurrent states. `llama_memory_seq_cp` marks `seq 0`'s recurrent cell as shared (`cell.seq_id = {0, 1}`), and on the first `llama_decode` for `seq 1`, `find_slot` performs a **Copy-on-Write fork** into a free recurrent cell while leaving `seq 0`'s state untouched.

To enable this cleanly, `lc_open` sets `cp.n_seq_max = 2`, `cp.kv_unified = true`, and `cp.swa_full = true`. Furthermore:
- `seq 0` prefill runs with `llama_set_embeddings_nextn(ctx, false, false)` and `batch.logits[i] = 0` (**zero** `lm_head` matmuls).
- `lc_engine` caches `cached_state_ids`; repeated queries on the same state hit the cache with **0.0 ms** state prefill (`prefix_cache_hits`).

### Numerical Verification: FP32 Exactness vs `Q6_K` GEMM `M`-Blocking
- **FP32 (`kev-notif-v3-f32.gguf`)**: `BASELINE_FULL_EMBED` (`ubatch=512`), `SPARSE_PREFIX_COW` (`ubatch=512`), and `SPARSE_PREFIX_COW` (`ubatch=128`) produce **bit-identical** probabilities (`[0.9313177466, 0.0686822608]`, `0.0` diff), proving the `seq_cp` CoW fork is mathematically exact.
- **Warm vs Cold CoW (`Q6_K`)**: `cow_warm` vs `cow_cold` produces **`0.0` difference** (`<= 1e-6`) across every $Q \in \{1..6\}$ and every state length (`29..309` tokens), confirming `seq 0` is never mutated by `seq 1`.
- **`Q6_K` Batch-Split Variance**: On quantized `Q6_K`, splitting `[0..Ls+Lb-1]` into `[0..Ls-1]` + `[Ls..Ls+Lb-1]` changes `ggml_mul_mat` `M`-tile accumulation and DeltaNet chunk boundaries, producing minor probability variance (`mean_prob_diff = 0.00235` vs PyTorch on `parity.json`, actually *lower* than `baseline`'s `0.00239`, with **60/60 decision agreement**). Similarly, running `baseline` at `n_ubatch=128` on a 178-token prompt shifts borderline `Q6_K` probabilities by `0.065` because of multi-ubatch splitting—whereas `cow_128` avoids splitting both `112`-token state and `66`-token branch.

---

## 3. Mobile Memory & Android 15+ Engineering

### Dual-Copy Avoidance (`read + repack` on Galaxy Z Fold7)
In `mindPet` hardware profiling on a Samsung Galaxy Z Fold7 (`SM-F966N`, Snapdragon 8 Elite, `Q6_K` 647 MB):

| Config (4 threads, `n_ubatch=128`) | Process PSS | Latency / row | Parity (vs PyTorch) |
| --- | --- | --- | --- |
| `mmap` + `CPU_REPACK` | 1.52 GB | 281 ms | 64/64 |
| **`read` (`load_mode=0`) + `CPU_REPACK`** | **1.12 GB** | **285–304 ms** | **64/64** |
| `mmap`, `CPU_REPACK` off | 0.92 GB | 683 ms | 64/64 |

Using `mmap` together with ARM `i8mm`/`dotprod` weight repacking keeps **both** the memory-mapped original weights (~608 MB) and the repacked weights (~588 MB) resident. Reading (`load_mode = 0`) and freeing temporary weights after repacking saves **400 MB PSS** at full `i8mm` speed.

### Android 15+ 16KB ELF Page Alignment
Google Play requires native libraries targeting Android 15+ devices to align `PT_LOAD` ELF segments to 16 KB (`0x4000`). `native/CMakeLists.txt` passes `-Wl,-z,max-page-size=16384` on Android, verified by `llvm-readobj --program-headers`:
all three `PT_LOAD` segments in `libllamaclassify.so` report `Alignment: 16384`.

### Windows JVM / MSVC 14.44 ABI Lesson
When loading `llamaclassify.dll` inside JDK 17 on Windows, `java.exe` preloads its own older `msvcp140.dll`. Compiling with MSVC 14.44 without `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` causes an access violation inside `std::call_once` / `std::mutex`. Defining `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` under `if(MSVC)` in `native/CMakeLists.txt` ensures clean ABI compatibility with JDK 17+.
