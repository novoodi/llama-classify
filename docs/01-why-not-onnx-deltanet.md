# Why Not ONNX for Hybrid DeltaNet / SSM Edge Classifiers?

Before building `llama-classify` on top of `llama.cpp`, we attempted to deploy `Qwen3.5-0.8B` (with a `PointerHead` classifier) to Android using **`onnxruntime-android`**. That path failed structurally due to the hybrid **Gated DeltaNet** (`linear_attention`) architecture.

This note documents the concrete failure modes we observed on PyTorch 2.8 / 2.9+ and Android `onnxruntime`, and explains why `llama.cpp` + decoupled head projection was chosen instead.

---

## 1. Architecture Mismatch: Linear-Attention Recurrence vs Static ONNX Graphs

Modern small language models such as `Qwen3.5-0.8B` replace most quadratic self-attention layers with **Gated DeltaNet** linear-attention / state-space blocks.

In HuggingFace's PyTorch reference implementation, `chunk_gated_delta_rule` solves an intra-chunk lower-triangular linear system using `torch.linalg.solve_triangular`:

1. **ONNX Opset 14 Operator Gap & Loop Unrolling Explosion**:
   - Standard mobile ONNX Runtime opsets lack native support for `torch.linalg.solve_triangular`.
   - The legacy JIT tracer falls back to unrolling the Python sequence loop across every layer (`L` steps per layer).
   - Even with a fixed sequence length of 64 tokens, each layer expands into dozens of hardcoded `Gather`, `Slice`, and `Scatter` nodes — inflating the exported graph to **tens of thousands of nodes**.
   - On both desktop and Android (`OrtEnvironment.createSession`), graph optimization hangs or runs out of memory (OOM) during session initialization.
   - Even when exported at FP32, numerical parity drifted on test sentences (`49/64` agreement vs PyTorch in our initial baseline test, compared to `64/64` on `llama.cpp` F32/Q8_0/Q6_K).

2. **TorchDynamo (`dynamo=True`) Exporter Failures**:
   - Using the newer PyTorch `dynamo=True` ONNX exporter with `dynamic_axes` fails at graph capture time on Qwen3.5 tensor view reshaping (`query.reshape`) and complex rotary embedding types (`torch._dynamo.exc.UserError: Constraints violated`, `ScalarType ComplexDouble is an unexpected tensor scalar type`).

---

## 2. Why Stock `llama.cpp` / MediaPipe Still Needed Engineering

Standard on-device LLM runtimes (`llama.cpp` `llama-cli`/`llama-server`, MediaPipe GenAI / LiteRT-LM) are designed for **autoregressive text generation** (`CausalLM`), not structured discriminative classification:

1. **Custom Heads (`PointerHead` / `LinearHead`)**: `llama.cpp` exposes `t_embd` / `t_h_nextn` hidden states, not arbitrary projection heads like `PointerHead`.
2. **The `cparams.embeddings = true` `lm_head` Trap**: Enabling `embeddings = true` in `llama.cpp` forces `output_all = true`, which reserves ~500 MB of compute buffers for `[n_ubatch × n_vocab]` (`512 × 248,320 × 4B`) and executes the massive vocabulary projection on **every token** in the prompt even though classification discards all vocabulary logits.
3. **Multi-Question Prefix Recomputation**: Evaluating $Q$ classification questions over a shared context naively recomputes the context $Q$ times unless the engine shares both Attention KV cache and Gated DeltaNet recurrent states via Copy-on-Write (`llama_memory_seq_cp`).

`llama-classify` solves all three directly on top of `llama.cpp` while keeping the classification head (`LCHD v1`) completely decoupled from the quantized GGUF backbone.
