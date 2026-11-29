# `LCHD` v1 Binary Head & Manifest Specification

`llama-classify` decouples the quantized GGUF backbone (`*.gguf`) from lightweight, fp32 classification heads (`*.lchd`) and task manifests (`manifest.json`). This allows swapping heads, calibrating temperature, or sharing a single GGUF backbone across multiple tasks without re-quantizing.

---

## 1. `LCHD` v1 Binary Format (`.lchd`)

All multi-byte integers and IEEE-754 floats are **little-endian**.

### 1.1 Header (32 bytes, `struct` format `<4sIIIIiff`)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `char[4]` | `magic` | Must be ASCII `"LCHD"` (`0x4C, 0x43, 0x48, 0x44`) |
| `4` | 4 | `uint32` | `version` | Must be `1` |
| `8` | 4 | `uint32` | `head_type` | `1` = `POINTER`, `2` = `LINEAR` |
| `12` | 4 | `uint32` | `pooling` | `0` = `NONE` (required for `POINTER`), `1` = `LAST`, `2` = `MEAN`, `3` = `FIRST` |
| `16` | 4 | `uint32` | `d_model` | Backbone hidden dimension (`llama_model_n_embd(model) > 0`) |
| `20` | 4 | `uint32` | `d_out` | Projection dim `d_proj` for `POINTER`; `num_classes` for `LINEAR` (`> 0`) |
| `24` | 4 | `float32` | `scale` | Dot-product scale (`1 / sqrt(d_proj)` for `POINTER`; `1.0` for `LINEAR`) |
| `28` | 4 | `float32` | `temperature` | Calibration temperature (`> 0.0`, finite; `1.0` = uncalibrated) |

### 1.2 Payload (`float32`, row-major `<f4`)

#### `head_type == 1` (`POINTER`)
Supports conditional $K$-way decision classification:
$$z_j = \frac{\text{scale}}{T} \, \langle W_k h_{\text{opt}_j} + b_k,\; W_q h_{\text{decide}} + b_q \rangle$$

Payload layout immediately after byte 32:
1. `q_w`: `d_out * d_model` floats (`[d_out, d_model]`)
2. `q_b`: `d_out` floats (`[d_out]`)
3. `k_w`: `d_out * d_model` floats (`[d_out, d_model]`)
4. `k_b`: `d_out` floats (`[d_out]`)

Total file size: `32 + (2 * d_out * d_model + 2 * d_out) * 4` bytes.

#### `head_type == 2` (`LINEAR`)
Supports standard `AutoModelForSequenceClassification` heads:
$$z = \frac{1}{T} (W h_{\text{pooled}} + b)$$

Payload layout immediately after byte 32:
1. `w`: `d_out * d_model` floats (`[d_out, d_model]`)
2. `b`: `d_out` floats (`[d_out]`)

Total file size: `32 + (d_out * d_model + d_out) * 4` bytes.

---

## 2. Legacy `head.bin` Auto-Detection

For backward compatibility with pre-`LCHD` `PointerHead` binaries (e.g., `mindPet` `head.bin`):
- If the first 4 bytes are **not** `"LCHD"`, the loader parses a 16-byte `<iiff` header: `(d_model, d_proj, scale, temperature)`.
- It validates `d_model > 0`, `d_proj > 0`, `temperature > 0`, finite scalars, and exact total byte length:
  `16 + (2 * d_proj * d_model + 2 * d_proj) * 4`.
- If valid, it loads the payload as `head_type = POINTER`, `pooling = NONE`.

---

## 3. `manifest.json` Schema

A companion JSON file describing runtime defaults, special tokens, and task definitions:

```json
{
  "format_version": 1,
  "head_file": "head.lchd",
  "head_type": "pointer",
  "pooling": "none",
  "activation": "softmax",
  "max_state_tokens": 384,
  "special_tokens": {
    "state_prefix": "<|fim_prefix|>",
    "question_prefix": "<|fim_middle|>",
    "opt_start": "<|box_start|>",
    "opt_end": "<|box_end|>",
    "decide": "<|fim_suffix|>"
  },
  "labels": ["Yes", "No"],
  "tasks": {
    "task_id": "Instruction prompt text..."
  }
}
```
