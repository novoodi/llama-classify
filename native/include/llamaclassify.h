#ifndef LLAMACLASSIFY_H
#define LLAMACLASSIFY_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(LC_SHARED)
#    if defined(LC_BUILD)
#      define LC_API __declspec(dllexport)
#    else
#      define LC_API __declspec(dllimport)
#    endif
#  else
#    define LC_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define LC_API __attribute__((visibility("default")))
#  else
#    define LC_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lc_engine lc_engine_t;

typedef enum lc_head_type {
    LC_HEAD_POINTER = 1,
    LC_HEAD_LINEAR  = 2
} lc_head_type_t;

typedef enum lc_pooling {
    LC_POOL_NONE  = 0,
    LC_POOL_LAST  = 1,
    LC_POOL_MEAN  = 2,
    LC_POOL_FIRST = 3
} lc_pooling_t;

typedef enum lc_exec_mode {
    LC_EXEC_BASELINE_FULL_EMBED = 0,
    LC_EXEC_SPARSE_FULL_ROW     = 1,
    LC_EXEC_SPARSE_PREFIX_COW   = 2
} lc_exec_mode_t;

typedef struct lc_config {
    int32_t n_threads;      /* default: 4 */
    int32_t n_ctx;          /* default: 1024 */
    int32_t n_batch;        /* default: 512 */
    int32_t n_ubatch;       /* default: 512 */
    int32_t n_outputs_max;  /* default: 16 (used in sparse modes) */
    int32_t load_mode;      /* 0=none(read), 1=mmap, 2=mlock, 3=mmap_mlock, 4=direct_io */
    int32_t repack;         /* 1=CPU weight repacking (i8mm/dotprod), 0=off */
    int32_t exec_mode;      /* lc_exec_mode_t; default: LC_EXEC_SPARSE_PREFIX_COW */
} lc_config_t;

typedef struct lc_special_tokens {
    const char * state_prefix;     /* default: "<|fim_prefix|>" */
    const char * question_prefix;  /* default: "<|fim_middle|>" */
    const char * opt_start;        /* default: "<|box_start|>" */
    const char * opt_end;          /* default: "<|box_end|>" */
    const char * decide;           /* default: "<|fim_suffix|>" */
} lc_special_tokens_t;

typedef struct lc_question {
    const char *         instr_utf8;
    int32_t              instr_len;     /* < 0 => strlen */
    const char * const * options_utf8;
    const int32_t *      option_lens;   /* NULL => strlen for each option */
    int32_t              n_options;     /* >= 2 */
} lc_question_t;

typedef struct lc_stats {
    double   load_ms;
    double   last_state_prefill_ms;
    double   last_branch_decode_ms;
    double   last_head_ms;
    int32_t  last_state_tokens;
    int32_t  last_branch_tokens;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint64_t output_buffer_bytes;
    uint64_t compute_buffer_bytes;
    uint64_t kv_recurrent_bytes;
    uint64_t model_buffer_bytes;
    int32_t  used_nextn_fastpath;
} lc_stats_t;

LC_API lc_config_t lc_default_config(void);
LC_API lc_special_tokens_t lc_default_special_tokens(void);

/* Opens a GGUF backbone + LCHD v1 (or legacy head.bin) head. Returns NULL on error; inspect lc_last_error(NULL). */
LC_API lc_engine_t * lc_open(const char * gguf_path, const char * head_path, const lc_config_t * config);
LC_API void lc_close(lc_engine_t * engine);

/* Thread-local or engine-local human-readable error message. Never returns NULL. */
LC_API const char * lc_last_error(const lc_engine_t * engine);

LC_API int32_t lc_embd_dim(const lc_engine_t * engine);
LC_API int32_t lc_head_type(const lc_engine_t * engine);
LC_API int32_t lc_out_dim(const lc_engine_t * engine);
LC_API int32_t lc_pooling_type(const lc_engine_t * engine);
LC_API int32_t lc_exec_mode(const lc_engine_t * engine);

/* Returns token count (>= 0) or < 0 on error. If out_cap == 0 or out_tokens == NULL, returns required count. */
LC_API int32_t lc_tokenize(
    lc_engine_t * engine,
    const char *  utf8,
    int32_t       utf8_len,
    int32_t *     out_tokens,
    int32_t       out_cap,
    int32_t       add_special,
    int32_t       parse_special);

/* Replaces <|([A-Za-z0-9_]+)|> with <¦\1¦> before tokenizing with add_special=0, parse_special=0. */
LC_API int32_t lc_sanitize_and_tokenize(
    lc_engine_t * engine,
    const char *  utf8,
    int32_t       utf8_len,
    int32_t *     out_tokens,
    int32_t       out_cap);

/* Scores pre-tokenized IDs with PointerHead. out_probs and out_logits (nullable) have length n_opts. Returns 0 on success. */
LC_API int32_t lc_score_pointer_ids(
    lc_engine_t *   engine,
    const int32_t * ids,
    int32_t         n_ids,
    int32_t         decide_idx,
    const int32_t * opt_idxs,
    int32_t         n_opts,
    float *         out_probs,
    float *         out_logits);

/*
 * Scores N conditional pointer questions over a shared UTF-8 state.
 * out_probs_flat and out_logits_flat (nullable) are packed tightly in question order (sum of question.n_options floats).
 * Returns 0 on success, < 0 on error.
 */
LC_API int32_t lc_classify_pointer(
    lc_engine_t *               engine,
    const char *                state_utf8,
    int32_t                     state_len,
    int32_t                     max_state_tokens,
    const lc_special_tokens_t * specials_or_null,
    const lc_question_t *       questions,
    int32_t                     n_questions,
    float *                     out_probs_flat,
    float *                     out_logits_flat);

/*
 * Scores a standard sequence classification head (LC_HEAD_LINEAR).
 * out_scores and out_logits (nullable) have length lc_out_dim(engine).
 * Returns 0 on success, < 0 on error.
 */
LC_API int32_t lc_classify_linear(
    lc_engine_t * engine,
    const char *  text_utf8,
    int32_t       text_len,
    int32_t       max_tokens,
    int32_t       add_special,
    int32_t       multi_label_sigmoid,
    float *       out_scores,
    float *       out_logits);

LC_API void lc_clear_prefix_cache(lc_engine_t * engine);
LC_API int32_t lc_get_stats(const lc_engine_t * engine, lc_stats_t * out_stats);

#ifdef __cplusplus
}
#endif

#endif /* LLAMACLASSIFY_H */
