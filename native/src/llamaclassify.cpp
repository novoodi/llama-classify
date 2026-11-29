#include "llamaclassify.h"

#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#  include <android/log.h>
#  define LC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LlamaClassify", __VA_ARGS__)
#else
#  define LC_LOGE(...) std::fprintf(stderr, "[llamaclassify] " __VA_ARGS__)
#endif

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace {

thread_local std::string g_tl_error;
thread_local lc_stats_t * g_loading_stats = nullptr;
std::once_flag g_backend_once;

void set_tl_error(const std::string & msg) {
    g_tl_error = msg;
}

uint64_t parse_mib_bytes(const char * line, const char * anchor) {
    const char * p = std::strstr(line, anchor);
    if (!p) return 0;
    p += std::strlen(anchor);
    while (*p == ' ' || *p == '=') ++p;
    char * end = nullptr;
    double mib = std::strtod(p, &end);
    if (end == p || !std::isfinite(mib) || mib <= 0.0) return 0;
    return static_cast<uint64_t>(mib * 1024.0 * 1024.0);
}

void lc_llama_log_cb(ggml_log_level level, const char * text, void *) {
    if (!text) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        LC_LOGE("%s", text);
    }
    lc_stats_t * stats = g_loading_stats;
    if (!stats) return;

    if (const uint64_t b = parse_mib_bytes(text, "output buffer size")) {
        stats->output_buffer_bytes += b;
    } else if (const uint64_t b = parse_mib_bytes(text, "compute buffer size")) {
        stats->compute_buffer_bytes += b;
    } else if (const uint64_t b = parse_mib_bytes(text, "KV buffer size")) {
        stats->kv_recurrent_bytes += b;
    } else if (const uint64_t b = parse_mib_bytes(text, "recurrent buffer size")) {
        stats->kv_recurrent_bytes += b;
    } else if (std::strstr(text, "load_tensors:") && std::strstr(text, "buffer size")) {
        if (const uint64_t b = parse_mib_bytes(text, "buffer size")) {
            stats->model_buffer_bytes += b;
        }
    } else if (std::strstr(text, "CPU_REPACK") && std::strstr(text, "buffer size")) {
        if (const uint64_t b = parse_mib_bytes(text, "buffer size")) {
            stats->model_buffer_bytes += b;
        }
    }
}

struct HeadWeights {
    lc_head_type_t type = LC_HEAD_POINTER;
    lc_pooling_t   pooling = LC_POOL_NONE;
    int32_t        d_model = 0;
    int32_t        d_out = 0;
    float          scale = 1.0f;
    float          temperature = 1.0f;
    /* POINTER */
    std::vector<float> q_w;
    std::vector<float> q_b;
    std::vector<float> k_w;
    std::vector<float> k_b;
    /* LINEAR */
    std::vector<float> w;
    std::vector<float> b;
};

template <typename T>
T read_le(const uint8_t * p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

bool load_head_file(const char * path, int32_t expected_d_model, HeadWeights & out, std::string & err) {
    if (!path || !*path) {
        err = "head_path is null or empty";
        return false;
    }
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    std::ifstream ifs;
    if (wlen > 0) {
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path, -1, &wpath[0], wlen);
        ifs.open(wpath.c_str(), std::ios::binary | std::ios::ate);
    } else {
        ifs.open(path, std::ios::binary | std::ios::ate);
    }
#else
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
#endif
    if (!ifs) {
        err = std::string("failed to open head file: ") + path;
        return false;
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize < 16) {
        err = "head file too small";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), fsize)) {
        err = "failed to read head file";
        return false;
    }

    if (buf.size() >= 4 && std::memcmp(buf.data(), "LCHD", 4) == 0) {
        if (buf.size() < 32) {
            err = "truncated LCHD header";
            return false;
        }
        const uint32_t version = read_le<uint32_t>(buf.data() + 4);
        const uint32_t htype   = read_le<uint32_t>(buf.data() + 8);
        const uint32_t pool    = read_le<uint32_t>(buf.data() + 12);
        const uint32_t d_model = read_le<uint32_t>(buf.data() + 16);
        const uint32_t d_out   = read_le<uint32_t>(buf.data() + 20);
        const float    scale   = read_le<float>(buf.data() + 24);
        const float    temp    = read_le<float>(buf.data() + 28);

        if (version != 1) {
            err = "unsupported LCHD version: " + std::to_string(version);
            return false;
        }
        if (htype != LC_HEAD_POINTER && htype != LC_HEAD_LINEAR) {
            err = "invalid LCHD head_type: " + std::to_string(htype);
            return false;
        }
        if (pool > LC_POOL_FIRST) {
            err = "invalid LCHD pooling: " + std::to_string(pool);
            return false;
        }
        if (d_model == 0 || d_out == 0 || static_cast<int32_t>(d_model) != expected_d_model) {
            err = "head d_model mismatch: head=" + std::to_string(d_model) + " model=" + std::to_string(expected_d_model);
            return false;
        }
        if (!std::isfinite(scale) || !std::isfinite(temp) || temp <= 0.0f) {
            err = "invalid scale or temperature in LCHD header";
            return false;
        }

        out.type        = static_cast<lc_head_type_t>(htype);
        out.pooling     = static_cast<lc_pooling_t>(pool);
        out.d_model     = static_cast<int32_t>(d_model);
        out.d_out       = static_cast<int32_t>(d_out);
        out.scale       = scale;
        out.temperature = temp;

        const size_t n_mat = static_cast<size_t>(d_out) * static_cast<size_t>(d_model);
        const size_t n_vec = static_cast<size_t>(d_out);

        if (out.type == LC_HEAD_POINTER) {
            const size_t expected_bytes = 32 + (2 * n_mat + 2 * n_vec) * sizeof(float);
            if (buf.size() != expected_bytes) {
                err = "LCHD POINTER payload size mismatch";
                return false;
            }
            const uint8_t * p = buf.data() + 32;
            out.q_w.resize(n_mat); std::memcpy(out.q_w.data(), p, n_mat * sizeof(float)); p += n_mat * sizeof(float);
            out.q_b.resize(n_vec); std::memcpy(out.q_b.data(), p, n_vec * sizeof(float)); p += n_vec * sizeof(float);
            out.k_w.resize(n_mat); std::memcpy(out.k_w.data(), p, n_mat * sizeof(float)); p += n_mat * sizeof(float);
            out.k_b.resize(n_vec); std::memcpy(out.k_b.data(), p, n_vec * sizeof(float));
        } else {
            const size_t expected_bytes = 32 + (n_mat + n_vec) * sizeof(float);
            if (buf.size() != expected_bytes) {
                err = "LCHD LINEAR payload size mismatch";
                return false;
            }
            const uint8_t * p = buf.data() + 32;
            out.w.resize(n_mat); std::memcpy(out.w.data(), p, n_mat * sizeof(float)); p += n_mat * sizeof(float);
            out.b.resize(n_vec); std::memcpy(out.b.data(), p, n_vec * sizeof(float));
        }
        return true;
    }

    /* Legacy head.bin: <iiff (d, dp, scale, temperature) + qW, qb, kW, kb */
    const int32_t d_model = read_le<int32_t>(buf.data() + 0);
    const int32_t d_proj  = read_le<int32_t>(buf.data() + 4);
    const float   scale   = read_le<float>(buf.data() + 8);
    const float   temp    = read_le<float>(buf.data() + 12);

    if (d_model <= 0 || d_proj <= 0 || d_model != expected_d_model) {
        err = "legacy head.bin d_model mismatch or invalid dims";
        return false;
    }
    if (!std::isfinite(scale) || !std::isfinite(temp) || temp <= 0.0f) {
        err = "legacy head.bin invalid scale/temperature";
        return false;
    }
    const size_t n_mat = static_cast<size_t>(d_proj) * static_cast<size_t>(d_model);
    const size_t n_vec = static_cast<size_t>(d_proj);
    const size_t expected_bytes = 16 + (2 * n_mat + 2 * n_vec) * sizeof(float);
    if (buf.size() != expected_bytes) {
        err = "legacy head.bin payload size mismatch";
        return false;
    }
    out.type        = LC_HEAD_POINTER;
    out.pooling     = LC_POOL_NONE;
    out.d_model     = d_model;
    out.d_out       = d_proj;
    out.scale       = scale;
    out.temperature = temp;
    const uint8_t * p = buf.data() + 16;
    out.q_w.resize(n_mat); std::memcpy(out.q_w.data(), p, n_mat * sizeof(float)); p += n_mat * sizeof(float);
    out.q_b.resize(n_vec); std::memcpy(out.q_b.data(), p, n_vec * sizeof(float)); p += n_vec * sizeof(float);
    out.k_w.resize(n_mat); std::memcpy(out.k_w.data(), p, n_mat * sizeof(float)); p += n_mat * sizeof(float);
    out.k_b.resize(n_vec); std::memcpy(out.k_b.data(), p, n_vec * sizeof(float));
    return true;
}

inline bool is_ident_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

/* Mirrors re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", text) on raw UTF-8 bytes. */
std::string sanitize_control_tokens(const char * utf8, size_t len) {
    std::string out;
    out.reserve(len + 8);
    size_t i = 0;
    while (i < len) {
        if (i + 3 < len && utf8[i] == '<' && utf8[i + 1] == '|') {
            size_t j = i + 2;
            while (j < len && is_ident_char(static_cast<unsigned char>(utf8[j]))) {
                ++j;
            }
            if (j > i + 2 && j + 1 < len && utf8[j] == '|' && utf8[j + 1] == '>') {
                out.append("<\xC2\xA6");
                out.append(utf8 + i + 2, j - (i + 2));
                out.append("\xC2\xA6>");
                i = j + 2;
                continue;
            }
        }
        out.push_back(utf8[i++]);
    }
    return out;
}

void affine_row(const std::vector<float> & w, const std::vector<float> & b, const float * x, int32_t d, int32_t dout, float * out) {
    for (int32_t r = 0; r < dout; ++r) {
        const float * wr = w.data() + static_cast<size_t>(r) * static_cast<size_t>(d);
        double acc = static_cast<double>(b[static_cast<size_t>(r)]);
        for (int32_t c = 0; c < d; ++c) {
            acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        }
        out[r] = static_cast<float>(acc);
    }
}

void softmax_inplace(const float * logits, float * probs, int32_t n) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double e = std::exp(static_cast<double>(logits[i] - max_v));
        probs[i] = static_cast<float>(e);
        sum += e;
    }
    const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
    for (int32_t i = 0; i < n; ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) * inv);
    }
}

struct SpecialIds {
    int32_t state_prefix = -1;
    int32_t question_prefix = -1;
    int32_t opt_start = -1;
    int32_t opt_end = -1;
    int32_t decide = -1;
    std::string key;
};

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

struct lc_engine {
    llama_model *        model = nullptr;
    llama_context *      ctx   = nullptr;
    const llama_vocab *  vocab = nullptr;
    lc_config_t          cfg{};
    HeadWeights          head{};
    lc_stats_t           stats{};
    std::string          last_error;
    std::vector<int32_t> cached_state_ids;
    SpecialIds           cached_specials;
    bool                 nextn_fallback = false;

    /* Scratch buffers reused across calls */
    std::vector<float> q_proj;
    std::vector<float> k_proj;
    std::vector<float> logits_buf;
};

namespace {

int32_t resolve_single_special(lc_engine_t * e, const char * tok_str, int32_t & out_id) {
    llama_token tmp[8];
    const int32_t n = llama_tokenize(
        e->vocab, tok_str, static_cast<int32_t>(std::strlen(tok_str)),
        tmp, 8, false, true);
    if (n != 1) {
        e->last_error = std::string("special token did not resolve to single token: ") + tok_str;
        return -1;
    }
    out_id = tmp[0];
    return 0;
}

int32_t resolve_specials(lc_engine_t * e, const lc_special_tokens_t * sp_in, SpecialIds & out) {
    lc_special_tokens_t def = lc_default_special_tokens();
    const lc_special_tokens_t sp = sp_in ? *sp_in : def;
    const char * s0 = sp.state_prefix    ? sp.state_prefix    : def.state_prefix;
    const char * s1 = sp.question_prefix ? sp.question_prefix : def.question_prefix;
    const char * s2 = sp.opt_start       ? sp.opt_start       : def.opt_start;
    const char * s3 = sp.opt_end         ? sp.opt_end         : def.opt_end;
    const char * s4 = sp.decide          ? sp.decide          : def.decide;

    std::string key;
    key.reserve(128);
    key.append(s0).push_back('\x1f');
    key.append(s1).push_back('\x1f');
    key.append(s2).push_back('\x1f');
    key.append(s3).push_back('\x1f');
    key.append(s4);

    if (e->cached_specials.key == key && e->cached_specials.state_prefix >= 0) {
        out = e->cached_specials;
        return 0;
    }
    if (resolve_single_special(e, s0, out.state_prefix) != 0) return -1;
    if (resolve_single_special(e, s1, out.question_prefix) != 0) return -1;
    if (resolve_single_special(e, s2, out.opt_start) != 0) return -1;
    if (resolve_single_special(e, s3, out.opt_end) != 0) return -1;
    if (resolve_single_special(e, s4, out.decide) != 0) return -1;
    out.key = std::move(key);
    e->cached_specials = out;
    return 0;
}

int32_t tokenize_internal(
        lc_engine_t * e,
        const char *  utf8,
        int32_t       len,
        bool          add_special,
        bool          parse_special,
        std::vector<int32_t> & out) {
    if (len < 0) len = static_cast<int32_t>(std::strlen(utf8));
    if (len == 0) {
        out.clear();
        return 0;
    }
    out.resize(static_cast<size_t>(len) + 16);
    int32_t n = llama_tokenize(
        e->vocab, utf8, len,
        reinterpret_cast<llama_token *>(out.data()),
        static_cast<int32_t>(out.size()),
        add_special, parse_special);
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(
            e->vocab, utf8, len,
            reinterpret_cast<llama_token *>(out.data()),
            static_cast<int32_t>(out.size()),
            add_special, parse_special);
    }
    if (n < 0) {
        e->last_error = "llama_tokenize failed";
        return -1;
    }
    out.resize(static_cast<size_t>(n));
    return n;
}

/*
 * Decodes `ids` on `seq_id` starting at `pos_offset`.
 * - If `extract_indices` is empty: decodes with 0 requested outputs (prefill-only).
 *   Wait: if llama_decode rejects n_outputs==0 on some model, caller can pass at least 1 index or handle error.
 * - If `extract_indices` is non-empty: uses either BASELINE (cparams.embeddings=true) or SPARSE t_h_nextn
 *   (only last token of batch has batch.logits[i]=1, t_h_nextn produces hidden states for all tokens!).
 */
int32_t decode_and_extract(
        lc_engine_t *              e,
        llama_seq_id               seq_id,
        int32_t                    pos_offset,
        const int32_t *            ids,
        int32_t                    n_ids,
        const std::vector<int32_t> & extract_indices,
        bool                       is_baseline_mode,
        std::vector<float> &       out_vectors) {
    if (n_ids <= 0) {
        e->last_error = "decode_and_extract called with n_ids <= 0";
        return -1;
    }
    if (pos_offset + n_ids > e->cfg.n_ctx) {
        e->last_error = "sequence length exceeds n_ctx (" + std::to_string(pos_offset + n_ids) + " > " + std::to_string(e->cfg.n_ctx) + ")";
        return -2;
    }

    const int32_t d = e->head.d_model;
    const bool want_outputs = !extract_indices.empty();

    if (!want_outputs) {
        /* Prefill-only: chunk by n_batch so long states stay within n_batch. */
        llama_set_embeddings(e->ctx, false);
        llama_set_embeddings_nextn(e->ctx, false, false);
        int32_t done = 0;
        while (done < n_ids) {
            const int32_t chunk = std::min(n_ids - done, e->cfg.n_batch);
            llama_batch batch = llama_batch_init(chunk, 0, 1);
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i]     = ids[done + i];
                batch.pos[i]       = pos_offset + done + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = seq_id;
                batch.logits[i]    = 0;
            }
            batch.n_tokens = chunk;
            const int rc = llama_decode(e->ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                e->last_error = "llama_decode prefill failed with code " + std::to_string(rc);
                return -3;
            }
            done += chunk;
        }
        return 0;
    }

    if (n_ids > e->cfg.n_batch) {
        e->last_error = "readout batch exceeds n_batch (" + std::to_string(n_ids) + " > " + std::to_string(e->cfg.n_batch) + ")";
        return -2;
    }

    const bool use_nextn = !is_baseline_mode && !e->nextn_fallback;
    if (use_nextn) {
        llama_set_embeddings(e->ctx, false);
        llama_set_embeddings_nextn(e->ctx, true, false);
    } else {
        llama_set_embeddings_nextn(e->ctx, false, false);
        llama_set_embeddings(e->ctx, true);
    }

    llama_batch batch = llama_batch_init(n_ids, 0, 1);
    for (int32_t i = 0; i < n_ids; ++i) {
        batch.token[i]     = ids[i];
        batch.pos[i]       = pos_offset + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = 0;
    }
    if (use_nextn) {
        /* Sparse readout: only 1 logit token executes lm_head; t_h_nextn computes output_norm for all batch tokens. */
        batch.logits[n_ids - 1] = 1;
    } else {
        for (int32_t idx : extract_indices) {
            if (idx < 0 || idx >= n_ids) {
                llama_batch_free(batch);
                e->last_error = "extract index out of bounds";
                return -1;
            }
            batch.logits[idx] = 1;
        }
    }
    batch.n_tokens = n_ids;

    const int rc = llama_decode(e->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        e->last_error = "llama_decode readout failed with code " + std::to_string(rc);
        return -3;
    }

    out_vectors.resize(extract_indices.size() * static_cast<size_t>(d));
    for (size_t j = 0; j < extract_indices.size(); ++j) {
        const int32_t idx = extract_indices[j];
        if (idx < 0 || idx >= n_ids) {
            e->last_error = "extract index out of bounds";
            return -1;
        }
        const float * vec = use_nextn
            ? llama_get_embeddings_nextn_ith(e->ctx, idx)
            : llama_get_embeddings_ith(e->ctx, idx);

        if (!vec && use_nextn) {
            /* Model architecture does not populate t_h_nextn; fall back once and re-run cleanly. */
            e->nextn_fallback = true;
            e->stats.used_nextn_fastpath = 0;
            llama_memory_seq_rm(llama_get_memory(e->ctx), seq_id, pos_offset, -1);
            return decode_and_extract(e, seq_id, pos_offset, ids, n_ids, extract_indices, is_baseline_mode, out_vectors);
        }
        if (!vec) {
            e->last_error = "llama_get_embeddings returned null";
            return -4;
        }
        std::memcpy(out_vectors.data() + j * static_cast<size_t>(d), vec, static_cast<size_t>(d) * sizeof(float));
    }

    if (use_nextn) {
        e->stats.used_nextn_fastpath = 1;
    }
    return 0;
}

int32_t eval_pointer_head(
        lc_engine_t *        e,
        const float *        vecs,       /* [1 + n_opts, d_model]: row 0 = decide, rows 1..n_opts = options */
        int32_t              n_opts,
        float *              out_probs,
        float *              out_logits) {
    const int32_t d  = e->head.d_model;
    const int32_t dp = e->head.d_out;
    e->q_proj.resize(static_cast<size_t>(dp));
    e->k_proj.resize(static_cast<size_t>(dp));
    e->logits_buf.resize(static_cast<size_t>(n_opts));

    affine_row(e->head.q_w, e->head.q_b, vecs, d, dp, e->q_proj.data());
    const float factor = e->head.scale / e->head.temperature;

    for (int32_t j = 0; j < n_opts; ++j) {
        const float * opt_vec = vecs + static_cast<size_t>(j + 1) * static_cast<size_t>(d);
        affine_row(e->head.k_w, e->head.k_b, opt_vec, d, dp, e->k_proj.data());
        double dot = 0.0;
        for (int32_t i = 0; i < dp; ++i) {
            dot += static_cast<double>(e->k_proj[static_cast<size_t>(i)]) *
                   static_cast<double>(e->q_proj[static_cast<size_t>(i)]);
        }
        e->logits_buf[static_cast<size_t>(j)] = static_cast<float>(dot * static_cast<double>(factor));
    }

    if (out_logits) {
        std::memcpy(out_logits, e->logits_buf.data(), static_cast<size_t>(n_opts) * sizeof(float));
    }
    softmax_inplace(e->logits_buf.data(), out_probs, n_opts);
    return 0;
}

int32_t ensure_state_prefilled(lc_engine_t * e, const std::vector<int32_t> & state_ids, double & prefill_ms) {
    if (e->cached_state_ids == state_ids && !state_ids.empty()) {
        e->stats.prefix_cache_hits++;
        prefill_ms = 0.0;
        return 0;
    }

    const double t0 = now_ms();
    e->stats.prefix_cache_misses++;
    e->cached_state_ids.clear();

    llama_memory_clear(llama_get_memory(e->ctx), false);
    std::vector<float> dummy;
    const std::vector<int32_t> empty_extract;
    const int32_t rc = decode_and_extract(
        e, /*seq_id=*/0, /*pos_offset=*/0,
        state_ids.data(), static_cast<int32_t>(state_ids.size()),
        empty_extract, /*is_baseline=*/false, dummy);
    prefill_ms = now_ms() - t0;
    if (rc != 0) {
        return rc;
    }
    e->cached_state_ids = state_ids;
    return 0;
}

}  // namespace

extern "C" {

lc_config_t lc_default_config(void) {
    lc_config_t cfg{};
    cfg.n_threads     = 4;
    cfg.n_ctx         = 1024;
    cfg.n_batch       = 512;
    cfg.n_ubatch      = 512;
    cfg.n_outputs_max = 16;
    cfg.load_mode     = 0;
    cfg.repack        = 1;
    cfg.exec_mode     = LC_EXEC_SPARSE_PREFIX_COW;
    return cfg;
}

lc_special_tokens_t lc_default_special_tokens(void) {
    lc_special_tokens_t sp{};
    sp.state_prefix    = "<|fim_prefix|>";
    sp.question_prefix = "<|fim_middle|>";
    sp.opt_start       = "<|box_start|>";
    sp.opt_end         = "<|box_end|>";
    sp.decide          = "<|fim_suffix|>";
    return sp;
}

lc_engine_t * lc_open(const char * gguf_path, const char * head_path, const lc_config_t * config) {
    if (!gguf_path || !*gguf_path) {
        set_tl_error("gguf_path is null or empty");
        return nullptr;
    }

    std::call_once(g_backend_once, []() {
        llama_log_set(lc_llama_log_cb, nullptr);
        llama_backend_init();
    });

    lc_config_t cfg = config ? *config : lc_default_config();
    if (cfg.n_threads <= 0) cfg.n_threads = 4;
    if (cfg.n_ctx <= 0) cfg.n_ctx = 1024;
    if (cfg.n_batch <= 0) cfg.n_batch = std::min(512, cfg.n_ctx);
    if (cfg.n_ubatch <= 0) cfg.n_ubatch = cfg.n_batch;
    if (cfg.n_outputs_max <= 0) cfg.n_outputs_max = 16;

    const double t0 = now_ms();
    lc_stats_t load_stats{};
    g_loading_stats = &load_stats;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.load_mode       = static_cast<llama_load_mode>(cfg.load_mode);
    mp.use_extra_bufts = (cfg.repack != 0);

    llama_model * model = llama_model_load_from_file(gguf_path, mp);
    if (!model) {
        g_loading_stats = nullptr;
        set_tl_error(std::string("llama_model_load_from_file failed for: ") + gguf_path);
        return nullptr;
    }

    const int32_t d_model = llama_model_n_embd(model);
    HeadWeights hw;
    std::string head_err;
    if (!load_head_file(head_path, d_model, hw, head_err)) {
        g_loading_stats = nullptr;
        llama_model_free(model);
        set_tl_error(head_err);
        return nullptr;
    }

    llama_context_params cp = llama_context_default_params();
    const bool is_baseline = (cfg.exec_mode == LC_EXEC_BASELINE_FULL_EMBED);
    const bool is_cow      = (cfg.exec_mode == LC_EXEC_SPARSE_PREFIX_COW);

    cp.n_ctx           = static_cast<uint32_t>(cfg.n_ctx);
    cp.n_batch         = static_cast<uint32_t>(cfg.n_batch);
    cp.n_ubatch        = static_cast<uint32_t>(cfg.n_ubatch);
    cp.n_seq_max       = is_cow ? 2u : 1u;
    cp.kv_unified      = is_cow;
    cp.swa_full        = is_cow;
    cp.n_threads       = cfg.n_threads;
    cp.n_threads_batch = cfg.n_threads;
    cp.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    cp.embeddings      = is_baseline;
    if (!is_baseline) {
        cp.n_outputs_max         = static_cast<uint32_t>(cfg.n_outputs_max);
        cp.n_outputs_max_per_seq = static_cast<uint32_t>(cfg.n_outputs_max);
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    g_loading_stats = nullptr;

    if (!ctx) {
        llama_model_free(model);
        set_tl_error("llama_init_from_model failed");
        return nullptr;
    }

    load_stats.load_ms = now_ms() - t0;
    load_stats.used_nextn_fastpath = is_baseline ? 0 : 1;

    auto * engine = new lc_engine();
    engine->model  = model;
    engine->ctx    = ctx;
    engine->vocab  = llama_model_get_vocab(model);
    engine->cfg    = cfg;
    engine->head   = std::move(hw);
    engine->stats  = load_stats;

    set_tl_error("");
    return engine;
}

void lc_close(lc_engine_t * engine) {
    if (!engine) return;
    if (engine->ctx) llama_free(engine->ctx);
    if (engine->model) llama_model_free(engine->model);
    delete engine;
}

const char * lc_last_error(const lc_engine_t * engine) {
    if (engine && !engine->last_error.empty()) {
        return engine->last_error.c_str();
    }
    return g_tl_error.c_str();
}

int32_t lc_embd_dim(const lc_engine_t * engine) { return engine ? engine->head.d_model : -1; }
int32_t lc_head_type(const lc_engine_t * engine) { return engine ? static_cast<int32_t>(engine->head.type) : -1; }
int32_t lc_out_dim(const lc_engine_t * engine) { return engine ? engine->head.d_out : -1; }
int32_t lc_pooling_type(const lc_engine_t * engine) { return engine ? static_cast<int32_t>(engine->head.pooling) : -1; }
int32_t lc_exec_mode(const lc_engine_t * engine) { return engine ? engine->cfg.exec_mode : -1; }

int32_t lc_tokenize(
        lc_engine_t * engine,
        const char *  utf8,
        int32_t       utf8_len,
        int32_t *     out_tokens,
        int32_t       out_cap,
        int32_t       add_special,
        int32_t       parse_special) {
    if (!engine || !utf8) {
        if (engine) engine->last_error = "null argument to lc_tokenize";
        return -1;
    }
    if (utf8_len < 0) utf8_len = static_cast<int32_t>(std::strlen(utf8));
    if (utf8_len == 0 && !add_special) return 0;

    std::vector<int32_t> tmp;
    const int32_t n = tokenize_internal(engine, utf8, utf8_len, add_special != 0, parse_special != 0, tmp);
    if (n < 0) return -1;

    if (out_tokens && out_cap > 0) {
        const int32_t copy_n = std::min(n, out_cap);
        std::memcpy(out_tokens, tmp.data(), static_cast<size_t>(copy_n) * sizeof(int32_t));
    }
    return n;
}

int32_t lc_sanitize_and_tokenize(
        lc_engine_t * engine,
        const char *  utf8,
        int32_t       utf8_len,
        int32_t *     out_tokens,
        int32_t       out_cap) {
    if (!engine || !utf8) {
        if (engine) engine->last_error = "null argument to lc_sanitize_and_tokenize";
        return -1;
    }
    if (utf8_len < 0) utf8_len = static_cast<int32_t>(std::strlen(utf8));
    const std::string sanitized = sanitize_control_tokens(utf8, static_cast<size_t>(utf8_len));
    return lc_tokenize(
        engine, sanitized.data(), static_cast<int32_t>(sanitized.size()),
        out_tokens, out_cap, /*add_special=*/0, /*parse_special=*/0);
}

int32_t lc_score_pointer_ids(
        lc_engine_t *   engine,
        const int32_t * ids,
        int32_t         n_ids,
        int32_t         decide_idx,
        const int32_t * opt_idxs,
        int32_t         n_opts,
        float *         out_probs,
        float *         out_logits) {
    if (!engine || !ids || !opt_idxs || !out_probs || n_ids <= 0 || n_opts <= 0) {
        if (engine) engine->last_error = "invalid argument to lc_score_pointer_ids";
        return -1;
    }
    if (engine->head.type != LC_HEAD_POINTER) {
        engine->last_error = "lc_score_pointer_ids requires LC_HEAD_POINTER";
        return -1;
    }
    if (decide_idx < 0 || decide_idx >= n_ids) {
        engine->last_error = "decide_idx out of bounds";
        return -1;
    }
    for (int32_t j = 0; j < n_opts; ++j) {
        if (opt_idxs[j] < 0 || opt_idxs[j] >= n_ids) {
            engine->last_error = "opt_idx out of bounds";
            return -1;
        }
    }

    const bool is_baseline = (engine->cfg.exec_mode == LC_EXEC_BASELINE_FULL_EMBED);
    const bool is_cow      = (engine->cfg.exec_mode == LC_EXEC_SPARSE_PREFIX_COW);

    std::vector<float> vecs;
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;

    if (is_cow) {
        SpecialIds sp;
        int32_t split_idx = -1;
        if (resolve_specials(engine, nullptr, sp) == 0) {
            for (int32_t i = 1; i < n_ids; ++i) {
                if (ids[i] == sp.question_prefix) {
                    split_idx = i;
                    break;
                }
            }
        }

        if (split_idx > 0 && decide_idx >= split_idx) {
            bool all_opts_in_branch = true;
            for (int32_t j = 0; j < n_opts; ++j) {
                if (opt_idxs[j] < split_idx) {
                    all_opts_in_branch = false;
                    break;
                }
            }
            if (all_opts_in_branch) {
                std::vector<int32_t> state_ids(ids, ids + split_idx);
                if (ensure_state_prefilled(engine, state_ids, prefill_ms) != 0) {
                    return -3;
                }
                const int32_t n_branch = n_ids - split_idx;
                std::vector<int32_t> extract;
                extract.reserve(static_cast<size_t>(1 + n_opts));
                extract.push_back(decide_idx - split_idx);
                for (int32_t j = 0; j < n_opts; ++j) {
                    extract.push_back(opt_idxs[j] - split_idx);
                }

                const double td0 = now_ms();
                llama_memory_t mem = llama_get_memory(engine->ctx);
                llama_memory_seq_rm(mem, 1, 0, -1);
                llama_memory_seq_cp(mem, 0, 1, 0, split_idx);
                const int32_t rc = decode_and_extract(
                    engine, /*seq_id=*/1, /*pos_offset=*/split_idx,
                    ids + split_idx, n_branch, extract, /*is_baseline=*/false, vecs);
                decode_ms = now_ms() - td0;
                if (rc != 0) return rc;

                engine->stats.last_state_tokens     = split_idx;
                engine->stats.last_branch_tokens    = n_branch;
                engine->stats.last_state_prefill_ms = prefill_ms;
                engine->stats.last_branch_decode_ms = decode_ms;

                const double th0 = now_ms();
                eval_pointer_head(engine, vecs.data(), n_opts, out_probs, out_logits);
                engine->stats.last_head_ms = now_ms() - th0;
                return 0;
            }
        }
    }

    /* Full row path (BASELINE_FULL_EMBED, SPARSE_FULL_ROW, or CoW fallback when no delimiter is present) */
    std::vector<int32_t> extract;
    extract.reserve(static_cast<size_t>(1 + n_opts));
    extract.push_back(decide_idx);
    for (int32_t j = 0; j < n_opts; ++j) {
        extract.push_back(opt_idxs[j]);
    }

    const double td0 = now_ms();
    engine->cached_state_ids.clear();
    llama_memory_clear(llama_get_memory(engine->ctx), false);
    const int32_t rc = decode_and_extract(
        engine, /*seq_id=*/0, /*pos_offset=*/0,
        ids, n_ids, extract, is_baseline, vecs);
    decode_ms = now_ms() - td0;
    if (rc != 0) return rc;

    engine->stats.last_state_tokens     = n_ids;
    engine->stats.last_branch_tokens    = 0;
    engine->stats.last_state_prefill_ms = 0.0;
    engine->stats.last_branch_decode_ms = decode_ms;

    const double th0 = now_ms();
    eval_pointer_head(engine, vecs.data(), n_opts, out_probs, out_logits);
    engine->stats.last_head_ms = now_ms() - th0;
    return 0;
}

int32_t lc_classify_pointer(
        lc_engine_t *               engine,
        const char *                state_utf8,
        int32_t                     state_len,
        int32_t                     max_state_tokens,
        const lc_special_tokens_t * specials_or_null,
        const lc_question_t *       questions,
        int32_t                     n_questions,
        float *                     out_probs_flat,
        float *                     out_logits_flat) {
    if (!engine || !state_utf8 || !questions || !out_probs_flat || n_questions <= 0) {
        if (engine) engine->last_error = "invalid argument to lc_classify_pointer";
        return -1;
    }
    if (engine->head.type != LC_HEAD_POINTER) {
        engine->last_error = "lc_classify_pointer requires LC_HEAD_POINTER";
        return -1;
    }
    if (max_state_tokens <= 1) max_state_tokens = 384;

    SpecialIds sp;
    if (resolve_specials(engine, specials_or_null, sp) != 0) return -1;

    if (state_len < 0) state_len = static_cast<int32_t>(std::strlen(state_utf8));
    const std::string sanitized_state = sanitize_control_tokens(state_utf8, static_cast<size_t>(state_len));
    std::vector<int32_t> state_body;
    if (tokenize_internal(engine, sanitized_state.data(), static_cast<int32_t>(sanitized_state.size()), false, false, state_body) < 0) {
        return -1;
    }
    if (static_cast<int32_t>(state_body.size()) > max_state_tokens - 1) {
        state_body.resize(static_cast<size_t>(max_state_tokens - 1));
    }

    std::vector<int32_t> state_ids;
    state_ids.reserve(1 + state_body.size());
    state_ids.push_back(sp.state_prefix);
    state_ids.insert(state_ids.end(), state_body.begin(), state_body.end());
    const int32_t Ls = static_cast<int32_t>(state_ids.size());

    struct BuiltBranch {
        std::vector<int32_t> ids;
        std::vector<int32_t> opt_ends;
        int32_t decide_off = -1;
        int32_t n_opts = 0;
    };
    std::vector<BuiltBranch> branches(static_cast<size_t>(n_questions));
    std::vector<int32_t> tmp_toks;

    for (int32_t q = 0; q < n_questions; ++q) {
        const lc_question_t & qin = questions[q];
        if (!qin.instr_utf8 || !qin.options_utf8 || qin.n_options < 2) {
            engine->last_error = "invalid question descriptor";
            return -1;
        }
        BuiltBranch & br = branches[static_cast<size_t>(q)];
        br.n_opts = qin.n_options;
        br.ids.push_back(sp.question_prefix);

        const int32_t ilen = qin.instr_len < 0 ? static_cast<int32_t>(std::strlen(qin.instr_utf8)) : qin.instr_len;
        const std::string sinstr = sanitize_control_tokens(qin.instr_utf8, static_cast<size_t>(ilen));
        if (tokenize_internal(engine, sinstr.data(), static_cast<int32_t>(sinstr.size()), false, false, tmp_toks) < 0) {
            return -1;
        }
        br.ids.insert(br.ids.end(), tmp_toks.begin(), tmp_toks.end());

        br.opt_ends.reserve(static_cast<size_t>(qin.n_options));
        for (int32_t j = 0; j < qin.n_options; ++j) {
            const char * opt_s = qin.options_utf8[j];
            if (!opt_s) {
                engine->last_error = "null option string";
                return -1;
            }
            const int32_t olen = qin.option_lens ? qin.option_lens[j] : static_cast<int32_t>(std::strlen(opt_s));
            const std::string sopt = sanitize_control_tokens(opt_s, static_cast<size_t>(olen));
            if (tokenize_internal(engine, sopt.data(), static_cast<int32_t>(sopt.size()), false, false, tmp_toks) < 0) {
                return -1;
            }
            br.ids.push_back(sp.opt_start);
            br.ids.insert(br.ids.end(), tmp_toks.begin(), tmp_toks.end());
            br.ids.push_back(sp.opt_end);
            br.opt_ends.push_back(static_cast<int32_t>(br.ids.size()) - 1);
        }
        br.ids.push_back(sp.decide);
        br.decide_off = static_cast<int32_t>(br.ids.size()) - 1;
    }

    const bool is_baseline = (engine->cfg.exec_mode == LC_EXEC_BASELINE_FULL_EMBED);
    const bool is_cow      = (engine->cfg.exec_mode == LC_EXEC_SPARSE_PREFIX_COW);

    double prefill_ms = 0.0;
    if (is_cow) {
        if (ensure_state_prefilled(engine, state_ids, prefill_ms) != 0) {
            return -3;
        }
    }

    double total_branch_ms = 0.0;
    double total_head_ms   = 0.0;
    int32_t total_branch_toks = 0;
    size_t out_offset = 0;
    std::vector<float> vecs;
    std::vector<int32_t> full_row;
    std::vector<int32_t> extract;

    for (int32_t q = 0; q < n_questions; ++q) {
        const BuiltBranch & br = branches[static_cast<size_t>(q)];
        const int32_t Lb = static_cast<int32_t>(br.ids.size());
        total_branch_toks += Lb;

        extract.clear();
        extract.reserve(static_cast<size_t>(1 + br.n_opts));

        const double td0 = now_ms();
        int32_t rc = 0;
        if (is_cow) {
            extract.push_back(br.decide_off);
            for (int32_t off : br.opt_ends) extract.push_back(off);
            llama_memory_t mem = llama_get_memory(engine->ctx);
            llama_memory_seq_rm(mem, 1, 0, -1);
            llama_memory_seq_cp(mem, 0, 1, 0, Ls);
            rc = decode_and_extract(engine, /*seq_id=*/1, /*pos_offset=*/Ls, br.ids.data(), Lb, extract, false, vecs);
        } else {
            full_row.clear();
            full_row.reserve(static_cast<size_t>(Ls + Lb));
            full_row.insert(full_row.end(), state_ids.begin(), state_ids.end());
            full_row.insert(full_row.end(), br.ids.begin(), br.ids.end());
            extract.push_back(Ls + br.decide_off);
            for (int32_t off : br.opt_ends) extract.push_back(Ls + off);

            engine->cached_state_ids.clear();
            llama_memory_clear(llama_get_memory(engine->ctx), false);
            rc = decode_and_extract(
                engine, /*seq_id=*/0, /*pos_offset=*/0,
                full_row.data(), Ls + Lb, extract, is_baseline, vecs);
        }
        total_branch_ms += now_ms() - td0;
        if (rc != 0) return rc;

        const double th0 = now_ms();
        eval_pointer_head(
            engine, vecs.data(), br.n_opts,
            out_probs_flat + out_offset,
            out_logits_flat ? (out_logits_flat + out_offset) : nullptr);
        total_head_ms += now_ms() - th0;
        out_offset += static_cast<size_t>(br.n_opts);
    }

    engine->stats.last_state_tokens     = Ls;
    engine->stats.last_branch_tokens    = total_branch_toks;
    engine->stats.last_state_prefill_ms = prefill_ms;
    engine->stats.last_branch_decode_ms = total_branch_ms;
    engine->stats.last_head_ms          = total_head_ms;
    return 0;
}

int32_t lc_classify_linear(
        lc_engine_t * engine,
        const char *  text_utf8,
        int32_t       text_len,
        int32_t       max_tokens,
        int32_t       add_special,
        int32_t       multi_label_sigmoid,
        float *       out_scores,
        float *       out_logits) {
    if (!engine || !text_utf8 || !out_scores) {
        if (engine) engine->last_error = "invalid argument to lc_classify_linear";
        return -1;
    }
    if (engine->head.type != LC_HEAD_LINEAR) {
        engine->last_error = "lc_classify_linear requires LC_HEAD_LINEAR";
        return -1;
    }
    if (text_len < 0) text_len = static_cast<int32_t>(std::strlen(text_utf8));
    if (max_tokens <= 0) max_tokens = engine->cfg.n_batch;
    max_tokens = std::min(max_tokens, engine->cfg.n_batch);

    std::vector<int32_t> ids;
    if (tokenize_internal(engine, text_utf8, text_len, add_special != 0, false, ids) < 0) {
        return -1;
    }
    if (ids.empty()) {
        engine->last_error = "input text produced 0 tokens";
        return -1;
    }
    if (static_cast<int32_t>(ids.size()) > max_tokens) {
        ids.resize(static_cast<size_t>(max_tokens));
    }

    const int32_t n = static_cast<int32_t>(ids.size());
    std::vector<int32_t> extract;
    if (engine->head.pooling == LC_POOL_FIRST) {
        extract.push_back(0);
    } else if (engine->head.pooling == LC_POOL_MEAN) {
        extract.resize(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) extract[static_cast<size_t>(i)] = i;
    } else {
        /* LC_POOL_LAST or default */
        extract.push_back(n - 1);
    }

    const bool is_baseline = (engine->cfg.exec_mode == LC_EXEC_BASELINE_FULL_EMBED);
    engine->cached_state_ids.clear();
    llama_memory_clear(llama_get_memory(engine->ctx), false);

    std::vector<float> vecs;
    const double td0 = now_ms();
    const int32_t rc = decode_and_extract(engine, 0, 0, ids.data(), n, extract, is_baseline, vecs);
    const double decode_ms = now_ms() - td0;
    if (rc != 0) return rc;

    const int32_t d = engine->head.d_model;
    std::vector<float> pooled(static_cast<size_t>(d), 0.0f);
    if (extract.size() == 1) {
        std::memcpy(pooled.data(), vecs.data(), static_cast<size_t>(d) * sizeof(float));
    } else {
        const double inv_n = 1.0 / static_cast<double>(extract.size());
        for (size_t r = 0; r < extract.size(); ++r) {
            const float * row = vecs.data() + r * static_cast<size_t>(d);
            for (int32_t c = 0; c < d; ++c) {
                pooled[static_cast<size_t>(c)] += row[c];
            }
        }
        for (int32_t c = 0; c < d; ++c) {
            pooled[static_cast<size_t>(c)] = static_cast<float>(static_cast<double>(pooled[static_cast<size_t>(c)]) * inv_n);
        }
    }

    const double th0 = now_ms();
    const int32_t nc = engine->head.d_out;
    engine->logits_buf.resize(static_cast<size_t>(nc));
    affine_row(engine->head.w, engine->head.b, pooled.data(), d, nc, engine->logits_buf.data());
    const float inv_t = 1.0f / engine->head.temperature;
    for (int32_t c = 0; c < nc; ++c) {
        engine->logits_buf[static_cast<size_t>(c)] *= inv_t;
    }
    if (out_logits) {
        std::memcpy(out_logits, engine->logits_buf.data(), static_cast<size_t>(nc) * sizeof(float));
    }
    if (multi_label_sigmoid) {
        for (int32_t c = 0; c < nc; ++c) {
            out_scores[c] = 1.0f / (1.0f + std::exp(-engine->logits_buf[static_cast<size_t>(c)]));
        }
    } else {
        softmax_inplace(engine->logits_buf.data(), out_scores, nc);
    }
    const double head_ms = now_ms() - th0;

    engine->stats.last_state_tokens     = n;
    engine->stats.last_branch_tokens    = 0;
    engine->stats.last_state_prefill_ms = 0.0;
    engine->stats.last_branch_decode_ms = decode_ms;
    engine->stats.last_head_ms          = head_ms;
    return 0;
}

void lc_clear_prefix_cache(lc_engine_t * engine) {
    if (!engine) return;
    engine->cached_state_ids.clear();
    if (engine->ctx) {
        llama_memory_clear(llama_get_memory(engine->ctx), false);
    }
}

int32_t lc_get_stats(const lc_engine_t * engine, lc_stats_t * out_stats) {
    if (!engine || !out_stats) return -1;
    *out_stats = engine->stats;
    return 0;
}

}  // extern "C"
