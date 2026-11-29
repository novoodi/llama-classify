#include "llamaclassify.h"

#include <jni.h>
#include <string>
#include <vector>

namespace {

lc_engine_t * as_engine(jlong handle) {
    return reinterpret_cast<lc_engine_t *>(handle);
}

void throw_illegal_state(JNIEnv * env, const char * msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) {
        env->ThrowNew(cls, msg ? msg : "llamaclassify error");
    }
}

std::string jbytes_to_string(JNIEnv * env, jbyteArray arr) {
    if (!arr) return {};
    const jsize len = env->GetArrayLength(arr);
    if (len <= 0) return {};
    std::string s(static_cast<size_t>(len), '\0');
    env->GetByteArrayRegion(arr, 0, len, reinterpret_cast<jbyte *>(&s[0]));
    return s;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_open(
        JNIEnv * env, jclass,
        jstring jgguf, jstring jhead,
        jint n_threads, jint n_ctx, jint n_batch, jint n_ubatch, jint n_outputs_max,
        jint load_mode, jboolean repack, jint exec_mode) {
    if (!jgguf || !jhead) {
        throw_illegal_state(env, "ggufPath and headPath must not be null");
        return 0;
    }
    const char * gguf = env->GetStringUTFChars(jgguf, nullptr);
    const char * head = env->GetStringUTFChars(jhead, nullptr);

    lc_config_t cfg = lc_default_config();
    cfg.n_threads     = n_threads;
    cfg.n_ctx         = n_ctx;
    cfg.n_batch       = n_batch;
    cfg.n_ubatch      = n_ubatch;
    cfg.n_outputs_max = n_outputs_max;
    cfg.load_mode     = load_mode;
    cfg.repack        = repack ? 1 : 0;
    cfg.exec_mode     = exec_mode;

    lc_engine_t * e = lc_open(gguf, head, &cfg);
    env->ReleaseStringUTFChars(jgguf, gguf);
    env->ReleaseStringUTFChars(jhead, head);
    if (!e) {
        throw_illegal_state(env, lc_last_error(nullptr));
        return 0;
    }
    return reinterpret_cast<jlong>(e);
}

JNIEXPORT void JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_close(JNIEnv *, jclass, jlong handle) {
    lc_close(as_engine(handle));
}

JNIEXPORT jstring JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_lastError(JNIEnv * env, jclass, jlong handle) {
    return env->NewStringUTF(lc_last_error(as_engine(handle)));
}

JNIEXPORT jint JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_embdDim(JNIEnv *, jclass, jlong handle) {
    return lc_embd_dim(as_engine(handle));
}

JNIEXPORT jint JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_headType(JNIEnv *, jclass, jlong handle) {
    return lc_head_type(as_engine(handle));
}

JNIEXPORT jint JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_outDim(JNIEnv *, jclass, jlong handle) {
    return lc_out_dim(as_engine(handle));
}

JNIEXPORT jint JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_poolingType(JNIEnv *, jclass, jlong handle) {
    return lc_pooling_type(as_engine(handle));
}

JNIEXPORT jint JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_execMode(JNIEnv *, jclass, jlong handle) {
    return lc_exec_mode(as_engine(handle));
}

JNIEXPORT jintArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_tokenize(
        JNIEnv * env, jclass, jlong handle, jbyteArray jutf8, jboolean add_special, jboolean parse_special) {
    lc_engine_t * e = as_engine(handle);
    if (!e || !jutf8) {
        throw_illegal_state(env, "invalid handle or utf8 array");
        return nullptr;
    }
    const std::string s = jbytes_to_string(env, jutf8);
    const int32_t need = lc_tokenize(e, s.data(), static_cast<int32_t>(s.size()), nullptr, 0, add_special ? 1 : 0, parse_special ? 1 : 0);
    if (need < 0) {
        throw_illegal_state(env, lc_last_error(e));
        return nullptr;
    }
    std::vector<int32_t> toks(static_cast<size_t>(need));
    if (need > 0) {
        const int32_t got = lc_tokenize(e, s.data(), static_cast<int32_t>(s.size()), toks.data(), need, add_special ? 1 : 0, parse_special ? 1 : 0);
        if (got < 0) {
            throw_illegal_state(env, lc_last_error(e));
            return nullptr;
        }
    }
    jintArray out = env->NewIntArray(need);
    if (need > 0) {
        env->SetIntArrayRegion(out, 0, need, reinterpret_cast<const jint *>(toks.data()));
    }
    return out;
}

JNIEXPORT jintArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_sanitizeAndTokenize(
        JNIEnv * env, jclass, jlong handle, jbyteArray jutf8) {
    lc_engine_t * e = as_engine(handle);
    if (!e || !jutf8) {
        throw_illegal_state(env, "invalid handle or utf8 array");
        return nullptr;
    }
    const std::string s = jbytes_to_string(env, jutf8);
    const int32_t need = lc_sanitize_and_tokenize(e, s.data(), static_cast<int32_t>(s.size()), nullptr, 0);
    if (need < 0) {
        throw_illegal_state(env, lc_last_error(e));
        return nullptr;
    }
    std::vector<int32_t> toks(static_cast<size_t>(need));
    if (need > 0) {
        const int32_t got = lc_sanitize_and_tokenize(e, s.data(), static_cast<int32_t>(s.size()), toks.data(), need);
        if (got < 0) {
            throw_illegal_state(env, lc_last_error(e));
            return nullptr;
        }
    }
    jintArray out = env->NewIntArray(need);
    if (need > 0) {
        env->SetIntArrayRegion(out, 0, need, reinterpret_cast<const jint *>(toks.data()));
    }
    return out;
}

JNIEXPORT jfloatArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_scorePointerIds(
        JNIEnv * env, jclass, jlong handle, jintArray jids, jint decide_idx, jintArray jopts) {
    lc_engine_t * e = as_engine(handle);
    if (!e || !jids || !jopts) {
        throw_illegal_state(env, "invalid argument to scorePointerIds");
        return nullptr;
    }
    const jsize n_ids  = env->GetArrayLength(jids);
    const jsize n_opts = env->GetArrayLength(jopts);
    std::vector<int32_t> ids(static_cast<size_t>(n_ids));
    std::vector<int32_t> opts(static_cast<size_t>(n_opts));
    env->GetIntArrayRegion(jids, 0, n_ids, reinterpret_cast<jint *>(ids.data()));
    env->GetIntArrayRegion(jopts, 0, n_opts, reinterpret_cast<jint *>(opts.data()));

    std::vector<float> probs(static_cast<size_t>(n_opts));
    const int32_t rc = lc_score_pointer_ids(
        e, ids.data(), n_ids, decide_idx, opts.data(), n_opts, probs.data(), nullptr);
    if (rc != 0) {
        throw_illegal_state(env, lc_last_error(e));
        return nullptr;
    }
    jfloatArray out = env->NewFloatArray(n_opts);
    env->SetFloatArrayRegion(out, 0, n_opts, probs.data());
    return out;
}

JNIEXPORT jfloatArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_classifyPointer(
        JNIEnv * env, jclass, jlong handle,
        jbyteArray jstate, jint max_state_tokens,
        jobjectArray jinstrs, jobjectArray joptions_per_q) {
    lc_engine_t * e = as_engine(handle);
    if (!e || !jstate || !jinstrs || !joptions_per_q) {
        throw_illegal_state(env, "invalid argument to classifyPointer");
        return nullptr;
    }
    const std::string state = jbytes_to_string(env, jstate);
    const jsize n_q = env->GetArrayLength(jinstrs);
    if (n_q != env->GetArrayLength(joptions_per_q) || n_q <= 0) {
        throw_illegal_state(env, "question arrays length mismatch or empty");
        return nullptr;
    }

    std::vector<std::string> instr_strs(static_cast<size_t>(n_q));
    std::vector<std::vector<std::string>> opt_strs(static_cast<size_t>(n_q));
    std::vector<std::vector<const char *>> opt_ptrs(static_cast<size_t>(n_q));
    std::vector<std::vector<int32_t>> opt_lens(static_cast<size_t>(n_q));
    std::vector<lc_question_t> qs(static_cast<size_t>(n_q));
    int32_t total_probs = 0;

    for (jsize q = 0; q < n_q; ++q) {
        auto j_instr = static_cast<jbyteArray>(env->GetObjectArrayElement(jinstrs, q));
        auto j_opts  = static_cast<jobjectArray>(env->GetObjectArrayElement(joptions_per_q, q));
        instr_strs[static_cast<size_t>(q)] = jbytes_to_string(env, j_instr);
        env->DeleteLocalRef(j_instr);

        const jsize n_opts = env->GetArrayLength(j_opts);
        if (n_opts < 2) {
            env->DeleteLocalRef(j_opts);
            throw_illegal_state(env, "each question must have at least 2 options");
            return nullptr;
        }
        auto & os = opt_strs[static_cast<size_t>(q)];
        auto & op = opt_ptrs[static_cast<size_t>(q)];
        auto & ol = opt_lens[static_cast<size_t>(q)];
        os.resize(static_cast<size_t>(n_opts));
        op.resize(static_cast<size_t>(n_opts));
        ol.resize(static_cast<size_t>(n_opts));
        for (jsize j = 0; j < n_opts; ++j) {
            auto j_opt = static_cast<jbyteArray>(env->GetObjectArrayElement(j_opts, j));
            os[static_cast<size_t>(j)] = jbytes_to_string(env, j_opt);
            env->DeleteLocalRef(j_opt);
            op[static_cast<size_t>(j)] = os[static_cast<size_t>(j)].data();
            ol[static_cast<size_t>(j)] = static_cast<int32_t>(os[static_cast<size_t>(j)].size());
        }
        env->DeleteLocalRef(j_opts);

        qs[static_cast<size_t>(q)].instr_utf8   = instr_strs[static_cast<size_t>(q)].data();
        qs[static_cast<size_t>(q)].instr_len    = static_cast<int32_t>(instr_strs[static_cast<size_t>(q)].size());
        qs[static_cast<size_t>(q)].options_utf8 = op.data();
        qs[static_cast<size_t>(q)].option_lens  = ol.data();
        qs[static_cast<size_t>(q)].n_options    = n_opts;
        total_probs += n_opts;
    }

    std::vector<float> probs(static_cast<size_t>(total_probs));
    const int32_t rc = lc_classify_pointer(
        e, state.data(), static_cast<int32_t>(state.size()), max_state_tokens,
        nullptr, qs.data(), n_q, probs.data(), nullptr);
    if (rc != 0) {
        throw_illegal_state(env, lc_last_error(e));
        return nullptr;
    }
    jfloatArray out = env->NewFloatArray(total_probs);
    env->SetFloatArrayRegion(out, 0, total_probs, probs.data());
    return out;
}

JNIEXPORT jfloatArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_classifyLinear(
        JNIEnv * env, jclass, jlong handle,
        jbyteArray jtext, jint max_tokens, jboolean add_special, jboolean multi_label_sigmoid) {
    lc_engine_t * e = as_engine(handle);
    if (!e || !jtext) {
        throw_illegal_state(env, "invalid argument to classifyLinear");
        return nullptr;
    }
    const int32_t nc = lc_out_dim(e);
    if (nc <= 0) {
        throw_illegal_state(env, "invalid head output dim");
        return nullptr;
    }
    const std::string text = jbytes_to_string(env, jtext);
    std::vector<float> scores(static_cast<size_t>(nc));
    const int32_t rc = lc_classify_linear(
        e, text.data(), static_cast<int32_t>(text.size()), max_tokens,
        add_special ? 1 : 0, multi_label_sigmoid ? 1 : 0, scores.data(), nullptr);
    if (rc != 0) {
        throw_illegal_state(env, lc_last_error(e));
        return nullptr;
    }
    jfloatArray out = env->NewFloatArray(nc);
    env->SetFloatArrayRegion(out, 0, nc, scores.data());
    return out;
}

JNIEXPORT void JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_clearPrefixCache(JNIEnv *, jclass, jlong handle) {
    lc_clear_prefix_cache(as_engine(handle));
}

JNIEXPORT jdoubleArray JNICALL
Java_io_github_novoodi_llamaclassify_NativeBridge_getStats(JNIEnv * env, jclass, jlong handle) {
    lc_stats_t s{};
    if (lc_get_stats(as_engine(handle), &s) != 0) {
        throw_illegal_state(env, "failed to get stats");
        return nullptr;
    }
    jdouble vals[13] = {
        s.load_ms,
        s.last_state_prefill_ms,
        s.last_branch_decode_ms,
        s.last_head_ms,
        static_cast<jdouble>(s.last_state_tokens),
        static_cast<jdouble>(s.last_branch_tokens),
        static_cast<jdouble>(s.prefix_cache_hits),
        static_cast<jdouble>(s.prefix_cache_misses),
        static_cast<jdouble>(s.output_buffer_bytes),
        static_cast<jdouble>(s.compute_buffer_bytes),
        static_cast<jdouble>(s.kv_recurrent_bytes),
        static_cast<jdouble>(s.model_buffer_bytes),
        static_cast<jdouble>(s.used_nextn_fastpath),
    };
    jdoubleArray out = env->NewDoubleArray(13);
    env->SetDoubleArrayRegion(out, 0, 13, vals);
    return out;
}

}  // extern "C"
