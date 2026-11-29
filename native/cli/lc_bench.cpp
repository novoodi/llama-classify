#include "llamaclassify.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <shellapi.h>
#endif

using json = nlohmann::json;

namespace {

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return {};
    int wlen = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (wlen <= 0) return {};
    std::wstring w(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], wlen);
    return w;
}
std::ifstream open_ifstream_utf8(const std::string & path) {
    std::wstring w = utf8_to_wide(path);
    return w.empty() ? std::ifstream(path) : std::ifstream(w.c_str());
}
std::ofstream open_ofstream_utf8(const std::string & path) {
    std::wstring w = utf8_to_wide(path);
    return w.empty() ? std::ofstream(path) : std::ofstream(w.c_str());
}
#else
std::ifstream open_ifstream_utf8(const std::string & path) { return std::ifstream(path); }
std::ofstream open_ofstream_utf8(const std::string & path) { return std::ofstream(path); }
#endif

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

const std::map<std::string, std::string> & task_instructions() {
    static const std::map<std::string, std::string> m = {
        {"chat_question",
         "The last Korean chat message was sent to the phone owner (나). Does it ask 나 a genuine question that needs an answer? "
         "Rhetorical questions, self-talk about the sender's own matters, unfinished story fragments, and questions aimed at someone else in a group chat do not count."},
        {"chat_request",
         "The last Korean chat message was sent to the phone owner (나). Does it ask 나 to do something? "
         "Joking or exclamatory commands, story fragments, the sender's own promises, and requests aimed at someone else in a group chat do not count. "
         "A request split across several consecutive messages counts."},
        {"notif_promo",
         "Is this Korean phone notification mainly trying to pull the user into the app for the sender's benefit, "
         "such as ads, discounts, coupons, events, points to claim, recommendations, or engagement nudges?"},
        {"notif_timely",
         "Does the user need to see or act on this Korean phone notification today? "
         "Fake urgency in ads does not count."},
        {"information_question",
         "Does the Korean message ask a genuine question seeking information? Rhetorical questions do not count."},
        {"action_request",
         "Is the Korean message a command or request for the listener to perform an action? Rhetorical commands do not count."},
    };
    return m;
}

std::vector<int32_t> tokenize_vec(lc_engine_t * e, const std::string & s, bool parse_special, bool sanitize) {
    const int32_t n = sanitize
        ? lc_sanitize_and_tokenize(e, s.data(), static_cast<int32_t>(s.size()), nullptr, 0)
        : lc_tokenize(e, s.data(), static_cast<int32_t>(s.size()), nullptr, 0, 0, parse_special ? 1 : 0);
    if (n <= 0) return {};
    std::vector<int32_t> out(static_cast<size_t>(n));
    if (sanitize) {
        lc_sanitize_and_tokenize(e, s.data(), static_cast<int32_t>(s.size()), out.data(), n);
    } else {
        lc_tokenize(e, s.data(), static_cast<int32_t>(s.size()), out.data(), n, 0, parse_special ? 1 : 0);
    }
    return out;
}

std::vector<int32_t> build_pointer_row(lc_engine_t * e, const std::string & state, const std::string & instr) {
    auto sp0 = tokenize_vec(e, "<|fim_prefix|>", true, false);
    auto sp1 = tokenize_vec(e, "<|fim_middle|>", true, false);
    auto sp2 = tokenize_vec(e, "<|box_start|>", true, false);
    auto sp3 = tokenize_vec(e, "<|box_end|>", true, false);
    auto sp4 = tokenize_vec(e, "<|fim_suffix|>", true, false);
    auto st  = tokenize_vec(e, state, false, true);
    if (static_cast<int32_t>(st.size()) > 383) st.resize(383);
    auto in  = tokenize_vec(e, instr, false, true);
    auto y   = tokenize_vec(e, "Yes", false, true);
    auto n   = tokenize_vec(e, "No", false, true);

    std::vector<int32_t> ids;
    ids.insert(ids.end(), sp0.begin(), sp0.end());
    ids.insert(ids.end(), st.begin(), st.end());
    ids.insert(ids.end(), sp1.begin(), sp1.end());
    ids.insert(ids.end(), in.begin(), in.end());
    ids.insert(ids.end(), sp2.begin(), sp2.end());
    ids.insert(ids.end(), y.begin(), y.end());
    ids.insert(ids.end(), sp3.begin(), sp3.end());
    ids.insert(ids.end(), sp2.begin(), sp2.end());
    ids.insert(ids.end(), n.begin(), n.end());
    ids.insert(ids.end(), sp3.begin(), sp3.end());
    ids.insert(ids.end(), sp4.begin(), sp4.end());
    return ids;
}

int parse_exec_mode(const std::string & s) {
    if (s == "baseline") return LC_EXEC_BASELINE_FULL_EMBED;
    if (s == "sparse")   return LC_EXEC_SPARSE_FULL_ROW;
    if (s == "cow")      return LC_EXEC_SPARSE_PREFIX_COW;
    return -1;
}

const char * mode_name(int m) {
    switch (m) {
        case LC_EXEC_BASELINE_FULL_EMBED: return "baseline";
        case LC_EXEC_SPARSE_FULL_ROW:     return "sparse";
        case LC_EXEC_SPARSE_PREFIX_COW:   return "cow";
        default:                          return "unknown";
    }
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::floor(q * static_cast<double>(vals.size() - 1))));
    return vals[idx];
}

double mean_of(const std::vector<double> & vals) {
    if (vals.empty()) return 0.0;
    double s = 0.0;
    for (double v : vals) s += v;
    return s / static_cast<double>(vals.size());
}

void write_json_if_set(const std::string & path, const json & j) {
    if (path.empty()) return;
    std::ofstream ofs = open_ofstream_utf8(path);
    if (!ofs) {
        std::fprintf(stderr, "failed to write json output: %s\n", path.c_str());
        return;
    }
    ofs << j.dump(2) << "\n";
}

int run_parity(int argc, char ** argv) {
    std::string model_path, head_path, ref_path, json_out;
    std::string mode_str = "cow";
    int threads = 4;
    int ubatch  = 512;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--head" && i + 1 < argc) head_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode_str = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) ubatch = std::atoi(argv[++i]);
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    const int mode = parse_exec_mode(mode_str);
    if (model_path.empty() || head_path.empty() || ref_path.empty() || mode < 0) {
        std::fprintf(stderr, "Usage: lc_bench parity --model <gguf> --head <head> --ref <json> [--mode baseline|sparse|cow] [--threads 4] [--ubatch 512] [--json-out path]\n");
        return 2;
    }

    std::ifstream ifs = open_ifstream_utf8(ref_path);
    if (!ifs) {
        std::fprintf(stderr, "failed to open ref json: %s\n", ref_path.c_str());
        return 2;
    }
    json ref = json::parse(ifs);

    lc_config_t cfg = lc_default_config();
    cfg.n_threads = threads;
    cfg.n_ctx     = 1024;
    cfg.n_batch   = 512;
    cfg.n_ubatch  = ubatch;
    cfg.exec_mode = mode;

    lc_engine_t * e = lc_open(model_path.c_str(), head_path.c_str(), &cfg);
    if (!e) {
        std::fprintf(stderr, "lc_open failed: %s\n", lc_last_error(nullptr));
        return 1;
    }

    auto box_end_vec = tokenize_vec(e, "<|box_end|>", true, false);
    if (box_end_vec.size() != 1) {
        std::fprintf(stderr, "failed to resolve <|box_end|>\n");
        lc_close(e);
        return 1;
    }
    const int32_t box_end_id = box_end_vec[0];
    const auto & tasks_map = task_instructions();

    int n = 0;
    int agree = 0;
    int ids_checked = 0;
    int ids_match = 0;
    double max_prob_diff = 0.0;
    double sum_prob_diff = 0.0;
    double max_logit_diff = 0.0;
    bool has_logits = false;
    std::vector<double> row_ms;
    json flips = json::array();

    for (const auto & item : ref) {
        std::vector<int32_t> ids = item.at("ids").get<std::vector<int32_t>>();
        const std::string text = item.value("text", "");
        const std::string task = item.value("task", "");

        if (auto it = tasks_map.find(task); it != tasks_map.end() && !text.empty()) {
            ++ids_checked;
            auto built = build_pointer_row(e, text, it->second);
            if (built == ids) ++ids_match;
        }

        int32_t decide_idx = item.contains("decide") ? item.at("decide").get<int32_t>() : static_cast<int32_t>(ids.size()) - 1;
        std::vector<int32_t> opt_idxs;
        if (item.contains("opts")) {
            opt_idxs = item.at("opts").get<std::vector<int32_t>>();
        } else {
            for (int32_t idx = 0; idx < static_cast<int32_t>(ids.size()); ++idx) {
                if (ids[static_cast<size_t>(idx)] == box_end_id) opt_idxs.push_back(idx);
            }
        }

        std::vector<float> probs(opt_idxs.size());
        std::vector<float> logits(opt_idxs.size());

        const double t0 = now_ms();
        const int32_t rc = lc_score_pointer_ids(
            e, ids.data(), static_cast<int32_t>(ids.size()),
            decide_idx, opt_idxs.data(), static_cast<int32_t>(opt_idxs.size()),
            probs.data(), logits.data());
        const double elapsed = now_ms() - t0;
        if (rc != 0) {
            std::fprintf(stderr, "lc_score_pointer_ids failed on row %d: %s\n", n, lc_last_error(e));
            lc_close(e);
            return 1;
        }
        if (n > 0) row_ms.push_back(elapsed);

        std::vector<float> pt_probs;
        if (item.contains("pt_probs")) {
            pt_probs = item.at("pt_probs").get<std::vector<float>>();
        } else {
            const float pt_yes = item.at("pt_yes").get<float>();
            pt_probs = {pt_yes, 1.0f - pt_yes};
        }

        const int pt_choice  = static_cast<int>(std::max_element(pt_probs.begin(), pt_probs.end()) - pt_probs.begin());
        const int cpp_choice = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());
        if (pt_choice == cpp_choice) ++agree;
        else {
            flips.push_back({{"row", n}, {"task", task}, {"text", text}, {"pt", pt_probs}, {"cpp", probs}});
        }

        for (size_t j = 0; j < probs.size() && j < pt_probs.size(); ++j) {
            const double d = std::abs(static_cast<double>(probs[j]) - static_cast<double>(pt_probs[j]));
            max_prob_diff = std::max(max_prob_diff, d);
            sum_prob_diff += d;
        }
        if (item.contains("pt_logits")) {
            has_logits = true;
            auto pt_logits = item.at("pt_logits").get<std::vector<float>>();
            for (size_t j = 0; j < logits.size() && j < pt_logits.size(); ++j) {
                const double dl = std::abs(static_cast<double>(logits[j]) - static_cast<double>(pt_logits[j]));
                max_logit_diff = std::max(max_logit_diff, dl);
            }
        }
        ++n;
    }

    lc_stats_t stats{};
    lc_get_stats(e, &stats);
    lc_close(e);

    const double mean_prob_diff = (n > 0) ? (sum_prob_diff / static_cast<double>(n * 2)) : 0.0;
    json out = {
        {"command", "parity"},
        {"model", model_path},
        {"head", head_path},
        {"ref", ref_path},
        {"mode", mode_name(mode)},
        {"threads", threads},
        {"ubatch", ubatch},
        {"rows", n},
        {"agree", agree},
        {"ids_checked", ids_checked},
        {"ids_match", ids_match},
        {"max_prob_diff", max_prob_diff},
        {"mean_prob_diff", mean_prob_diff},
        {"max_logit_diff", has_logits ? json(max_logit_diff) : json(nullptr)},
        {"mean_ms_per_row", mean_of(row_ms)},
        {"median_ms_per_row", percentile(row_ms, 0.5)},
        {"load_ms", stats.load_ms},
        {"prefix_cache_hits", stats.prefix_cache_hits},
        {"prefix_cache_misses", stats.prefix_cache_misses},
        {"used_nextn_fastpath", stats.used_nextn_fastpath},
        {"buffers", {
            {"output_bytes", stats.output_buffer_bytes},
            {"compute_bytes", stats.compute_buffer_bytes},
            {"kv_recurrent_bytes", stats.kv_recurrent_bytes},
            {"model_bytes", stats.model_buffer_bytes},
        }},
        {"flips", flips}
    };
    std::cout << out.dump(2) << "\n";
    write_json_if_set(json_out, out);
    return (agree == n && (ids_checked == 0 || ids_match == ids_checked)) ? 0 : 1;
}

struct ModeCase {
    std::string name;
    int exec_mode;
    int ubatch;
    bool clear_cache_each_iter;
};

int run_ablate(int argc, char ** argv) {
    std::string model_path, head_path, json_out;
    int threads = 4;
    int warmup  = 2;
    int iters   = 10;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--head" && i + 1 < argc) head_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    if (model_path.empty() || head_path.empty()) {
        std::fprintf(stderr, "Usage: lc_bench ablate --model <gguf> --head <head> [--threads 4] [--warmup 2] [--iters 10] [--json-out path]\n");
        return 2;
    }

    const std::string base_state =
        "[대화방] 단톡\n[앞 대화]\n민수: 오늘 저녁 7시에 강남역 10번 출구 앞에서 볼 수 있어?\n"
        "지민: 나는 회사가 늦게 끝나서 7시 20분쯤 도착할 듯\n"
        "나: 오키 그럼 내가 먼저 자리 잡고 있을게\n"
        "[마지막 메시지]\n민수: 혹시 오기 전에 편의점에서 물 두 병이랑 칫솔 세트 좀 사다 줄 수 있어? 영수증 보내주면 바로 송금할게!";

    const auto & tm = task_instructions();
    const std::vector<std::string> all_tasks = {
        tm.at("chat_question"),
        tm.at("chat_request"),
        tm.at("notif_promo"),
        tm.at("notif_timely"),
        tm.at("information_question"),
        tm.at("action_request"),
    };
    const char * opts_c[2] = {"Yes", "No"};

    auto make_questions = [&](int q_count) {
        std::vector<lc_question_t> qs(static_cast<size_t>(q_count));
        for (int i = 0; i < q_count; ++i) {
            qs[static_cast<size_t>(i)].instr_utf8   = all_tasks[static_cast<size_t>(i)].c_str();
            qs[static_cast<size_t>(i)].instr_len    = static_cast<int32_t>(all_tasks[static_cast<size_t>(i)].size());
            qs[static_cast<size_t>(i)].options_utf8 = opts_c;
            qs[static_cast<size_t>(i)].option_lens  = nullptr;
            qs[static_cast<size_t>(i)].n_options    = 2;
        }
        return qs;
    };

    const std::vector<ModeCase> cases = {
        {"baseline_ub512", LC_EXEC_BASELINE_FULL_EMBED, 512, false},
        {"baseline_ub128", LC_EXEC_BASELINE_FULL_EMBED, 128, false},
        {"sparse_ub512",   LC_EXEC_SPARSE_FULL_ROW,     512, false},
        {"cow_cold",       LC_EXEC_SPARSE_PREFIX_COW,   512, true},
        {"cow_warm",       LC_EXEC_SPARSE_PREFIX_COW,   512, false},
    };

    /* Capture baseline reference probabilities for Q=1..6 and cow_cold reference for cold-vs-warm invariance. */
    std::map<int, std::vector<float>> baseline_probs_by_q;
    std::map<int, std::vector<float>> cow_cold_probs_by_q;
    json mode_sweep = json::array();
    json buffers_by_mode = json::object();

    for (const auto & mc : cases) {
        lc_config_t cfg = lc_default_config();
        cfg.n_threads = threads;
        cfg.n_ctx     = 1024;
        cfg.n_batch   = 512;
        cfg.n_ubatch  = mc.ubatch;
        cfg.exec_mode = mc.exec_mode;

        lc_engine_t * e = lc_open(model_path.c_str(), head_path.c_str(), &cfg);
        if (!e) {
            std::fprintf(stderr, "lc_open failed for %s: %s\n", mc.name.c_str(), lc_last_error(nullptr));
            return 1;
        }

        lc_stats_t init_stats{};
        lc_get_stats(e, &init_stats);
        buffers_by_mode[mc.name] = {
            {"load_ms", init_stats.load_ms},
            {"output_bytes", init_stats.output_buffer_bytes},
            {"compute_bytes", init_stats.compute_buffer_bytes},
            {"kv_recurrent_bytes", init_stats.kv_recurrent_bytes},
            {"model_bytes", init_stats.model_buffer_bytes},
        };

        for (int q_count : {1, 2, 4, 6}) {
            auto qs = make_questions(q_count);
            std::vector<float> probs(static_cast<size_t>(q_count * 2));

            for (int w = 0; w < warmup; ++w) {
                if (mc.clear_cache_each_iter) lc_clear_prefix_cache(e);
                if (lc_classify_pointer(e, base_state.c_str(), -1, 384, nullptr, qs.data(), q_count, probs.data(), nullptr) != 0) {
                    std::fprintf(stderr, "classify failed in warmup: %s\n", lc_last_error(e));
                    lc_close(e);
                    return 1;
                }
            }

            std::vector<double> times;
            times.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                if (mc.clear_cache_each_iter) lc_clear_prefix_cache(e);
                const double t0 = now_ms();
                if (lc_classify_pointer(e, base_state.c_str(), -1, 384, nullptr, qs.data(), q_count, probs.data(), nullptr) != 0) {
                    std::fprintf(stderr, "classify failed: %s\n", lc_last_error(e));
                    lc_close(e);
                    return 1;
                }
                times.push_back(now_ms() - t0);
            }

            if (mc.name == "baseline_ub512") baseline_probs_by_q[q_count] = probs;
            if (mc.name == "cow_cold") cow_cold_probs_by_q[q_count] = probs;
            double max_diff = 0.0;
            const auto & ref_p = baseline_probs_by_q.at(q_count);
            for (size_t k = 0; k < probs.size(); ++k) {
                max_diff = std::max(max_diff, std::abs(static_cast<double>(probs[k]) - static_cast<double>(ref_p[k])));
            }
            double cold_warm_diff = 0.0;
            if (mc.name == "cow_warm") {
                const auto & cold_p = cow_cold_probs_by_q.at(q_count);
                for (size_t k = 0; k < probs.size(); ++k) {
                    cold_warm_diff = std::max(cold_warm_diff, std::abs(static_cast<double>(probs[k]) - static_cast<double>(cold_p[k])));
                }
            }

            lc_stats_t st{};
            lc_get_stats(e, &st);
            mode_sweep.push_back({
                {"mode", mc.name},
                {"q_count", q_count},
                {"state_tokens", st.last_state_tokens},
                {"branch_tokens", st.last_branch_tokens},
                {"median_ms", percentile(times, 0.5)},
                {"mean_ms", mean_of(times)},
                {"p95_ms", percentile(times, 0.95)},
                {"max_abs_prob_diff_vs_baseline", max_diff},
                {"max_abs_prob_diff_vs_cow_cold", mc.name == "cow_warm" ? json(cold_warm_diff) : json(nullptr)},
                {"used_nextn_fastpath", st.used_nextn_fastpath},
            });
            const double tol = (mc.ubatch != 512) ? 0.10 : ((mc.exec_mode == LC_EXEC_SPARSE_PREFIX_COW) ? 0.08 : 1e-5);
            if (max_diff > tol || cold_warm_diff > 1e-6) {
                std::fprintf(stderr, "EQUIVALENCE VIOLATION mode=%s q=%d max_diff=%.6g cold_warm=%.6g\n",
                             mc.name.c_str(), q_count, max_diff, cold_warm_diff);
                lc_close(e);
                return 1;
            }
        }
        lc_close(e);
    }

    /* State length scaling at Q=4 */
    const std::string unit_line = "나: 내일 회의 자료 정리해서 9시까지 공유 폴더에 올려둘게요 확인 부탁드려요.\n";
    std::vector<std::pair<int, std::string>> length_targets = {
        {32,  "[대화방] 1:1\n[마지막 메시지]\n민수: 내일 몇 시에 회의 시작하나요?"},
        {128, "[대화방] 단톡\n[앞 대화]\n" + unit_line + unit_line + "[마지막 메시지]\n민수: 이거 오늘 안에 봐야 하나요?"},
        {256, "[대화방] 단톡\n[앞 대화]\n" + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + "[마지막 메시지]\n민수: 확인 후 회신 주세요."},
        {380, "[대화방] 단톡\n[앞 대화]\n" + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + unit_line + "[마지막 메시지]\n민수: 영수증이랑 일정 정리해서 보내줄 수 있나요?"},
    };

    const std::vector<ModeCase> scaling_cases = {
        {"baseline_ub512", LC_EXEC_BASELINE_FULL_EMBED, 512, false},
        {"sparse_ub512",   LC_EXEC_SPARSE_FULL_ROW,     512, false},
        {"cow_cold",       LC_EXEC_SPARSE_PREFIX_COW,   512, true},
        {"cow_warm",       LC_EXEC_SPARSE_PREFIX_COW,   512, false},
    };

    json state_scaling = json::array();
    std::map<int, std::vector<float>> scale_ref;
    std::map<int, std::vector<float>> scale_cow_cold;
    for (const auto & mc : scaling_cases) {
        lc_config_t cfg = lc_default_config();
        cfg.n_threads = threads;
        cfg.n_ctx     = 1024;
        cfg.n_batch   = 512;
        cfg.n_ubatch  = mc.ubatch;
        cfg.exec_mode = mc.exec_mode;
        lc_engine_t * e = lc_open(model_path.c_str(), head_path.c_str(), &cfg);
        if (!e) return 1;

        const int q_count = 4;
        auto qs = make_questions(q_count);
        std::vector<float> probs(static_cast<size_t>(q_count * 2));

        for (size_t idx = 0; idx < length_targets.size(); ++idx) {
            const auto & st_text = length_targets[idx].second;
            for (int w = 0; w < warmup; ++w) {
                if (mc.clear_cache_each_iter) lc_clear_prefix_cache(e);
                if (lc_classify_pointer(e, st_text.c_str(), -1, 384, nullptr, qs.data(), q_count, probs.data(), nullptr) != 0) {
                    lc_close(e);
                    return 1;
                }
            }
            std::vector<double> times;
            for (int it = 0; it < iters; ++it) {
                if (mc.clear_cache_each_iter) lc_clear_prefix_cache(e);
                const double t0 = now_ms();
                if (lc_classify_pointer(e, st_text.c_str(), -1, 384, nullptr, qs.data(), q_count, probs.data(), nullptr) != 0) {
                    lc_close(e);
                    return 1;
                }
                times.push_back(now_ms() - t0);
            }
            if (mc.name == "baseline_ub512") scale_ref[static_cast<int>(idx)] = probs;
            if (mc.name == "cow_cold") scale_cow_cold[static_cast<int>(idx)] = probs;
            double max_diff = 0.0;
            const auto & ref_p = scale_ref.at(static_cast<int>(idx));
            for (size_t k = 0; k < probs.size(); ++k) {
                max_diff = std::max(max_diff, std::abs(static_cast<double>(probs[k]) - static_cast<double>(ref_p[k])));
            }
            double cold_warm_diff = 0.0;
            if (mc.name == "cow_warm") {
                const auto & cold_p = scale_cow_cold.at(static_cast<int>(idx));
                for (size_t k = 0; k < probs.size(); ++k) {
                    cold_warm_diff = std::max(cold_warm_diff, std::abs(static_cast<double>(probs[k]) - static_cast<double>(cold_p[k])));
                }
            }
            lc_stats_t st{};
            lc_get_stats(e, &st);
            state_scaling.push_back({
                {"mode", mc.name},
                {"target_bucket", length_targets[idx].first},
                {"actual_state_tokens", st.last_state_tokens},
                {"q_count", q_count},
                {"median_ms", percentile(times, 0.5)},
                {"mean_ms", mean_of(times)},
                {"max_abs_prob_diff_vs_baseline", max_diff},
                {"max_abs_prob_diff_vs_cow_cold", mc.name == "cow_warm" ? json(cold_warm_diff) : json(nullptr)},
            });
            const double tol = (mc.ubatch != 512) ? 0.10 : ((mc.exec_mode == LC_EXEC_SPARSE_PREFIX_COW) ? 0.08 : 1e-5);
            if (max_diff > tol || cold_warm_diff > 1e-6) {
                std::fprintf(stderr, "SCALING EQUIVALENCE VIOLATION mode=%s bucket=%d max_diff=%.6g cold_warm=%.6g\n",
                             mc.name.c_str(), length_targets[idx].first, max_diff, cold_warm_diff);
                lc_close(e);
                return 1;
            }
        }
        lc_close(e);
    }

    json out = {
        {"command", "ablate"},
        {"model", model_path},
        {"head", head_path},
        {"threads", threads},
        {"warmup", warmup},
        {"iters", iters},
        {"buffers_by_mode", buffers_by_mode},
        {"mode_sweep", mode_sweep},
        {"state_scaling", state_scaling},
    };
    std::cout << out.dump(2) << "\n";
    write_json_if_set(json_out, out);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    int wargc = 0;
    LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> utf8_args;
    std::vector<char *> utf8_ptrs;
    if (wargv && wargc > 0) {
        utf8_args.resize(static_cast<size_t>(wargc));
        utf8_ptrs.resize(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            if (n > 0) {
                utf8_args[static_cast<size_t>(i)].resize(static_cast<size_t>(n - 1));
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &utf8_args[static_cast<size_t>(i)][0], n, nullptr, nullptr);
            }
            utf8_ptrs[static_cast<size_t>(i)] = &utf8_args[static_cast<size_t>(i)][0];
        }
        LocalFree(wargv);
        argc = wargc;
        argv = utf8_ptrs.data();
    }
#endif
    if (argc < 2) {
        std::fprintf(stderr, "Usage: lc_bench <parity|ablate> [options]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "parity") return run_parity(argc, argv);
    if (cmd == "ablate") return run_ablate(argc, argv);
    std::fprintf(stderr, "Unknown subcommand: %s\n", cmd.c_str());
    return 2;
}
