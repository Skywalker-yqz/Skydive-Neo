#include "skydive_media_transport.h"
#include "sherpa_c_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

// Unbundled SwiftPM builds may point at absolute paths.
// A signed .app contains the same files under Frameworks and Resources.
std::string asset_override(const char* key) {
    const char* value = std::getenv(key);
    return (value && value[0] == '/') ? std::string(value) : std::string();
}


constexpr int kTargetSR = 16000;
constexpr int kSileroFrameSamples = 512;   // 32ms @ 16kHz (Silero VAD v6 exact framing)
constexpr int kSileroContextSamples = 64;  // 64-sample stateful context
constexpr double kMinIndoorGain = 1.0;
constexpr double kMaxIndoorGain = 3.4;
constexpr double kMaxPostGainFloorRms = 0.0045;
constexpr float kLimiterKnee = 0.85f;
constexpr float kLimiterSpan = 0.14f;

bool file_exists_str(const std::string& p) {
    if (p.empty()) return false;
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string executable_dir() {
    char buf[2048];
    uint32_t sz = sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        std::string s(buf);
        const auto pos = s.find_last_of('/');
        if (pos != std::string::npos) return s.substr(0, pos);
    }
    return ".";
}

std::string first_existing_file(const std::vector<std::string>& cands) {
    for (const auto& c : cands) {
        if (file_exists_str(c)) return c;
    }
    return "";
}

inline float soft_limit_sample(float x) {
    const float ax = std::fabs(x);
    if (ax <= kLimiterKnee) return x;
    const float over = ax - kLimiterKnee;
    const float lim = kLimiterKnee + kLimiterSpan * std::tanh(over / kLimiterSpan);
    return (x >= 0.0f) ? lim : -lim;
}

inline int16_t float_to_pcm16(float x) {
    const float c = std::clamp(x, -1.0f, 1.0f);
    const int v = static_cast<int>(std::lround(c * 32767.0f));
    return static_cast<int16_t>(std::clamp(v, -32768, 32767));
}

double compute_rms_dbfs_i16(const int16_t* s, size_t n) {
    if (!s || n == 0) return -72.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double f = static_cast<double>(s[i]) / 32768.0;
        sum += f * f;
    }
    const double rms = std::sqrt(sum / static_cast<double>(n));
    if (rms < 1e-6) return -72.0;
    return std::max(-72.0, std::min(0.0, 20.0 * std::log10(rms)));
}

// Exact port of `vad_frontend.py::downsample_pcm16_waveform_bars`
void downsample_bars_i16(const int16_t* s, size_t n, float* out_bars, int num_bars) {
    if (!out_bars || num_bars <= 0) return;
    if (!s || n < static_cast<size_t>(num_bars)) {
        for (int b = 0; b < num_bars; ++b) out_bars[b] = 0.04f;
        return;
    }
    for (int b = 0; b < num_bars; ++b) {
        const size_t i0 = (static_cast<size_t>(b) * n) / static_cast<size_t>(num_bars);
        const size_t i1 = std::max(i0 + 1, (static_cast<size_t>(b + 1) * n) / static_cast<size_t>(num_bars));
        double sum = 0.0;
        double pk = 0.0;
        size_t cnt = 0;
        for (size_t i = i0; i < std::min(n, i1); ++i) {
            const double f = std::fabs(static_cast<double>(s[i]) / 32768.0);
            sum += f * f;
            if (f > pk) pk = f;
            ++cnt;
        }
        const double rms = cnt > 0 ? std::sqrt(sum / static_cast<double>(cnt)) : 0.0;
        const double db = 20.0 * std::log10(std::max(1e-5, 0.6 * rms + 0.4 * pk));
        out_bars[b] = static_cast<float>(std::clamp((db + 50.0) / 44.0, 0.04, 1.0));
    }
}

void resample_mono_f32_to_16k(
    const float* mono,
    int num_frames,
    int src_rate,
    std::vector<int16_t>& out_16k
) {
    out_16k.clear();
    if (!mono || num_frames <= 0 || src_rate <= 0) return;
    if (src_rate == kTargetSR) {
        out_16k.resize(static_cast<size_t>(num_frames));
        for (int i = 0; i < num_frames; ++i) {
            out_16k[static_cast<size_t>(i)] = float_to_pcm16(mono[i]);
        }
        return;
    }
    const double ratio = static_cast<double>(src_rate) / static_cast<double>(kTargetSR);
    const int out_n = std::max(1, static_cast<int>(std::lround(static_cast<double>(num_frames) / ratio)));
    out_16k.resize(static_cast<size_t>(out_n));
    for (int i = 0; i < out_n; ++i) {
        const double src_pos = static_cast<double>(i) * ratio;
        const int idx0 = std::min(num_frames - 1, static_cast<int>(src_pos));
        const int idx1 = std::min(num_frames - 1, idx0 + 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(idx0));
        float sample = mono[idx0] * (1.0f - frac) + mono[idx1] * frac;
        if (ratio >= 1.9 && idx0 + 2 < num_frames) {
            sample = 0.5f * sample + 0.25f * mono[idx0 + 1] + 0.25f * mono[idx0 + 2];
        }
        out_16k[static_cast<size_t>(i)] = float_to_pcm16(sample);
    }
}

void extract_mono_f32(
    const float* samples,
    int num_frames,
    int channels,
    int interleaved,
    std::vector<float>& out_mono
) {
    out_mono.resize(static_cast<size_t>(std::max(0, num_frames)));
    if (!samples || num_frames <= 0) return;
    const int ch = std::max(1, channels);
    const float inv_ch = 1.0f / static_cast<float>(ch);
    if (ch == 1) {
        std::memcpy(out_mono.data(), samples, static_cast<size_t>(num_frames) * sizeof(float));
    } else if (interleaved != 0) {
        for (int i = 0; i < num_frames; ++i) {
            float acc = 0.0f;
            const int base = i * ch;
            for (int c = 0; c < ch; ++c) acc += samples[base + c];
            out_mono[static_cast<size_t>(i)] = acc * inv_ch;
        }
    } else {
        for (int i = 0; i < num_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < ch; ++c) acc += samples[c * num_frames + i];
            out_mono[static_cast<size_t>(i)] = acc * inv_ch;
        }
    }
}

// ============================================================================
// ============================================================================

struct OrtStatus;
struct OrtEnv;
struct OrtSession;
struct OrtSessionOptions;
struct OrtRunOptions;
struct OrtValue;
struct OrtMemoryInfo;

struct OrtApiBaseMinimal {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)();
};

class NativeSileroVadV6 {
public:
    using FnCreateEnv = OrtStatus* (*)(int, const char*, OrtEnv**);
    using FnDisableTelemetry = OrtStatus* (*)(const OrtEnv*);
    using FnCreateSession = OrtStatus* (*)(const OrtEnv*, const char*, const OrtSessionOptions*, OrtSession**);
    using FnRun = OrtStatus* (*)(OrtSession*, const OrtRunOptions*, const char* const*, const OrtValue* const*, size_t, const char* const*, size_t, OrtValue**);
    using FnCreateSessionOptions = OrtStatus* (*)(OrtSessionOptions**);
    using FnSetSessionLogSeverity = OrtStatus* (*)(OrtSessionOptions*, int);
    using FnSetIntraOpThreads = OrtStatus* (*)(OrtSessionOptions*, int);
    using FnSetInterOpThreads = OrtStatus* (*)(OrtSessionOptions*, int);
    using FnCreateTensorWithData = OrtStatus* (*)(const OrtMemoryInfo*, void*, size_t, const int64_t*, size_t, int, OrtValue**);
    using FnGetTensorMutableData = OrtStatus* (*)(OrtValue*, void**);
    using FnCreateCpuMemoryInfo = OrtStatus* (*)(int, int, OrtMemoryInfo**);
    using FnReleaseEnv = void (*)(OrtEnv*);
    using FnReleaseStatus = void (*)(OrtStatus*);
    using FnReleaseMemoryInfo = void (*)(OrtMemoryInfo*);
    using FnReleaseSession = void (*)(OrtSession*);
    using FnReleaseValue = void (*)(OrtValue*);
    using FnReleaseSessionOptions = void (*)(OrtSessionOptions*);

    bool available = false;

    NativeSileroVadV6() {
        const std::string exe = executable_dir();
        const std::string ort_path = first_existing_file({
            asset_override("SKYDIVE_ORT_DYLIB"),
            exe + "/SkydiveNeo.app/Contents/Frameworks/libonnxruntime.dylib",
            exe + "/../Frameworks/libonnxruntime.dylib",
            exe + "/Frameworks/libonnxruntime.dylib",
        });
        const std::string model_path = first_existing_file({
            asset_override("SKYDIVE_SILERO_MODEL"),
            exe + "/SkydiveNeo.app/Contents/Resources/models/silero_vad.onnx",
            exe + "/../Resources/models/silero_vad.onnx",
            exe + "/../../Resources/models/silero_vad.onnx",
        });
        if (ort_path.empty() || model_path.empty()) return;

        dylib_ = ::dlopen(ort_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!dylib_) return;

        using FnGetApiBase = const OrtApiBaseMinimal* (*)();
        auto get_base = reinterpret_cast<FnGetApiBase>(::dlsym(dylib_, "OrtGetApiBase"));
        if (!get_base) return;
        const OrtApiBaseMinimal* base = get_base();
        if (!base || !base->GetApi) return;

        const void* api_raw = base->GetApi(17);
        if (!api_raw) api_raw = base->GetApi(14);
        if (!api_raw) return;

        auto* slots = reinterpret_cast<void* const*>(api_raw);
        fn_create_env_          = reinterpret_cast<FnCreateEnv>(slots[3]);
        fn_disable_telemetry_   = reinterpret_cast<FnDisableTelemetry>(slots[6]);
        fn_create_session_      = reinterpret_cast<FnCreateSession>(slots[7]);
        fn_run_                 = reinterpret_cast<FnRun>(slots[9]);
        fn_create_sess_opts_    = reinterpret_cast<FnCreateSessionOptions>(slots[10]);
        fn_set_log_severity_    = reinterpret_cast<FnSetSessionLogSeverity>(slots[22]);
        fn_set_intra_threads_   = reinterpret_cast<FnSetIntraOpThreads>(slots[24]);
        fn_set_inter_threads_   = reinterpret_cast<FnSetInterOpThreads>(slots[25]);
        fn_create_tensor_       = reinterpret_cast<FnCreateTensorWithData>(slots[49]);
        fn_get_tensor_data_     = reinterpret_cast<FnGetTensorMutableData>(slots[51]);
        fn_create_cpu_mem_      = reinterpret_cast<FnCreateCpuMemoryInfo>(slots[69]);
        fn_release_env_         = reinterpret_cast<FnReleaseEnv>(slots[92]);
        fn_release_status_      = reinterpret_cast<FnReleaseStatus>(slots[93]);
        fn_release_mem_info_    = reinterpret_cast<FnReleaseMemoryInfo>(slots[94]);
        fn_release_session_     = reinterpret_cast<FnReleaseSession>(slots[95]);
        fn_release_value_       = reinterpret_cast<FnReleaseValue>(slots[96]);
        fn_release_sess_opts_   = reinterpret_cast<FnReleaseSessionOptions>(slots[100]);

        if (!check(fn_create_env_(3, "skydiveneo_silero", &env_)) || !env_) return;
        if (fn_disable_telemetry_) check(fn_disable_telemetry_(env_));

        OrtSessionOptions* opts = nullptr;
        if (!check(fn_create_sess_opts_(&opts)) || !opts) return;
        check(fn_set_log_severity_(opts, 3));
        check(fn_set_intra_threads_(opts, 1));
        check(fn_set_inter_threads_(opts, 1));

        const bool sess_ok = check(fn_create_session_(env_, model_path.c_str(), opts, &session_)) && (session_ != nullptr);
        fn_release_sess_opts_(opts);
        if (!sess_ok) return;

        // OrtDeviceAllocator = 0, OrtMemTypeDefault = 0
        if (!check(fn_create_cpu_mem_(0, 0, &mem_info_)) || !mem_info_) return;

        reset_state();
        available = true;
    }

    ~NativeSileroVadV6() {
        if (mem_info_ && fn_release_mem_info_) fn_release_mem_info_(mem_info_);
        if (session_ && fn_release_session_) fn_release_session_(session_);
        if (env_ && fn_release_env_) fn_release_env_(env_);
    }

    void reset_state() {
        std::memset(ctx_, 0, sizeof(ctx_));
        std::memset(h_state_, 0, sizeof(h_state_));
    }

    bool eval_32ms(const float* gained_512, double& out_prob) {
        if (!available || !session_ || !mem_info_) return false;

        float x_in[kSileroContextSamples + kSileroFrameSamples];
        std::memcpy(x_in, ctx_, kSileroContextSamples * sizeof(float));
        std::memcpy(x_in + kSileroContextSamples, gained_512, kSileroFrameSamples * sizeof(float));

        const int64_t in_shape[2] = {1, kSileroContextSamples + kSileroFrameSamples};
        const int64_t st_shape[3] = {2, 1, 128};
        int64_t sr_val = kTargetSR;

        OrtValue* v_in = nullptr;
        OrtValue* v_st = nullptr;
        OrtValue* v_sr = nullptr;
        // ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1, INT64 = 7
        if (!check(fn_create_tensor_(mem_info_, x_in, sizeof(x_in), in_shape, 2, 1, &v_in)) || !v_in) return false;
        if (!check(fn_create_tensor_(mem_info_, h_state_, sizeof(h_state_), st_shape, 3, 1, &v_st)) || !v_st) {
            fn_release_value_(v_in);
            return false;
        }
        if (!check(fn_create_tensor_(mem_info_, &sr_val, sizeof(sr_val), nullptr, 0, 7, &v_sr)) || !v_sr) {
            fn_release_value_(v_st);
            fn_release_value_(v_in);
            return false;
        }

        const char* in_names[3] = {"input", "state", "sr"};
        const OrtValue* in_vals[3] = {v_in, v_st, v_sr};
        const char* out_names[2] = {"output", "stateN"};
        OrtValue* out_vals[2] = {nullptr, nullptr};

        const bool ok = check(fn_run_(session_, nullptr, in_names, in_vals, 3, out_names, 2, out_vals));
        fn_release_value_(v_sr);
        fn_release_value_(v_st);
        fn_release_value_(v_in);

        if (!ok || !out_vals[0] || !out_vals[1]) {
            if (out_vals[0]) fn_release_value_(out_vals[0]);
            if (out_vals[1]) fn_release_value_(out_vals[1]);
            return false;
        }

        void* prob_ptr = nullptr;
        void* st_ptr = nullptr;
        if (check(fn_get_tensor_data_(out_vals[0], &prob_ptr)) && prob_ptr) {
            out_prob = std::clamp(static_cast<double>(*static_cast<const float*>(prob_ptr)), 0.0, 1.0);
        }
        if (check(fn_get_tensor_data_(out_vals[1], &st_ptr)) && st_ptr) {
            std::memcpy(h_state_, st_ptr, sizeof(h_state_));
        }
        std::memcpy(ctx_, x_in + kSileroFrameSamples, sizeof(ctx_));

        fn_release_value_(out_vals[0]);
        fn_release_value_(out_vals[1]);
        return true;
    }

private:
    bool check(OrtStatus* st) const {
        if (!st) return true;
        if (fn_release_status_) fn_release_status_(st);
        return false;
    }

    void* dylib_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* mem_info_ = nullptr;

    float ctx_[kSileroContextSamples] {};
    float h_state_[2 * 1 * 128] {};

    FnCreateEnv fn_create_env_ = nullptr;
    FnDisableTelemetry fn_disable_telemetry_ = nullptr;
    FnCreateSession fn_create_session_ = nullptr;
    FnRun fn_run_ = nullptr;
    FnCreateSessionOptions fn_create_sess_opts_ = nullptr;
    FnSetSessionLogSeverity fn_set_log_severity_ = nullptr;
    FnSetIntraOpThreads fn_set_intra_threads_ = nullptr;
    FnSetInterOpThreads fn_set_inter_threads_ = nullptr;
    FnCreateTensorWithData fn_create_tensor_ = nullptr;
    FnGetTensorMutableData fn_get_tensor_data_ = nullptr;
    FnCreateCpuMemoryInfo fn_create_cpu_mem_ = nullptr;
    FnReleaseEnv fn_release_env_ = nullptr;
    FnReleaseStatus fn_release_status_ = nullptr;
    FnReleaseMemoryInfo fn_release_mem_info_ = nullptr;
    FnReleaseSession fn_release_session_ = nullptr;
    FnReleaseValue fn_release_value_ = nullptr;
    FnReleaseSessionOptions fn_release_sess_opts_ = nullptr;
};

// ============================================================================
// Dynamic Sherpa-ONNX C API Streaming Bilingual Zipformer ASR (`LocalStreamingSherpaASR`)
// ============================================================================

class NativeStreamingSherpaASR {
public:
    using FnCreateRec = const SherpaOnnxOnlineRecognizer* (*)(const SherpaOnnxOnlineRecognizerConfig*);
    using FnDestroyRec = void (*)(const SherpaOnnxOnlineRecognizer*);
    using FnCreateStream = const SherpaOnnxOnlineStream* (*)(const SherpaOnnxOnlineRecognizer*);
    using FnDestroyStream = void (*)(const SherpaOnnxOnlineStream*);
    using FnAcceptWaveform = void (*)(const SherpaOnnxOnlineStream*, int32_t, const float*, int32_t);
    using FnInputFinished = void (*)(const SherpaOnnxOnlineStream*);
    using FnIsReady = int32_t (*)(const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*);
    using FnDecode = void (*)(const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*);
    using FnGetResult = const SherpaOnnxOnlineRecognizerResult* (*)(const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*);
    using FnDestroyResult = void (*)(const SherpaOnnxOnlineRecognizerResult*);

    std::atomic<bool> available {false};
    std::atomic<bool> streaming {false};

    NativeStreamingSherpaASR() {
        const std::string exe = executable_dir();
        const std::string sherpa_lib = first_existing_file({
            asset_override("SKYDIVE_SHERPA_DYLIB"),
            exe + "/SkydiveNeo.app/Contents/Frameworks/libsherpa-onnx-c-api.dylib",
            exe + "/../Frameworks/libsherpa-onnx-c-api.dylib",
            exe + "/Frameworks/libsherpa-onnx-c-api.dylib",
        });
        std::string mdir;
        for (const auto& cand_dir : std::vector<std::string>{
            asset_override("SKYDIVE_ASR_DIR"),
            exe + "/SkydiveNeo.app/Contents/Resources/models/sherpa_zh_en_int8",
            exe + "/../Resources/models/sherpa_zh_en_int8",
            exe + "/../../Resources/models/sherpa_zh_en_int8",
        }) {
            if (!cand_dir.empty() && file_exists_str(cand_dir + "/tokens.txt") &&
                file_exists_str(cand_dir + "/encoder-epoch-99-avg-1.int8.onnx")) {
                mdir = cand_dir;
                break;
            }
        }
        if (sherpa_lib.empty() || mdir.empty()) return;

        dylib_ = ::dlopen(sherpa_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dylib_) return;

        fn_create_rec_     = reinterpret_cast<FnCreateRec>(::dlsym(dylib_, "SherpaOnnxCreateOnlineRecognizer"));
        fn_destroy_rec_    = reinterpret_cast<FnDestroyRec>(::dlsym(dylib_, "SherpaOnnxDestroyOnlineRecognizer"));
        fn_create_stream_  = reinterpret_cast<FnCreateStream>(::dlsym(dylib_, "SherpaOnnxCreateOnlineStream"));
        fn_destroy_stream_ = reinterpret_cast<FnDestroyStream>(::dlsym(dylib_, "SherpaOnnxDestroyOnlineStream"));
        fn_accept_         = reinterpret_cast<FnAcceptWaveform>(::dlsym(dylib_, "SherpaOnnxOnlineStreamAcceptWaveform"));
        fn_input_fin_      = reinterpret_cast<FnInputFinished>(::dlsym(dylib_, "SherpaOnnxOnlineStreamInputFinished"));
        fn_is_ready_       = reinterpret_cast<FnIsReady>(::dlsym(dylib_, "SherpaOnnxIsOnlineStreamReady"));
        fn_decode_         = reinterpret_cast<FnDecode>(::dlsym(dylib_, "SherpaOnnxDecodeOnlineStream"));
        fn_get_result_     = reinterpret_cast<FnGetResult>(::dlsym(dylib_, "SherpaOnnxGetOnlineStreamResult"));
        fn_destroy_result_ = reinterpret_cast<FnDestroyResult>(::dlsym(dylib_, "SherpaOnnxDestroyOnlineRecognizerResult"));

        if (!fn_create_rec_ || !fn_destroy_rec_ || !fn_create_stream_ || !fn_destroy_stream_ ||
            !fn_accept_ || !fn_input_fin_ || !fn_is_ready_ || !fn_decode_ || !fn_get_result_ || !fn_destroy_result_) {
            return;
        }

        const std::string enc = mdir + "/encoder-epoch-99-avg-1.int8.onnx";
        const std::string dec = mdir + "/decoder-epoch-99-avg-1.onnx";
        const std::string joi = mdir + "/joiner-epoch-99-avg-1.int8.onnx";
        const std::string tok = mdir + "/tokens.txt";

        static constexpr const char kSingleCharHotwords[] =
            "上 :2.2\n下 :2.2\n左 :2.2\n右 :2.2\n停 :1.8\n退 :1.8\n回 :1.8\n开 :1.8\n关 :1.8\n好 :1.6\n对 :1.6\n行 :1.6\n";

        SherpaOnnxOnlineRecognizerConfig cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.feat_config.sample_rate = kTargetSR;
        cfg.feat_config.feature_dim = 80;
        cfg.model_config.transducer.encoder = enc.c_str();
        cfg.model_config.transducer.decoder = dec.c_str();
        cfg.model_config.transducer.joiner  = joi.c_str();
        cfg.model_config.tokens             = tok.c_str();
        cfg.model_config.num_threads        = 2;
        cfg.model_config.provider           = "cpu";
        cfg.model_config.debug              = 0;
        cfg.model_config.modeling_unit      = "cjkchar";
        cfg.decoding_method                 = "modified_beam_search";
        cfg.max_active_paths                = 4;
        cfg.blank_penalty                   = 2.4f;
        cfg.hotwords_buf                    = kSingleCharHotwords;
        cfg.hotwords_buf_size               = static_cast<int32_t>(sizeof(kSingleCharHotwords) - 1);
        cfg.hotwords_score                  = 1.8f;

        rec_ = fn_create_rec_(&cfg);
        if (!rec_) {
            cfg.hotwords_buf = nullptr;
            cfg.hotwords_buf_size = 0;
            cfg.model_config.modeling_unit = nullptr;
            rec_ = fn_create_rec_(&cfg);
        }
        if (!rec_) return;

        available.store(true);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    ~NativeStreamingSherpaASR() {
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            stop_worker_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        std::lock_guard<std::mutex> slk(stream_mtx_);
        if (stream_ && fn_destroy_stream_) {
            fn_destroy_stream_(stream_);
            stream_ = nullptr;
        }
        if (rec_ && fn_destroy_rec_) {
            fn_destroy_rec_(rec_);
            rec_ = nullptr;
        }
    }

    void on_vad_start(const std::vector<int16_t>& initial_pcm16) {
        if (!available.load()) return;
        streaming.store(true);
        {
            std::lock_guard<std::mutex> tlk(text_mtx_);
            latest_text_.clear();
        }
        fed_samples_ = initial_pcm16.size();
        std::lock_guard<std::mutex> lk(q_mtx_);
        q_.clear();
        q_.push_back({TaskKind::kStart, initial_pcm16});
        q_cv_.notify_one();
    }

    void on_vad_speech(const std::vector<int16_t>& full_pcm16) {
        if (!available.load()) return;
        // Push every ~80ms (1280 samples = 2560 bytes) of new audio for smooth streaming captions
        if (full_pcm16.size() < fed_samples_ + 1280) return;
        std::vector<int16_t> delta(full_pcm16.begin() + static_cast<std::ptrdiff_t>(fed_samples_), full_pcm16.end());
        fed_samples_ = full_pcm16.size();
        std::lock_guard<std::mutex> lk(q_mtx_);
        q_.push_back({TaskKind::kDelta, std::move(delta)});
        q_cv_.notify_one();
    }

    void on_vad_end_mark_stopped() {
        streaming.store(false);
    }

    void reset() {
        streaming.store(false);
        fed_samples_ = 0;
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            q_.clear();
        }
    }

    std::string current_text() const {
        std::lock_guard<std::mutex> tlk(text_mtx_);
        return latest_text_;
    }

    void set_display_text(const std::string& txt) {
        std::lock_guard<std::mutex> tlk(text_mtx_);
        latest_text_ = txt;
    }

    std::string finalize_utterance(const int16_t* pcm16, size_t n_samples) {
        streaming.store(false);
        if (!available.load() || !rec_ || !pcm16 || n_samples == 0) return "";

        // Wait for single-consumer worker thread to finish all queued kStart/kDelta tasks in strict FIFO order
        {
            std::unique_lock<std::mutex> lk(q_mtx_);
            idle_cv_.wait(lk, [this]() { return q_.empty() && !worker_busy_; });
        }

        auto trim_ws = [](std::string& s) {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\n' || s.front() == '\t')) {
                s.erase(s.begin());
            }
            while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\t')) {
                s.pop_back();
            }
        };

        std::string final_txt;
        {
            std::lock_guard<std::mutex> slk(stream_mtx_);
            if (stream_ && decoded_samples_ <= n_samples && decoded_samples_ > 0) {
                if (n_samples > decoded_samples_) {
                    decode_i16_locked(stream_, pcm16 + decoded_samples_, n_samples - decoded_samples_);
                }
                // 700ms tail zeros so Zipformer's 640ms right-context chunk always flushes trailing/monosyllabic words
                std::vector<float> tail_zeros(11200, 0.0f);
                fn_accept_(stream_, kTargetSR, tail_zeros.data(), static_cast<int32_t>(tail_zeros.size()));
                fn_input_fin_(stream_);
                while (fn_is_ready_(rec_, stream_)) {
                    fn_decode_(rec_, stream_);
                }
                final_txt = read_result_locked(stream_);
                fn_destroy_stream_(stream_);
                stream_ = nullptr;
                decoded_samples_ = 0;
            } else {
                if (stream_) {
                    fn_destroy_stream_(stream_);
                    stream_ = nullptr;
                }
                const SherpaOnnxOnlineStream* st = fn_create_stream_(rec_);
                if (st) {
                    decode_i16_locked(st, pcm16, n_samples);
                    std::vector<float> tail_zeros(11200, 0.0f);
                    fn_accept_(st, kTargetSR, tail_zeros.data(), static_cast<int32_t>(tail_zeros.size()));
                    fn_input_fin_(st);
                    while (fn_is_ready_(rec_, st)) {
                        fn_decode_(rec_, st);
                    }
                    final_txt = read_result_locked(st);
                    fn_destroy_stream_(st);
                }
                decoded_samples_ = 0;
            }

            trim_ws(final_txt);

            // Single-syllable / short-command pad + AGC rescue (`<= 3.0s`):
            // Streaming RNN-T chunks without 350ms clean left context + 800ms right context can suppress isolated
            // single characters like "上/下/左/右". Re-decode once with padded + RMS-leveled audio (~4ms on Apple Silicon).
            if (final_txt.empty() && n_samples <= static_cast<size_t>(kTargetSR * 3)) {
                double sum_sq = 0.0;
                for (size_t i = 0; i < n_samples; ++i) {
                    const double v = static_cast<double>(pcm16[i]) / 32768.0;
                    sum_sq += v * v;
                }
                const double rms = std::sqrt(sum_sq / static_cast<double>(n_samples));
                if (rms >= 0.0012) {
                    const float gain = static_cast<float>(std::clamp(0.09 / rms, 1.0, 6.0));
                    constexpr size_t kLeadPad = 5600;   // 350ms
                    constexpr size_t kTailPad = 12800;  // 800ms
                    std::vector<float> padded(kLeadPad + n_samples + kTailPad, 0.0f);
                    for (size_t i = 0; i < n_samples; ++i) {
                        const float v = (static_cast<float>(pcm16[i]) / 32768.0f) * gain;
                        padded[kLeadPad + i] = std::clamp(v, -0.95f, 0.95f);
                    }
                    const SherpaOnnxOnlineStream* st_rescue = fn_create_stream_(rec_);
                    if (st_rescue) {
                        fn_accept_(st_rescue, kTargetSR, padded.data(), static_cast<int32_t>(padded.size()));
                        fn_input_fin_(st_rescue);
                        while (fn_is_ready_(rec_, st_rescue)) {
                            fn_decode_(rec_, st_rescue);
                        }
                        final_txt = read_result_locked(st_rescue);
                        fn_destroy_stream_(st_rescue);
                        trim_ws(final_txt);
                    }
                }
            }
        }

        set_display_text(final_txt.empty() ? "[环境音/无文字，已过滤]" : final_txt);
        return final_txt;
    }

private:
    enum class TaskKind { kStart, kDelta };
    struct Task {
        TaskKind kind = TaskKind::kDelta;
        std::vector<int16_t> pcm;
    };

    void decode_i16_locked(const SherpaOnnxOnlineStream* st, const int16_t* s, size_t n) {
        if (!st || !s || n == 0) return;
        std::vector<float> f32(n);
        for (size_t i = 0; i < n; ++i) {
            f32[i] = static_cast<float>(s[i]) / 32768.0f;
        }
        fn_accept_(st, kTargetSR, f32.data(), static_cast<int32_t>(n));
        while (fn_is_ready_(rec_, st)) {
            fn_decode_(rec_, st);
        }
    }

    std::string read_result_locked(const SherpaOnnxOnlineStream* st) {
        if (!st) return "";
        const SherpaOnnxOnlineRecognizerResult* r = fn_get_result_(rec_, st);
        if (!r) return "";
        std::string txt = r->text ? r->text : "";
        fn_destroy_result_(r);
        return txt;
    }

    void execute_task(const Task& item) {
        std::string txt;
        {
            std::lock_guard<std::mutex> slk(stream_mtx_);
            if (item.kind == TaskKind::kStart) {
                if (stream_) {
                    fn_destroy_stream_(stream_);
                    stream_ = nullptr;
                }
                stream_ = fn_create_stream_(rec_);
                decoded_samples_ = 0;
                if (stream_ && !item.pcm.empty()) {
                    decode_i16_locked(stream_, item.pcm.data(), item.pcm.size());
                    decoded_samples_ = item.pcm.size();
                    txt = read_result_locked(stream_);
                }
            } else if (item.kind == TaskKind::kDelta) {
                if (stream_ && !item.pcm.empty()) {
                    decode_i16_locked(stream_, item.pcm.data(), item.pcm.size());
                    decoded_samples_ += item.pcm.size();
                    txt = read_result_locked(stream_);
                }
            }
        }
        if (!txt.empty()) {
            set_display_text(txt);
        }
    }

    void worker_loop() {
        for (;;) {
            Task item;
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                q_cv_.wait(lk, [this]() { return stop_worker_ || !q_.empty(); });
                if (stop_worker_) return;
                item = std::move(q_.front());
                q_.pop_front();
                worker_busy_ = true;
            }
            execute_task(item);
            {
                std::lock_guard<std::mutex> lk(q_mtx_);
                worker_busy_ = false;
            }
            idle_cv_.notify_all();
        }
    }

    void* dylib_ = nullptr;
    const SherpaOnnxOnlineRecognizer* rec_ = nullptr;
    const SherpaOnnxOnlineStream* stream_ = nullptr;
    size_t fed_samples_ = 0;
    size_t decoded_samples_ = 0;

    std::mutex stream_mtx_;
    mutable std::mutex text_mtx_;
    std::string latest_text_;

    std::mutex q_mtx_;
    std::condition_variable q_cv_;
    std::condition_variable idle_cv_;
    std::deque<Task> q_;
    bool worker_busy_ = false;
    bool stop_worker_ = false;
    std::thread worker_;

    FnCreateRec fn_create_rec_ = nullptr;
    FnDestroyRec fn_destroy_rec_ = nullptr;
    FnCreateStream fn_create_stream_ = nullptr;
    FnDestroyStream fn_destroy_stream_ = nullptr;
    FnAcceptWaveform fn_accept_ = nullptr;
    FnInputFinished fn_input_fin_ = nullptr;
    FnIsReady fn_is_ready_ = nullptr;
    FnDecode fn_decode_ = nullptr;
    FnGetResult fn_get_result_ = nullptr;
    FnDestroyResult fn_destroy_result_ = nullptr;
};

} // namespace

// ============================================================================
// Main Audio Processor: Exact C++20 Port of MicGainState + SileroVAD
// ============================================================================

struct SkydiveCppAudioProcessor {
    std::mutex mtx;

    NativeSileroVadV6 silero_vad;
    NativeStreamingSherpaASR sherpa_asr;

    // MicGainState parameters (`vad_frontend.py`)
    double base_indoor_gain = 2.2;
    bool enable_indoor_gain = true;
    double noise_floor_rms = 0.0014;
    bool has_noise_floor = false;
    int quiet_frames = 0;

    // Fallback speech-band DSP state (used only if ONNX file is unavailable)
    float sb_hpf_prev_x = 0.0f;
    float sb_hpf_prev_y = 0.0f;
    float sb_lpf_prev_z = 0.0f;
    std::deque<double> sb_rms_history;
    double sb_noise_floor_rms = 0.0012;
    bool has_sb_floor = false;
    double fallback_smoothed_prob = 0.0;

    // SileroVAD hysteresis & framing parameters
    double onset_threshold = 0.50;
    double offset_threshold = 0.24;
    int min_onset_frames = 3;    // 96ms = 3 x 32ms (supports crisp single-character commands like "上/下/左/右")
    int hangover_frames = 9;     // ~300ms (9 x 32ms = 288ms, preserves Chinese->English /k/ plosives & trailing syllables)
    int pre_roll_frames = 8;     // 256ms = 8 x 32ms
    int hangover_ms = 300;

    // System audio 16kHz ring buffer (max 80ms = 1280 samples)
    std::deque<int16_t> sys_ring;
    double last_sys_db = -60.0;
    double last_mic_db = -60.0;

    // Streaming VAD state (exact match to `SileroVAD`)
    std::vector<int16_t> pending_raw_16k;
    std::deque<std::vector<int16_t>> pre_pcm;
    std::vector<std::vector<int16_t>> onset_pcm;
    std::vector<int16_t> active_utterance;
    bool active = false;
    int onset_run = 0;
    int silent_frames = 0;
    int strong_voiced_frames = 0;
    double last_prob = 0.0;
    bool is_frame_voiced = false;

    // 56-bar (~3.6s, 2x32ms=64ms/bar) SkydiveHUD oscilloscope ring
    int bar_pair_count = 0;
    float bar_amp_acc = 0.0f;
    int bar_gated_acc = 0;
    std::deque<float> wave_bars;
    std::deque<int> wave_gated;

    SkydiveCppAudioProcessor() : wave_bars(56, 0.03f), wave_gated(56, 0) {}

    double effective_gain() const {
        if (!enable_indoor_gain) return 1.0;
        const double base = std::clamp(base_indoor_gain, kMinIndoorGain, kMaxIndoorGain);
        if (has_noise_floor && noise_floor_rms > 1e-6) {
            return std::min(base, std::max(1.0, kMaxPostGainFloorRms / noise_floor_rms));
        }
        return base;
    }

    void observe_quiet_frame(const float* raw_512) {
        double sq = 0.0;
        for (int i = 0; i < kSileroFrameSamples; ++i) {
            sq += static_cast<double>(raw_512[i]) * static_cast<double>(raw_512[i]);
        }
        const double raw_rms = std::sqrt(sq / static_cast<double>(kSileroFrameSamples));
        // Ignore digital-zero Bluetooth muted frames (< -72 dBFS), allow up to 0.08 for hot analog mics
        if (raw_rms < 0.00025 || raw_rms > 0.08) return;
        quiet_frames += 1;
        if (!has_noise_floor) {
            noise_floor_rms = raw_rms;
            has_noise_floor = true;
        } else {
            const double alpha = (quiet_frames < 25) ? 0.08 : 0.03;
            noise_floor_rms = (1.0 - alpha) * noise_floor_rms + alpha * raw_rms;
        }
    }

    // Exact port of `SileroVAD._push_ui_wave_frame` (`vad_frontend.py` lines 157-183)
    void push_ui_wave_frame(const float* gained_512, bool gated_now, int retro_mark_bars = 0) {
        double sq = 0.0;
        float peak = 0.0f;
        for (int i = 0; i < kSileroFrameSamples; ++i) {
            const float a = std::fabs(gained_512[i]);
            sq += static_cast<double>(a * a);
            if (a > peak) peak = a;
        }
        const double rms = std::sqrt(sq / static_cast<double>(kSileroFrameSamples));
        const double db = 20.0 * std::log10(std::max(1e-5, 0.65 * rms + 0.35 * static_cast<double>(peak)));
        const float amp_norm = static_cast<float>(std::clamp((db + 52.0) / 46.0, 0.03, 1.0));

        if (retro_mark_bars > 0) {
            const int n_m = std::min(static_cast<int>(wave_gated.size()), retro_mark_bars);
            for (int k = 1; k <= n_m; ++k) {
                wave_gated[wave_gated.size() - static_cast<size_t>(k)] = 1;
            }
        }

        bar_amp_acc = std::max(bar_amp_acc, amp_norm);
        if (gated_now || retro_mark_bars > 0) {
            bar_gated_acc = 1;
        }
        bar_pair_count += 1;
        if (bar_pair_count >= 2) {
            wave_bars.push_back(bar_amp_acc);
            if (wave_bars.size() > 56) wave_bars.pop_front();
            wave_gated.push_back(bar_gated_acc);
            if (wave_gated.size() > 56) wave_gated.pop_front();
            bar_pair_count = 0;
            bar_amp_acc = 0.0f;
            bar_gated_acc = 0;
        }
    }

    double fallback_speech_band_prob(const float* raw_512) {
        double sb_sq = 0.0;
        float sb_peak = 0.0f;
        for (int i = 0; i < kSileroFrameSamples; ++i) {
            const float x = raw_512[i];
            const float y_hp = 0.917f * (sb_hpf_prev_y + x - sb_hpf_prev_x);
            sb_hpf_prev_x = x;
            sb_hpf_prev_y = y_hp;
            const float z_bp = sb_lpf_prev_z + 0.57f * (y_hp - sb_lpf_prev_z);
            sb_lpf_prev_z = z_bp;
            sb_sq += static_cast<double>(z_bp * z_bp);
            sb_peak = std::max(sb_peak, std::fabs(z_bp));
        }
        const double sb_rms = std::sqrt(sb_sq / static_cast<double>(kSileroFrameSamples));
        if (sb_rms >= 0.00008 && sb_rms <= 0.12) {
            sb_rms_history.push_back(sb_rms);
            if (sb_rms_history.size() > 80) sb_rms_history.pop_front();
            std::vector<double> tmp(sb_rms_history.begin(), sb_rms_history.end());
            const size_t idx = std::min(tmp.size() - 1, tmp.size() / 5);
            std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(idx), tmp.end());
            const double p20 = std::clamp(tmp[idx], 0.00045, 0.060);
            if (!has_sb_floor) {
                sb_noise_floor_rms = p20;
                has_sb_floor = true;
            } else if (!active) {
                const double a = (p20 < sb_noise_floor_rms) ? 0.30 : 0.08;
                sb_noise_floor_rms = (1.0 - a) * sb_noise_floor_rms + a * p20;
            } else if (p20 < sb_noise_floor_rms) {
                sb_noise_floor_rms = 0.75 * sb_noise_floor_rms + 0.25 * p20;
            }
        }
        const double eff_floor = std::max(0.00045, has_sb_floor ? sb_noise_floor_rms : std::max(0.00045, sb_rms));
        const double sb_env = 0.74 * sb_rms + 0.26 * (static_cast<double>(sb_peak) * 0.45);
        const double snr_db = 20.0 * std::log10(std::max(1e-6, sb_env) / eff_floor);
        const double raw_p = 1.0 / (1.0 + std::exp(-(snr_db - 6.4) * 0.58));
        fallback_smoothed_prob = 0.64 * raw_p + 0.36 * fallback_smoothed_prob;
        return std::clamp(fallback_smoothed_prob, 0.0, 1.0);
    }

    void reset_vad_locked() {
        silero_vad.reset_state();
        sherpa_asr.reset();
        sys_ring.clear();
        last_sys_db = -60.0;
        pending_raw_16k.clear();
        pre_pcm.clear();
        onset_pcm.clear();
        active_utterance.clear();
        active = false;
        onset_run = 0;
        silent_frames = 0;
        strong_voiced_frames = 0;
        last_prob = 0.0;
        is_frame_voiced = false;
        fallback_smoothed_prob = 0.0;
    }

    int process_16k_chunk_locked(
        std::vector<int16_t>& pcm_16k,
        bool mix_system,
        SkydiveAudioProcessResult* out_res
    ) {
        std::memset(out_res, 0, sizeof(*out_res));
        if (pcm_16k.empty()) return 0;

        if (!mix_system) {
            if (!sys_ring.empty()) {
                sys_ring.clear();
            }
            last_sys_db = -60.0;
        } else if (!sys_ring.empty()) {
            const size_t avail = std::min(pcm_16k.size(), sys_ring.size());
            for (size_t i = 0; i < avail; ++i) {
                const int m = static_cast<int>(pcm_16k[i]);
                const int s = (static_cast<int>(sys_ring.front()) * 9) / 10;
                sys_ring.pop_front();
                pcm_16k[i] = static_cast<int16_t>(std::clamp(m + s, -32768, 32767));
            }
        }

        const double gain_now = effective_gain();
        const double gain_db = 20.0 * std::log10(std::max(1.0, gain_now));
        last_mic_db = std::min(0.0, compute_rms_dbfs_i16(pcm_16k.data(), pcm_16k.size()) + gain_db);

        // Apply current adaptive gain onto chunk_pcm16 for Push-to-Talk callers
        const size_t chunk_bytes = pcm_16k.size() * sizeof(int16_t);
        out_res->chunk_pcm16 = static_cast<uint8_t*>(std::malloc(chunk_bytes));
        if (out_res->chunk_pcm16) {
            auto* dst_i16 = reinterpret_cast<int16_t*>(out_res->chunk_pcm16);
            const float gf = static_cast<float>(gain_now);
            for (size_t i = 0; i < pcm_16k.size(); ++i) {
                const float sf = soft_limit_sample((static_cast<float>(pcm_16k[i]) / 32768.0f) * gf);
                dst_i16[i] = float_to_pcm16(sf);
            }
            out_res->chunk_pcm16_len = chunk_bytes;
        }

        pending_raw_16k.insert(pending_raw_16k.end(), pcm_16k.begin(), pcm_16k.end());

        int emitted_event = SKYDIVE_VAD_NONE;
        std::vector<int16_t> finalized_utterance;

        size_t offset = 0;
        while (offset + kSileroFrameSamples <= pending_raw_16k.size()) {
            const int16_t* raw_ptr = pending_raw_16k.data() + offset;
            offset += kSileroFrameSamples;

            float raw_512[kSileroFrameSamples];
            float gained_512[kSileroFrameSamples];
            std::vector<int16_t> gained_i16(kSileroFrameSamples);

            const float g = static_cast<float>(effective_gain());
            for (int i = 0; i < kSileroFrameSamples; ++i) {
                const float r = static_cast<float>(raw_ptr[i]) / 32768.0f;
                raw_512[i] = r;
                const float gs = enable_indoor_gain ? soft_limit_sample(r * g) : r;
                gained_512[i] = gs;
                gained_i16[static_cast<size_t>(i)] = float_to_pcm16(gs);
            }

            double prob = 0.0;
            if (!silero_vad.eval_32ms(gained_512, prob)) {
                prob = fallback_speech_band_prob(raw_512);
            }
            last_prob = prob;

            if (!active && prob < 0.15) {
                observe_quiet_frame(raw_512);
            }

            if (!active) {
                const bool voiced_onset = (prob >= onset_threshold);
                is_frame_voiced = voiced_onset;
                if (voiced_onset) {
                    onset_run += 1;
                    onset_pcm.push_back(gained_i16);
                    if (onset_run >= min_onset_frames) {
                        const int retro_frames = static_cast<int>(pre_pcm.size() + onset_pcm.size());
                        active = true;
                        silent_frames = 0;
                        strong_voiced_frames = onset_run;
                        active_utterance.clear();
                        for (const auto& pr : pre_pcm) {
                            active_utterance.insert(active_utterance.end(), pr.begin(), pr.end());
                        }
                        for (const auto& op : onset_pcm) {
                            active_utterance.insert(active_utterance.end(), op.begin(), op.end());
                        }
                        pre_pcm.clear();
                        onset_pcm.clear();
                        onset_run = 0;
                        push_ui_wave_frame(gained_512, true, std::max(1, retro_frames / 2));
                        sherpa_asr.on_vad_start(active_utterance);
                        emitted_event = SKYDIVE_VAD_START;
                    } else {
                        push_ui_wave_frame(gained_512, false);
                    }
                } else {
                    for (const auto& op : onset_pcm) {
                        pre_pcm.push_back(op);
                        while (static_cast<int>(pre_pcm.size()) > pre_roll_frames) {
                            pre_pcm.pop_front();
                        }
                    }
                    onset_pcm.clear();
                    onset_run = 0;
                    pre_pcm.push_back(gained_i16);
                    while (static_cast<int>(pre_pcm.size()) > pre_roll_frames) {
                        pre_pcm.pop_front();
                    }
                    push_ui_wave_frame(gained_512, false);
                }
            } else {
                const bool voiced_cont = (prob >= offset_threshold);
                is_frame_voiced = voiced_cont;
                active_utterance.insert(active_utterance.end(), gained_i16.begin(), gained_i16.end());
                push_ui_wave_frame(gained_512, voiced_cont || (silent_frames <= 5));

                if (prob >= onset_threshold) {
                    strong_voiced_frames += 1;
                }
                if (voiced_cont) {
                    silent_frames = 0;
                } else {
                    silent_frames += 1;
                }

                sherpa_asr.on_vad_speech(active_utterance);
                if (emitted_event == SKYDIVE_VAD_NONE) {
                    emitted_event = SKYDIVE_VAD_SPEECH;
                }

                const bool hit_max_len = active_utterance.size() >= static_cast<size_t>(kTargetSR * 22);
                if (silent_frames >= hangover_frames || hit_max_len) {
                    const int strong_cnt = strong_voiced_frames;
                    // Keep 240ms trailing cushion after last voiced frame so code-switched words ("Chrome") & trailing syllables ("浏览器") are never clipped
                    const int trim_samples = std::max(0, (hangover_ms - 240) * kTargetSR / 1000);
                    if (trim_samples > 0 && active_utterance.size() > static_cast<size_t>(4800 + trim_samples)) {
                        active_utterance.resize(active_utterance.size() - static_cast<size_t>(trim_samples));
                    }

                    active = false;
                    silent_frames = 0;
                    strong_voiced_frames = 0;
                    onset_run = 0;
                    onset_pcm.clear();
                    pre_pcm.clear();
                    sherpa_asr.on_vad_end_mark_stopped();

                    // Require >= 3 frames (96ms) of confident speech (`prob >= onset_threshold`) so crisp single-syllable commands pass reliably
                    if (strong_cnt >= std::min(3, min_onset_frames)) {
                        finalized_utterance = std::move(active_utterance);
                        emitted_event = SKYDIVE_VAD_END;
                    } else {
                        emitted_event = SKYDIVE_VAD_NONE;
                    }
                    active_utterance.clear();
                }
            }
        }

        if (offset > 0) {
            pending_raw_16k.erase(
                pending_raw_16k.begin(),
                pending_raw_16k.begin() + static_cast<std::ptrdiff_t>(offset)
            );
        }

        out_res->vad_event = emitted_event;
        out_res->vad_active = active ? 1 : 0;
        out_res->is_frame_voiced = is_frame_voiced ? 1 : 0;
        out_res->using_neural_silero = silero_vad.available ? 1 : 0;
        out_res->asr_available = sherpa_asr.available.load() ? 1 : 0;
        out_res->asr_streaming = sherpa_asr.streaming.load() ? 1 : 0;
        out_res->mic_db = last_mic_db;
        out_res->sys_db = last_sys_db;
        out_res->vad_prob = last_prob;
        out_res->effective_gain = effective_gain();

        const std::string cur_asr = sherpa_asr.current_text();
        if (!cur_asr.empty()) {
            std::snprintf(out_res->asr_text, sizeof(out_res->asr_text), "%s", cur_asr.c_str());
        }

        for (size_t i = 0; i < 56; ++i) {
            out_res->wave_bars[i] = i < wave_bars.size() ? wave_bars[i] : 0.03f;
            out_res->wave_gated[i] = i < wave_gated.size() ? wave_gated[i] : 0;
        }

        const std::vector<int16_t>* utt_src = nullptr;
        if (emitted_event == SKYDIVE_VAD_END && !finalized_utterance.empty()) {
            utt_src = &finalized_utterance;
        } else if ((emitted_event == SKYDIVE_VAD_START || emitted_event == SKYDIVE_VAD_SPEECH) && !active_utterance.empty()) {
            utt_src = &active_utterance;
        }

        if (utt_src && !utt_src->empty()) {
            const size_t ub = utt_src->size() * sizeof(int16_t);
            out_res->utterance_pcm16 = static_cast<uint8_t*>(std::malloc(ub));
            if (out_res->utterance_pcm16) {
                std::memcpy(out_res->utterance_pcm16, utt_src->data(), ub);
                out_res->utterance_pcm16_len = ub;
            }
            if (emitted_event == SKYDIVE_VAD_END) {
                downsample_bars_i16(utt_src->data(), utt_src->size(), out_res->utterance_bars, 36);
            }
        }
        return 0;
    }
};

extern "C" {

SkydiveCppAudioProcessorHandle skydive_audio_create(
    double indoor_gain,
    double onset_threshold,
    double offset_threshold,
    int min_speech_ms,
    int hangover_ms,
    int pre_roll_ms
) {
    auto* p = new SkydiveCppAudioProcessor();
    skydive_audio_configure(p, indoor_gain, onset_threshold, offset_threshold, min_speech_ms, hangover_ms, pre_roll_ms, 1);
    return p;
}

void skydive_audio_destroy(SkydiveCppAudioProcessorHandle handle) {
    delete handle;
}

void skydive_audio_configure(
    SkydiveCppAudioProcessorHandle handle,
    double indoor_gain,
    double onset_threshold,
    double offset_threshold,
    int min_speech_ms,
    int hangover_ms,
    int pre_roll_ms,
    int enable_indoor_gain
) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->mtx);
    handle->base_indoor_gain = std::clamp(indoor_gain, kMinIndoorGain, kMaxIndoorGain);
    handle->enable_indoor_gain = (enable_indoor_gain != 0);
    handle->onset_threshold = std::clamp(onset_threshold, 0.15, 0.95);
    handle->offset_threshold = std::clamp(offset_threshold, 0.10, handle->onset_threshold);
    handle->min_onset_frames = std::max(2, (min_speech_ms + 31) / 32);
    handle->hangover_ms = std::clamp(hangover_ms, 96, 800);
    // Floor division guarantees hangover_ms <= 200 never rounds up above 200ms (`192 / 32 = 6`)
    handle->hangover_frames = std::max(3, handle->hangover_ms / 32);
    handle->pre_roll_frames = std::max(3, (pre_roll_ms + 31) / 32);
}

void skydive_audio_reset(SkydiveCppAudioProcessorHandle handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->mtx);
    handle->reset_vad_locked();
}

int skydive_audio_is_using_silero(SkydiveCppAudioProcessorHandle handle) {
    if (!handle) return 0;
    return handle->silero_vad.available ? 1 : 0;
}

int skydive_audio_is_asr_available(SkydiveCppAudioProcessorHandle handle) {
    if (!handle) return 0;
    return handle->sherpa_asr.available.load() ? 1 : 0;
}

int skydive_audio_finalize_asr(
    SkydiveCppAudioProcessorHandle handle,
    const char* /*stream_id*/,
    const uint8_t* pcm16_bytes,
    size_t pcm16_len,
    char* out_text,
    size_t out_cap
) {
    if (out_text && out_cap > 0) out_text[0] = '\0';
    if (!handle || !pcm16_bytes || pcm16_len < 2) return 0;
    if (!handle->sherpa_asr.available.load()) return 0;

    const std::string txt = handle->sherpa_asr.finalize_utterance(
        reinterpret_cast<const int16_t*>(pcm16_bytes),
        pcm16_len / sizeof(int16_t)
    );
    if (out_text && out_cap > 0) {
        std::snprintf(out_text, out_cap, "%s", txt.c_str());
    }
    return static_cast<int>(txt.size());
}

void skydive_audio_push_system_f32(
    SkydiveCppAudioProcessorHandle handle,
    const float* samples,
    int num_frames,
    int channels,
    int interleaved,
    int src_rate
) {
    if (!handle || !samples || num_frames <= 0) return;
    std::vector<float> mono;
    extract_mono_f32(samples, num_frames, channels, interleaved, mono);
    std::vector<int16_t> pcm16;
    resample_mono_f32_to_16k(mono.data(), static_cast<int>(mono.size()), src_rate, pcm16);
    if (pcm16.empty()) return;

    std::lock_guard<std::mutex> lk(handle->mtx);
    handle->last_sys_db = compute_rms_dbfs_i16(pcm16.data(), pcm16.size());
    constexpr size_t kMaxRingSamples = (kTargetSR * 80) / 1000;
    for (int16_t v : pcm16) {
        handle->sys_ring.push_back(v);
    }
    while (handle->sys_ring.size() > kMaxRingSamples) {
        handle->sys_ring.pop_front();
    }
}

void skydive_audio_push_system_i16(
    SkydiveCppAudioProcessorHandle handle,
    const int16_t* samples,
    int num_frames,
    int channels,
    int src_rate
) {
    if (!handle || !samples || num_frames <= 0) return;
    const int ch = std::max(1, channels);
    std::vector<float> mono(static_cast<size_t>(num_frames));
    const float inv = 1.0f / (32768.0f * static_cast<float>(ch));
    for (int i = 0; i < num_frames; ++i) {
        int acc = 0;
        for (int c = 0; c < ch; ++c) acc += samples[i * ch + c];
        mono[static_cast<size_t>(i)] = static_cast<float>(acc) * inv;
    }
    skydive_audio_push_system_f32(handle, mono.data(), num_frames, 1, 1, src_rate);
}

int skydive_audio_process_mic_f32(
    SkydiveCppAudioProcessorHandle handle,
    const float* samples,
    int num_frames,
    int channels,
    int interleaved,
    int src_rate,
    int mix_system_audio,
    SkydiveAudioProcessResult* out_result
) {
    if (!handle || !samples || num_frames <= 0 || !out_result) return -1;
    std::vector<float> mono;
    extract_mono_f32(samples, num_frames, channels, interleaved, mono);
    std::vector<int16_t> pcm16;
    resample_mono_f32_to_16k(mono.data(), static_cast<int>(mono.size()), src_rate, pcm16);

    std::lock_guard<std::mutex> lk(handle->mtx);
    return handle->process_16k_chunk_locked(pcm16, mix_system_audio != 0, out_result);
}

int skydive_audio_process_mic_i16(
    SkydiveCppAudioProcessorHandle handle,
    const int16_t* samples,
    int num_frames,
    int channels,
    int src_rate,
    int mix_system_audio,
    SkydiveAudioProcessResult* out_result
) {
    if (!handle || !samples || num_frames <= 0 || !out_result) return -1;
    const int ch = std::max(1, channels);
    std::vector<float> mono(static_cast<size_t>(num_frames));
    const float inv = 1.0f / (32768.0f * static_cast<float>(ch));
    for (int i = 0; i < num_frames; ++i) {
        int acc = 0;
        for (int c = 0; c < ch; ++c) acc += samples[i * ch + c];
        mono[static_cast<size_t>(i)] = static_cast<float>(acc) * inv;
    }
    std::vector<int16_t> pcm16;
    resample_mono_f32_to_16k(mono.data(), num_frames, src_rate, pcm16);

    std::lock_guard<std::mutex> lk(handle->mtx);
    return handle->process_16k_chunk_locked(pcm16, mix_system_audio != 0, out_result);
}

void skydive_audio_result_free(SkydiveAudioProcessResult* res) {
    if (!res) return;
    if (res->chunk_pcm16) {
        std::free(res->chunk_pcm16);
        res->chunk_pcm16 = nullptr;
    }
    if (res->utterance_pcm16) {
        std::free(res->utterance_pcm16);
        res->utterance_pcm16 = nullptr;
    }
    res->chunk_pcm16_len = 0;
    res->utterance_pcm16_len = 0;
}

} // extern "C"
