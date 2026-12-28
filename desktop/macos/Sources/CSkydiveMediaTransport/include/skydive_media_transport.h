#ifndef SKYDIVE_MEDIA_TRANSPORT_H
#define SKYDIVE_MEDIA_TRANSPORT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. High-Speed Triple-Lane TCP_NODELAY Keep-Alive Transport
// ============================================================================

typedef struct SkydiveCppTransport* SkydiveCppTransportHandle;

enum {
    SKYDIVE_LANE_MAIN   = 0,
    SKYDIVE_LANE_SCREEN = 1,
    SKYDIVE_LANE_AUDIO  = 2
};

typedef struct {
    int status_code;
    uint8_t* body;
    size_t body_len;
    double elapsed_ms;
    char error_msg[256];
} SkydiveHttpResponse;

SkydiveCppTransportHandle skydive_transport_create(const char* host, int port, int timeout_ms);
void skydive_transport_destroy(SkydiveCppTransportHandle handle);
void skydive_transport_set_endpoint(SkydiveCppTransportHandle handle, const char* host, int port, int timeout_ms);

int skydive_transport_get_json(
    SkydiveCppTransportHandle handle,
    int lane,
    const char* path,
    SkydiveHttpResponse* out_resp
);

int skydive_transport_post_json(
    SkydiveCppTransportHandle handle,
    int lane,
    const char* path,
    const uint8_t* json_utf8,
    size_t json_len,
    SkydiveHttpResponse* out_resp
);

int skydive_transport_post_binary_step(
    SkydiveCppTransportHandle handle,
    const char* extra_headers,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len,
    SkydiveHttpResponse* out_resp
);

int skydive_transport_post_binary_voice_step(
    SkydiveCppTransportHandle handle,
    const char* extra_headers,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len,
    const uint8_t* pcm16_bytes,
    size_t pcm16_len,
    SkydiveHttpResponse* out_resp
);

void skydive_transport_enqueue_pre_encode_screen(
    SkydiveCppTransportHandle handle,
    const char* session_id,
    const char* frame_id,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len
);

void skydive_transport_get_last_pre_encoded_frame(
    SkydiveCppTransportHandle handle,
    char* out_frame_id,
    size_t cap
);

void skydive_transport_clear_pre_encoded_frame(SkydiveCppTransportHandle handle);

void skydive_transport_enqueue_pre_stream_audio(
    SkydiveCppTransportHandle handle,
    const char* session_id,
    const char* stream_id,
    const char* lang,
    const uint8_t* pcm16_delta,
    size_t pcm16_len,
    int offset_bytes
);

int skydive_transport_get_acked_audio_bytes(
    SkydiveCppTransportHandle handle,
    const char* stream_id
);

void skydive_transport_reset_audio_stream(
    SkydiveCppTransportHandle handle,
    const char* stream_id
);

void skydive_transport_warm_lanes(SkydiveCppTransportHandle handle);

void skydive_transport_flush_inflight_prestreams(
    SkydiveCppTransportHandle handle,
    int max_wait_ms
);

void skydive_http_response_free(SkydiveHttpResponse* resp);

int skydive_base64_encode_alloc(
    const uint8_t* src,
    size_t src_len,
    char** out_b64,
    size_t* out_b64_len
);

void skydive_buffer_free(void* ptr);

// ============================================================================
// 2. C++ Accelerated Video Downscaler + 96x60 Luma ChangeGate + JPEG Encoder
// ============================================================================

typedef struct SkydiveCppVideoGate* SkydiveCppVideoGateHandle;

typedef struct {
    int kept;
    int changed;
    uint32_t seq;
    int width;
    int height;
    double diff_score;
    double encode_ms;
    int changed_bbox[4]; // x, y, w, h in output pixel coordinates
    char frame_id[48];
    uint8_t* jpeg_bytes;
    size_t jpeg_len;
} SkydiveEncodedFrame;

SkydiveCppVideoGateHandle skydive_video_gate_create(double diff_threshold, double heartbeat_sec);
void skydive_video_gate_destroy(SkydiveCppVideoGateHandle handle);
void skydive_video_gate_configure(SkydiveCppVideoGateHandle handle, double diff_threshold, double heartbeat_sec);

int skydive_video_gate_process_bgra(
    SkydiveCppVideoGateHandle handle,
    const uint8_t* bgra_base,
    int src_w,
    int src_h,
    int bytes_per_row,
    int max_edge,
    int jpeg_quality,
    double timestamp_sec,
    int force_keep,
    SkydiveEncodedFrame* out_frame
);

void skydive_encoded_frame_free(SkydiveEncodedFrame* frame);

// ============================================================================
// 3. C++ Accelerated 16kHz Audio Resampler, System-Audio Mixer & Adaptive VAD
// ============================================================================

typedef struct SkydiveCppAudioProcessor* SkydiveCppAudioProcessorHandle;

enum {
    SKYDIVE_VAD_NONE   = 0,
    SKYDIVE_VAD_START  = 1,
    SKYDIVE_VAD_SPEECH = 2,
    SKYDIVE_VAD_END    = 3
};

typedef struct {
    int vad_event;
    int vad_active;
    int is_frame_voiced;
    int using_neural_silero;
    int asr_available;
    int asr_streaming;
    double mic_db;
    double sys_db;
    double vad_prob;
    double effective_gain;
    float wave_bars[56];
    int wave_gated[56];
    char asr_text[512];
    uint8_t* chunk_pcm16;
    size_t chunk_pcm16_len;
    uint8_t* utterance_pcm16;
    size_t utterance_pcm16_len;
    float utterance_bars[36];
} SkydiveAudioProcessResult;

SkydiveCppAudioProcessorHandle skydive_audio_create(
    double indoor_gain,
    double onset_threshold,
    double offset_threshold,
    int min_speech_ms,
    int hangover_ms,
    int pre_roll_ms
);

void skydive_audio_destroy(SkydiveCppAudioProcessorHandle handle);

void skydive_audio_configure(
    SkydiveCppAudioProcessorHandle handle,
    double indoor_gain,
    double onset_threshold,
    double offset_threshold,
    int min_speech_ms,
    int hangover_ms,
    int pre_roll_ms,
    int enable_indoor_gain
);

void skydive_audio_reset(SkydiveCppAudioProcessorHandle handle);

int skydive_audio_is_using_silero(SkydiveCppAudioProcessorHandle handle);
int skydive_audio_is_asr_available(SkydiveCppAudioProcessorHandle handle);

int skydive_audio_finalize_asr(
    SkydiveCppAudioProcessorHandle handle,
    const char* stream_id,
    const uint8_t* pcm16_bytes,
    size_t pcm16_len,
    char* out_text,
    size_t out_cap
);

void skydive_audio_push_system_f32(
    SkydiveCppAudioProcessorHandle handle,
    const float* samples,
    int num_frames,
    int channels,
    int interleaved,
    int src_rate
);

void skydive_audio_push_system_i16(
    SkydiveCppAudioProcessorHandle handle,
    const int16_t* samples,
    int num_frames,
    int channels,
    int src_rate
);

int skydive_audio_process_mic_f32(
    SkydiveCppAudioProcessorHandle handle,
    const float* samples,
    int num_frames,
    int channels,
    int interleaved,
    int src_rate,
    int mix_system_audio,
    SkydiveAudioProcessResult* out_result
);

int skydive_audio_process_mic_i16(
    SkydiveCppAudioProcessorHandle handle,
    const int16_t* samples,
    int num_frames,
    int channels,
    int src_rate,
    int mix_system_audio,
    SkydiveAudioProcessResult* out_result
);

void skydive_audio_result_free(SkydiveAudioProcessResult* res);

#ifdef __cplusplus
}
#endif

#endif // SKYDIVE_MEDIA_TRANSPORT_H
