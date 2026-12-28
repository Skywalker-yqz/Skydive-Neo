#include "skydive_media_transport.h"

#include <Accelerate/Accelerate.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int kGridW = 96;
constexpr int kGridH = 60;
constexpr int kGridSize = kGridW * kGridH;

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void sample_bgra_luma_grid_96x60(
    const uint8_t* bgra,
    int src_w,
    int src_h,
    int stride,
    uint8_t out_grid[kGridSize]
) {
    for (int gy = 0; gy < kGridH; ++gy) {
        const int y0 = (gy * src_h) / kGridH;
        const int y1 = std::min(src_h - 1, ((gy + 1) * src_h) / kGridH);
        const int ym = (y0 + y1) >> 1;
        const uint8_t* row = bgra + static_cast<size_t>(ym) * static_cast<size_t>(stride);
        for (int gx = 0; gx < kGridW; ++gx) {
            const int x0 = (gx * src_w) / kGridW;
            const int x1 = std::min(src_w - 1, ((gx + 1) * src_w) / kGridW);
            const int xm = (x0 + x1) >> 1;
            const uint8_t* px = row + (xm << 2);
            // BT.601 integer luma from BGRA: Y = (29*B + 150*G + 77*R) >> 8
            const uint32_t b = px[0];
            const uint32_t g = px[1];
            const uint32_t r = px[2];
            out_grid[gy * kGridW + gx] = static_cast<uint8_t>((29U * b + 150U * g + 77U * r) >> 8);
        }
    }
}

bool encode_bgra_to_jpeg(
    const uint8_t* bgra_data,
    int width,
    int height,
    int row_bytes,
    int quality_pct,
    std::vector<uint8_t>& out_jpeg
) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return false;

    CFDataRef raw_cf = CFDataCreateWithBytesNoCopy(
        kCFAllocatorDefault,
        bgra_data,
        static_cast<CFIndex>(row_bytes) * static_cast<CFIndex>(height),
        kCFAllocatorNull
    );
    if (!raw_cf) {
        CGColorSpaceRelease(cs);
        return false;
    }

    CGDataProviderRef provider = CGDataProviderCreateWithCFData(raw_cf);
    const CGBitmapInfo bmp_info =
        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Little) |
        static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedFirst);

    CGImageRef cg_img = CGImageCreate(
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        8,
        32,
        static_cast<size_t>(row_bytes),
        cs,
        bmp_info,
        provider,
        nullptr,
        false,
        kCGRenderingIntentDefault
    );

    CGDataProviderRelease(provider);
    CFRelease(raw_cf);
    CGColorSpaceRelease(cs);
    if (!cg_img) return false;

    CFMutableDataRef dst_data = CFDataCreateMutable(kCFAllocatorDefault, 0);
    if (!dst_data) {
        CGImageRelease(cg_img);
        return false;
    }

    CFStringRef jpeg_uti = CFSTR("public.jpeg");
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(dst_data, jpeg_uti, 1, nullptr);
    if (!dest) {
        CFRelease(dst_data);
        CGImageRelease(cg_img);
        return false;
    }

    const double q = std::clamp(quality_pct, 25, 100) / 100.0;
    CFNumberRef q_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &q);
    const void* keys[1] = { kCGImageDestinationLossyCompressionQuality };
    const void* vals[1] = { q_num };
    CFDictionaryRef props = CFDictionaryCreate(
        kCFAllocatorDefault,
        keys,
        vals,
        1,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks
    );

    CGImageDestinationAddImage(dest, cg_img, props);
    const bool ok = CGImageDestinationFinalize(dest);

    CFRelease(props);
    CFRelease(q_num);
    CFRelease(dest);
    CGImageRelease(cg_img);

    if (ok) {
        const CFIndex len = CFDataGetLength(dst_data);
        const UInt8* ptr = CFDataGetBytePtr(dst_data);
        if (len > 0 && ptr) {
            out_jpeg.assign(ptr, ptr + len);
        }
    }
    CFRelease(dst_data);
    return ok && !out_jpeg.empty();
}

} // namespace

struct SkydiveCppVideoGate {
    std::mutex mtx;
    double diff_threshold = 1.5;
    double heartbeat_sec = 2.0;
    double last_kept_ts = -1e9;
    bool has_prev = false;
    uint32_t seq = 0;
    uint8_t prev_grid[kGridSize] {};
    std::vector<uint8_t> scaled_buf;
};

extern "C" {

SkydiveCppVideoGateHandle skydive_video_gate_create(double diff_threshold, double heartbeat_sec) {
    auto* h = new SkydiveCppVideoGate();
    h->diff_threshold = diff_threshold > 0.05 ? diff_threshold : 1.5;
    h->heartbeat_sec = heartbeat_sec > 0.1 ? heartbeat_sec : 2.0;
    return h;
}

void skydive_video_gate_destroy(SkydiveCppVideoGateHandle handle) {
    delete handle;
}

void skydive_video_gate_configure(SkydiveCppVideoGateHandle handle, double diff_threshold, double heartbeat_sec) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->mtx);
    if (diff_threshold > 0.05) handle->diff_threshold = diff_threshold;
    if (heartbeat_sec > 0.1) handle->heartbeat_sec = heartbeat_sec;
}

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
) {
    if (!handle || !bgra_base || src_w <= 0 || src_h <= 0 || bytes_per_row < src_w * 4 || !out_frame) {
        return -1;
    }
    std::memset(out_frame, 0, sizeof(*out_frame));
    const auto t0 = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lk(handle->mtx);

    uint8_t cur_grid[kGridSize];
    sample_bgra_luma_grid_96x60(bgra_base, src_w, src_h, bytes_per_row, cur_grid);

    int out_w = src_w;
    int out_h = src_h;
    const int eff_max_edge = max_edge > 128 ? max_edge : 1280;
    const int longest = std::max(src_w, src_h);
    if (longest > eff_max_edge) {
        const double scale = static_cast<double>(eff_max_edge) / static_cast<double>(longest);
        out_w = std::max(2, static_cast<int>(std::lround(src_w * scale)) & ~1);
        out_h = std::max(2, static_cast<int>(std::lround(src_h * scale)) & ~1);
    }

    double mean_diff = 255.0;
    bool changed = true;
    int min_gx = kGridW, min_gy = kGridH, max_gx = -1, max_gy = -1;

    if (handle->has_prev) {
        uint64_t diff_sum = 0;
        for (int gy = 0; gy < kGridH; ++gy) {
            for (int gx = 0; gx < kGridW; ++gx) {
                const int idx = gy * kGridW + gx;
                const int d = std::abs(static_cast<int>(cur_grid[idx]) - static_cast<int>(handle->prev_grid[idx]));
                diff_sum += static_cast<uint64_t>(d);
                if (d >= 8) {
                    min_gx = std::min(min_gx, gx);
                    min_gy = std::min(min_gy, gy);
                    max_gx = std::max(max_gx, gx);
                    max_gy = std::max(max_gy, gy);
                }
            }
        }
        mean_diff = static_cast<double>(diff_sum) / static_cast<double>(kGridSize);
        changed = (mean_diff >= handle->diff_threshold);
    }

    const bool heartbeat_due = (timestamp_sec - handle->last_kept_ts) >= handle->heartbeat_sec;
    const bool keep = (force_keep != 0) || (!handle->has_prev) || changed || heartbeat_due;

    out_frame->diff_score = mean_diff;
    out_frame->changed = changed ? 1 : 0;
    out_frame->width = out_w;
    out_frame->height = out_h;

    if (!keep) {
        const auto t1 = std::chrono::steady_clock::now();
        out_frame->kept = 0;
        out_frame->seq = handle->seq;
        out_frame->encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return 0;
    }

    std::memcpy(handle->prev_grid, cur_grid, kGridSize);
    handle->has_prev = true;
    handle->last_kept_ts = timestamp_sec;
    handle->seq += 1;

    if (max_gx >= min_gx && max_gy >= min_gy) {
        const int bx0 = (min_gx * out_w) / kGridW;
        const int by0 = (min_gy * out_h) / kGridH;
        const int bx1 = ((max_gx + 1) * out_w) / kGridW;
        const int by1 = ((max_gy + 1) * out_h) / kGridH;
        out_frame->changed_bbox[0] = bx0;
        out_frame->changed_bbox[1] = by0;
        out_frame->changed_bbox[2] = std::max(1, bx1 - bx0);
        out_frame->changed_bbox[3] = std::max(1, by1 - by0);
    } else {
        out_frame->changed_bbox[0] = 0;
        out_frame->changed_bbox[1] = 0;
        out_frame->changed_bbox[2] = out_w;
        out_frame->changed_bbox[3] = out_h;
    }

    const uint8_t* enc_ptr = bgra_base;
    int enc_row_bytes = bytes_per_row;

    if (out_w != src_w || out_h != src_h) {
        const size_t dst_stride = static_cast<size_t>(out_w) * 4;
        const size_t needed = dst_stride * static_cast<size_t>(out_h);
        if (handle->scaled_buf.size() < needed) {
            handle->scaled_buf.resize(needed);
        }
        vImage_Buffer src_vimg {
            const_cast<uint8_t*>(bgra_base),
            static_cast<vImagePixelCount>(src_h),
            static_cast<vImagePixelCount>(src_w),
            static_cast<size_t>(bytes_per_row)
        };
        vImage_Buffer dst_vimg {
            handle->scaled_buf.data(),
            static_cast<vImagePixelCount>(out_h),
            static_cast<vImagePixelCount>(out_w),
            dst_stride
        };
        vImage_Error verr = vImageScale_ARGB8888(&src_vimg, &dst_vimg, nullptr, kvImageNoFlags);
        if (verr == kvImageNoError) {
            enc_ptr = handle->scaled_buf.data();
            enc_row_bytes = static_cast<int>(dst_stride);
        } else {
            out_w = src_w;
            out_h = src_h;
            out_frame->width = out_w;
            out_frame->height = out_h;
        }
    }

    std::vector<uint8_t> jpeg;
    if (!encode_bgra_to_jpeg(enc_ptr, out_w, out_h, enc_row_bytes, jpeg_quality, jpeg)) {
        return -1;
    }

    const uint64_t hash64 = fnv1a_64(jpeg.data(), jpeg.size());
    std::snprintf(
        out_frame->frame_id,
        sizeof(out_frame->frame_id),
        "f%u_%010llx",
        handle->seq,
        static_cast<unsigned long long>(hash64 & 0xFFFFFFFFFFULL)
    );

    out_frame->jpeg_bytes = static_cast<uint8_t*>(std::malloc(jpeg.size()));
    if (!out_frame->jpeg_bytes) return -1;
    std::memcpy(out_frame->jpeg_bytes, jpeg.data(), jpeg.size());
    out_frame->jpeg_len = jpeg.size();
    out_frame->kept = 1;
    out_frame->seq = handle->seq;

    const auto t1 = std::chrono::steady_clock::now();
    out_frame->encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

void skydive_encoded_frame_free(SkydiveEncodedFrame* frame) {
    if (!frame) return;
    if (frame->jpeg_bytes) {
        std::free(frame->jpeg_bytes);
        frame->jpeg_bytes = nullptr;
    }
    frame->jpeg_len = 0;
}

} // extern "C"
