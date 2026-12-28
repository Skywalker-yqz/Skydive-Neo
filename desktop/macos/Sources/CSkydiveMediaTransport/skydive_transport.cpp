#include "skydive_media_transport.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static const char kB64Table[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string fast_base64_encode(const uint8_t* data, size_t len) {
    if (!data || len == 0) return {};
    const size_t out_len = 4 * ((len + 2) / 3);
    std::string out(out_len, '\0');
    char* dst = out.data();
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        *dst++ = kB64Table[(v >> 18) & 0x3F];
        *dst++ = kB64Table[(v >> 12) & 0x3F];
        *dst++ = kB64Table[(v >> 6) & 0x3F];
        *dst++ = kB64Table[v & 0x3F];
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        *dst++ = kB64Table[(v >> 18) & 0x3F];
        *dst++ = kB64Table[(v >> 12) & 0x3F];
        *dst++ = '=';
        *dst++ = '=';
    } else if (rem == 2) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8);
        *dst++ = kB64Table[(v >> 18) & 0x3F];
        *dst++ = kB64Table[(v >> 12) & 0x3F];
        *dst++ = kB64Table[(v >> 6) & 0x3F];
        *dst++ = '=';
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

int parse_acked_bytes_from_json(const uint8_t* data, size_t len, int fallback) {
    if (!data || len == 0) return fallback;
    std::string s(reinterpret_cast<const char*>(data), len);
    const auto pos = s.find("\"acked_bytes\"");
    if (pos == std::string::npos) return fallback;
    const auto colon = s.find(':', pos);
    if (colon == std::string::npos) return fallback;
    size_t idx = colon + 1;
    while (idx < s.size() && (s[idx] == ' ' || s[idx] == '\t')) ++idx;
    if (idx >= s.size() || (s[idx] < '0' || s[idx] > '9')) return fallback;
    return std::atoi(s.c_str() + idx);
}

struct SocketLane {
    std::mutex mtx;
    int fd = -1;

    void close_locked() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    ~SocketLane() {
        close_locked();
    }
};

int connect_low_latency_socket(const std::string& host, int port, int timeout_ms, std::string& err_out) {
    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    char port_str[16];
    std::snprintf(port_str, sizeof(port_str), "%d", port);

    struct addrinfo* res = nullptr;
    int gai = ::getaddrinfo(host.c_str(), port_str, &hints, &res);
    if (gai != 0 || !res) {
        err_out = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
        return -1;
    }

    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        int s = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (s < 0) continue;

        int flags = ::fcntl(s, F_GETFL, 0);
        ::fcntl(s, F_SETFL, flags | O_NONBLOCK);

        int rc = ::connect(s, p->ai_addr, p->ai_addrlen);
        if (rc < 0 && errno != EINPROGRESS) {
            ::close(s);
            continue;
        }
        if (rc != 0) {
            struct pollfd pfd {};
            pfd.fd = s;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, timeout_ms > 0 ? timeout_ms : 5000);
            if (pr <= 0) {
                ::close(s);
                continue;
            }
            int so_err = 0;
            socklen_t slen = sizeof(so_err);
            if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
                ::close(s);
                continue;
            }
        }
        ::fcntl(s, F_SETFL, flags); // restore blocking mode

        int one = 1;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        int buf_sz = 524288;
        ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
        ::setsockopt(s, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));

        int eff_to = timeout_ms > 0 ? timeout_ms : 60000;
        struct timeval tv {};
        tv.tv_sec = eff_to / 1000;
        tv.tv_usec = (eff_to % 1000) * 1000;
        ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        sock = s;
        break;
    }
    ::freeaddrinfo(res);
    if (sock < 0 && err_out.empty()) {
        err_out = "Unable to connect TCP socket to " + host + ":" + port_str;
    }
    return sock;
}

bool send_all_iov3(
    int fd,
    const void* hdr,
    size_t hdr_len,
    const void* b1,
    size_t b1_len,
    const void* b2,
    size_t b2_len
) {
    struct iovec iov[3];
    int iovcnt = 0;
    if (hdr && hdr_len > 0) {
        iov[iovcnt].iov_base = const_cast<void*>(hdr);
        iov[iovcnt].iov_len = hdr_len;
        ++iovcnt;
    }
    if (b1 && b1_len > 0) {
        iov[iovcnt].iov_base = const_cast<void*>(b1);
        iov[iovcnt].iov_len = b1_len;
        ++iovcnt;
    }
    if (b2 && b2_len > 0) {
        iov[iovcnt].iov_base = const_cast<void*>(b2);
        iov[iovcnt].iov_len = b2_len;
        ++iovcnt;
    }
    int idx = 0;
    while (idx < iovcnt) {
        ssize_t n = ::writev(fd, &iov[idx], iovcnt - idx);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        size_t rem = static_cast<size_t>(n);
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            ++idx;
        }
        if (idx < iovcnt && rem > 0) {
            iov[idx].iov_base = static_cast<char*>(iov[idx].iov_base) + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return true;
}

bool send_all_iov(int fd, const void* hdr, size_t hdr_len, const void* body, size_t body_len) {
    return send_all_iov3(fd, hdr, hdr_len, body, body_len, nullptr, 0);
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool read_http11_response(int fd, int& out_status, std::vector<uint8_t>& out_body, std::string& err_out) {
    std::vector<uint8_t> buf;
    buf.reserve(16384);
    uint8_t tmp[16384];
    ssize_t hdr_end = -1;

    while (hdr_end < 0) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            err_out = "EOF or socket error reading HTTP/1.1 response header";
            return false;
        }
        buf.insert(buf.end(), tmp, tmp + n);
        for (size_t i = 0; i + 3 < buf.size(); ++i) {
            if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
                hdr_end = static_cast<ssize_t>(i);
                break;
            }
        }
        if (buf.size() > 262144 && hdr_end < 0) {
            err_out = "HTTP/1.1 response header exceeded 256KB";
            return false;
        }
    }

    std::string hdr_str(reinterpret_cast<const char*>(buf.data()), static_cast<size_t>(hdr_end));
    size_t sp1 = hdr_str.find(' ');
    if (sp1 == std::string::npos) {
        err_out = "Malformed HTTP status line";
        return false;
    }
    out_status = std::atoi(hdr_str.c_str() + sp1 + 1);

    long long content_len = -1;
    bool chunked = false;
    size_t line_start = hdr_str.find("\r\n");
    while (line_start != std::string::npos) {
        line_start += 2;
        size_t line_end = hdr_str.find("\r\n", line_start);
        std::string line = (line_end == std::string::npos)
                               ? hdr_str.substr(line_start)
                               : hdr_str.substr(line_start, line_end - line_start);
        auto colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = line.substr(0, colon);
            for (char& c : k) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            std::string v = line.substr(colon + 1);
            size_t vs = 0;
            while (vs < v.size() && (v[vs] == ' ' || v[vs] == '\t')) ++vs;
            v = v.substr(vs);
            if (k == "content-length") {
                content_len = std::atoll(v.c_str());
            } else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
                chunked = true;
            }
        }
        line_start = line_end;
    }

    const size_t body_offset = static_cast<size_t>(hdr_end) + 4;
    out_body.assign(buf.begin() + static_cast<std::ptrdiff_t>(body_offset), buf.end());

    if (chunked) {
        std::vector<uint8_t> raw_stream = std::move(out_body);
        out_body.clear();
        size_t pos = 0;
        while (true) {
            size_t crlf = std::string::npos;
            for (size_t i = pos; i + 1 < raw_stream.size(); ++i) {
                if (raw_stream[i] == '\r' && raw_stream[i + 1] == '\n') {
                    crlf = i;
                    break;
                }
            }
            if (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    err_out = "EOF in chunked HTTP body";
                    return false;
                }
                raw_stream.insert(raw_stream.end(), tmp, tmp + n);
                continue;
            }
            size_t chunk_sz = 0;
            for (size_t i = pos; i < crlf; ++i) {
                if (raw_stream[i] == ';') break;
                int hv = hex_val(static_cast<char>(raw_stream[i]));
                if (hv >= 0) chunk_sz = (chunk_sz << 4) | static_cast<size_t>(hv);
            }
            pos = crlf + 2;
            while (raw_stream.size() < pos + chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    err_out = "EOF reading chunk payload";
                    return false;
                }
                raw_stream.insert(raw_stream.end(), tmp, tmp + n);
            }
            if (chunk_sz == 0) break;
            out_body.insert(out_body.end(),
                            raw_stream.begin() + static_cast<std::ptrdiff_t>(pos),
                            raw_stream.begin() + static_cast<std::ptrdiff_t>(pos + chunk_sz));
            pos += chunk_sz + 2;
        }
        return true;
    }

    if (content_len >= 0) {
        const size_t target = static_cast<size_t>(content_len);
        out_body.reserve(target);
        while (out_body.size() < target) {
            const size_t want = std::min<size_t>(sizeof(tmp), target - out_body.size());
            ssize_t n = ::recv(fd, tmp, want, 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                err_out = "EOF reading Content-Length body";
                return false;
            }
            out_body.insert(out_body.end(), tmp, tmp + n);
        }
        if (out_body.size() > target) {
            out_body.resize(target);
        }
    }
    return true;
}

struct ScreenPreEncodeJob {
    std::string session_id;
    std::string frame_id;
    std::vector<uint8_t> jpeg;
};

struct AudioPreStreamJob {
    std::string session_id;
    std::string stream_id;
    std::string lang;
    std::vector<uint8_t> pcm16_delta;
    int offset_bytes = 0;
};

} // namespace

struct SkydiveCppTransport {
    std::mutex cfg_mtx;
    std::string host;
    int port = 18710;
    int timeout_ms = 60000;

    SocketLane lanes[3];

    // Background Screen Pre-Encode Coalescer (keeps ONLY latest screen frame!)
    std::mutex screen_q_mtx;
    std::condition_variable screen_q_cv;
    std::condition_variable screen_idle_cv;
    bool has_pending_screen = false;
    bool screen_inflight = false;
    ScreenPreEncodeJob pending_screen;
    std::string last_pre_encoded_frame_id;
    std::thread screen_worker;

    // Background Audio Delta Pre-Streamer (strictly ordered byte offsets!)
    std::mutex audio_q_mtx;
    std::condition_variable audio_q_cv;
    std::condition_variable audio_idle_cv;
    bool audio_inflight = false;
    std::deque<AudioPreStreamJob> audio_queue;
    std::unordered_map<std::string, int> acked_audio_bytes;
    std::thread audio_worker;

    std::atomic<bool> shutting_down{false};

    SkydiveCppTransport(const char* h, int p, int to_ms)
        : host(h ? h : "127.0.0.1"), port(p > 0 ? p : 18710), timeout_ms(to_ms > 0 ? to_ms : 60000) {
        screen_worker = std::thread([this]() { this->run_screen_worker(); });
        audio_worker = std::thread([this]() { this->run_audio_worker(); });
    }

    ~SkydiveCppTransport() {
        shutting_down.store(true);
        screen_q_cv.notify_all();
        audio_q_cv.notify_all();
        if (screen_worker.joinable()) screen_worker.join();
        if (audio_worker.joinable()) audio_worker.join();
    }

    void snapshot_endpoint(std::string& h_out, int& p_out, int& to_out) {
        std::lock_guard<std::mutex> lk(cfg_mtx);
        h_out = host;
        p_out = port;
        to_out = timeout_ms;
    }

    int execute_http_iov2(
        int lane_idx,
        const std::string& hdr,
        const uint8_t* b1,
        size_t b1_len,
        const uint8_t* b2,
        size_t b2_len,
        SkydiveHttpResponse* out_resp
    ) {
        if (out_resp) {
            std::memset(out_resp, 0, sizeof(*out_resp));
        }
        if (lane_idx < 0 || lane_idx > 2) lane_idx = 0;

        std::string cur_host;
        int cur_port = 18710;
        int cur_to = 60000;
        snapshot_endpoint(cur_host, cur_port, cur_to);

        const auto t0 = std::chrono::steady_clock::now();
        SocketLane& lane = lanes[lane_idx];
        std::lock_guard<std::mutex> lk(lane.mtx);

        std::string last_err;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (lane.fd < 0) {
                lane.fd = connect_low_latency_socket(cur_host, cur_port, cur_to, last_err);
                if (lane.fd < 0) continue;
            }
            if (!send_all_iov3(lane.fd, hdr.data(), hdr.size(), b1, b1_len, b2, b2_len)) {
                last_err = "writev failed on keep-alive socket";
                lane.close_locked();
                continue;
            }
            int status = 0;
            std::vector<uint8_t> resp_body;
            if (!read_http11_response(lane.fd, status, resp_body, last_err)) {
                lane.close_locked();
                continue;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (out_resp) {
                out_resp->status_code = status;
                out_resp->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!resp_body.empty()) {
                    out_resp->body = static_cast<uint8_t*>(std::malloc(resp_body.size() + 1));
                    if (out_resp->body) {
                        std::memcpy(out_resp->body, resp_body.data(), resp_body.size());
                        out_resp->body[resp_body.size()] = 0;
                        out_resp->body_len = resp_body.size();
                    }
                }
            }
            return status;
        }

        const auto t1 = std::chrono::steady_clock::now();
        if (out_resp) {
            out_resp->status_code = -1;
            out_resp->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::snprintf(out_resp->error_msg, sizeof(out_resp->error_msg), "%s", last_err.c_str());
        }
        return -1;
    }

    int execute_http(
        int lane_idx,
        const std::string& hdr,
        const uint8_t* body,
        size_t body_len,
        SkydiveHttpResponse* out_resp
    ) {
        return execute_http_iov2(lane_idx, hdr, body, body_len, nullptr, 0, out_resp);
    }

    void run_screen_worker() {
        while (!shutting_down.load()) {
            ScreenPreEncodeJob job;
            {
                std::unique_lock<std::mutex> lk(screen_q_mtx);
                screen_q_cv.wait(lk, [this]() { return shutting_down.load() || has_pending_screen; });
                if (shutting_down.load()) break;
                job = std::move(pending_screen);
                has_pending_screen = false;
                if (job.frame_id == last_pre_encoded_frame_id) {
                    screen_idle_cv.notify_all();
                    continue;
                }
                screen_inflight = true;
            }

            std::string h;
            int p = 18710, to = 60000;
            snapshot_endpoint(h, p, to);
            char bin_hdr[640];
            int bhlen = std::snprintf(
                bin_hdr,
                sizeof(bin_hdr),
                "POST /v1/duplex/pre_encode_screen_bin HTTP/1.1\r\n"
                "Host: %s:%d\r\n"
                "Connection: keep-alive\r\n"
                "Content-Type: image/jpeg\r\n"
                "X-Session-Id: %s\r\n"
                "X-Frame-Id: %s\r\n"
                "Content-Length: %zu\r\n\r\n",
                h.c_str(),
                p,
                job.session_id.c_str(),
                job.frame_id.c_str(),
                job.jpeg.size()
            );
            SkydiveHttpResponse resp {};
            int code = execute_http(
                SKYDIVE_LANE_SCREEN,
                std::string(bin_hdr, static_cast<size_t>(bhlen)),
                job.jpeg.data(),
                job.jpeg.size(),
                &resp
            );
            if (code == 404) {
                skydive_http_response_free(&resp);
                std::string b64 = fast_base64_encode(job.jpeg.data(), job.jpeg.size());
                std::string payload;
                payload.reserve(b64.size() + 128);
                payload += "{\"session_id\":\"";
                payload += json_escape(job.session_id);
                payload += "\",\"frame_id\":\"";
                payload += json_escape(job.frame_id);
                payload += "\",\"screenshot\":\"";
                payload += b64;
                payload += "\"}";
                char hdr_buf[512];
                int hlen = std::snprintf(
                    hdr_buf,
                    sizeof(hdr_buf),
                    "POST /v1/duplex/pre_encode_screen HTTP/1.1\r\n"
                    "Host: %s:%d\r\n"
                    "Connection: keep-alive\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: %zu\r\n\r\n",
                    h.c_str(),
                    p,
                    payload.size()
                );
                code = execute_http(
                    SKYDIVE_LANE_SCREEN,
                    std::string(hdr_buf, static_cast<size_t>(hlen)),
                    reinterpret_cast<const uint8_t*>(payload.data()),
                    payload.size(),
                    &resp
                );
            }
            skydive_http_response_free(&resp);
            {
                std::lock_guard<std::mutex> lk(screen_q_mtx);
                if (code == 200) {
                    last_pre_encoded_frame_id = job.frame_id;
                }
                screen_inflight = false;
            }
            screen_idle_cv.notify_all();
        }
    }

    void run_audio_worker() {
        while (!shutting_down.load()) {
            AudioPreStreamJob job;
            {
                std::unique_lock<std::mutex> lk(audio_q_mtx);
                audio_q_cv.wait(lk, [this]() { return shutting_down.load() || !audio_queue.empty(); });
                if (shutting_down.load()) break;
                job = std::move(audio_queue.front());
                audio_queue.pop_front();
                int cur_acked = acked_audio_bytes[job.stream_id];
                if (cur_acked != job.offset_bytes) {
                    if (audio_queue.empty()) audio_idle_cv.notify_all();
                    continue;
                }
                audio_inflight = true;
            }

            std::string h;
            int p = 18710, to = 60000;
            snapshot_endpoint(h, p, to);
            char bin_hdr[640];
            int bhlen = std::snprintf(
                bin_hdr,
                sizeof(bin_hdr),
                "POST /v1/duplex/pre_stream_audio_bin HTTP/1.1\r\n"
                "Host: %s:%d\r\n"
                "Connection: keep-alive\r\n"
                "Content-Type: application/octet-stream\r\n"
                "X-Session-Id: %s\r\n"
                "X-Stream-Id: %s\r\n"
                "X-Offset-Bytes: %d\r\n"
                "X-Lang: %s\r\n"
                "Content-Length: %zu\r\n\r\n",
                h.c_str(),
                p,
                job.session_id.c_str(),
                job.stream_id.c_str(),
                job.offset_bytes,
                job.lang.c_str(),
                job.pcm16_delta.size()
            );
            SkydiveHttpResponse resp {};
            int code = execute_http(
                SKYDIVE_LANE_AUDIO,
                std::string(bin_hdr, static_cast<size_t>(bhlen)),
                job.pcm16_delta.data(),
                job.pcm16_delta.size(),
                &resp
            );
            if (code == 404) {
                skydive_http_response_free(&resp);
                std::string b64 = fast_base64_encode(job.pcm16_delta.data(), job.pcm16_delta.size());
                std::string payload;
                payload.reserve(b64.size() + 192);
                payload += "{\"session_id\":\"";
                payload += json_escape(job.session_id);
                payload += "\",\"stream_id\":\"";
                payload += json_escape(job.stream_id);
                payload += "\",\"pcm16_delta_b64\":\"";
                payload += b64;
                payload += "\",\"offset_bytes\":";
                payload += std::to_string(job.offset_bytes);
                payload += ",\"lang\":\"";
                payload += json_escape(job.lang);
                payload += "\"}";
                char hdr_buf[512];
                int hlen = std::snprintf(
                    hdr_buf,
                    sizeof(hdr_buf),
                    "POST /v1/duplex/pre_stream_audio HTTP/1.1\r\n"
                    "Host: %s:%d\r\n"
                    "Connection: keep-alive\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: %zu\r\n\r\n",
                    h.c_str(),
                    p,
                    payload.size()
                );
                code = execute_http(
                    SKYDIVE_LANE_AUDIO,
                    std::string(hdr_buf, static_cast<size_t>(hlen)),
                    reinterpret_cast<const uint8_t*>(payload.data()),
                    payload.size(),
                    &resp
                );
            }
            if (code == 200) {
                int new_acked = parse_acked_bytes_from_json(
                    resp.body,
                    resp.body_len,
                    job.offset_bytes + static_cast<int>(job.pcm16_delta.size())
                );
                std::lock_guard<std::mutex> lk(audio_q_mtx);
                acked_audio_bytes[job.stream_id] = new_acked;
                audio_inflight = false;
            } else {
                std::lock_guard<std::mutex> lk(audio_q_mtx);
                audio_inflight = false;
            }
            skydive_http_response_free(&resp);
            audio_idle_cv.notify_all();
        }
    }
};

extern "C" {

SkydiveCppTransportHandle skydive_transport_create(const char* host, int port, int timeout_ms) {
    return new SkydiveCppTransport(host, port, timeout_ms);
}

void skydive_transport_destroy(SkydiveCppTransportHandle handle) {
    delete handle;
}

void skydive_transport_set_endpoint(SkydiveCppTransportHandle handle, const char* host, int port, int timeout_ms) {
    if (!handle) return;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(handle->cfg_mtx);
        std::string nh = host ? host : "127.0.0.1";
        int np = port > 0 ? port : 18710;
        if (nh != handle->host || np != handle->port) {
            handle->host = nh;
            handle->port = np;
            changed = true;
        }
        if (timeout_ms > 0) handle->timeout_ms = timeout_ms;
    }
    if (changed) {
        for (int i = 0; i < 3; ++i) {
            std::lock_guard<std::mutex> lk(handle->lanes[i].mtx);
            handle->lanes[i].close_locked();
        }
    }
}

int skydive_transport_get_json(
    SkydiveCppTransportHandle handle,
    int lane,
    const char* path,
    SkydiveHttpResponse* out_resp
) {
    if (!handle || !path) return -1;
    std::string h;
    int p = 18710, to = 60000;
    handle->snapshot_endpoint(h, p, to);
    char hdr_buf[512];
    int n = std::snprintf(
        hdr_buf,
        sizeof(hdr_buf),
        "GET %s HTTP/1.1\r\n"
        "Host: %s:%d\r\n"
        "Connection: keep-alive\r\n"
        "Accept: application/json\r\n\r\n",
        path,
        h.c_str(),
        p
    );
    return handle->execute_http(lane, std::string(hdr_buf, static_cast<size_t>(n)), nullptr, 0, out_resp);
}

int skydive_transport_post_json(
    SkydiveCppTransportHandle handle,
    int lane,
    const char* path,
    const uint8_t* json_utf8,
    size_t json_len,
    SkydiveHttpResponse* out_resp
) {
    if (!handle || !path) return -1;
    std::string h;
    int p = 18710, to = 60000;
    handle->snapshot_endpoint(h, p, to);
    char hdr_buf[512];
    int n = std::snprintf(
        hdr_buf,
        sizeof(hdr_buf),
        "POST %s HTTP/1.1\r\n"
        "Host: %s:%d\r\n"
        "Connection: keep-alive\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n\r\n",
        path,
        h.c_str(),
        p,
        json_len
    );
    return handle->execute_http(lane, std::string(hdr_buf, static_cast<size_t>(n)), json_utf8, json_len, out_resp);
}

int skydive_transport_post_binary_step(
    SkydiveCppTransportHandle handle,
    const char* extra_headers,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len,
    SkydiveHttpResponse* out_resp
) {
    if (!handle) return -1;
    std::string h;
    int p = 18710, to = 60000;
    handle->snapshot_endpoint(h, p, to);
    std::string hdr;
    hdr.reserve(512);
    hdr += "POST /v1/duplex/step_live_bin HTTP/1.1\r\n";
    hdr += "Host: " + h + ":" + std::to_string(p) + "\r\n";
    hdr += "Connection: keep-alive\r\n";
    hdr += "Content-Type: image/jpeg\r\n";
    if (extra_headers && extra_headers[0] != '\0') {
        hdr += extra_headers;
        if (hdr.size() < 2 || hdr.substr(hdr.size() - 2) != "\r\n") {
            hdr += "\r\n";
        }
    }
    hdr += "Content-Length: " + std::to_string(jpeg_len) + "\r\n\r\n";
    return handle->execute_http(SKYDIVE_LANE_MAIN, hdr, jpeg_bytes, jpeg_len, out_resp);
}

int skydive_transport_post_binary_voice_step(
    SkydiveCppTransportHandle handle,
    const char* extra_headers,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len,
    const uint8_t* pcm16_bytes,
    size_t pcm16_len,
    SkydiveHttpResponse* out_resp
) {
    if (!handle) return -1;
    std::string h;
    int p = 18710, to = 60000;
    handle->snapshot_endpoint(h, p, to);
    const size_t eff_jpeg = (jpeg_bytes && jpeg_len > 0) ? jpeg_len : 0;
    const size_t eff_pcm = (pcm16_bytes && pcm16_len > 0) ? pcm16_len : 0;
    std::string hdr;
    hdr.reserve(768);
    hdr += "POST /v1/duplex/step_live_bin HTTP/1.1\r\n";
    hdr += "Host: " + h + ":" + std::to_string(p) + "\r\n";
    hdr += "Connection: keep-alive\r\n";
    hdr += "Content-Type: application/octet-stream\r\n";
    hdr += "X-Jpeg-Length: " + std::to_string(eff_jpeg) + "\r\n";
    hdr += "X-Pcm16-Length: " + std::to_string(eff_pcm) + "\r\n";
    if (extra_headers && extra_headers[0] != '\0') {
        hdr += extra_headers;
        if (hdr.size() < 2 || hdr.substr(hdr.size() - 2) != "\r\n") {
            hdr += "\r\n";
        }
    }
    hdr += "Content-Length: " + std::to_string(eff_jpeg + eff_pcm) + "\r\n\r\n";
    return handle->execute_http_iov2(
        SKYDIVE_LANE_MAIN,
        hdr,
        eff_jpeg > 0 ? jpeg_bytes : nullptr,
        eff_jpeg,
        eff_pcm > 0 ? pcm16_bytes : nullptr,
        eff_pcm,
        out_resp
    );
}

void skydive_transport_enqueue_pre_encode_screen(
    SkydiveCppTransportHandle handle,
    const char* session_id,
    const char* frame_id,
    const uint8_t* jpeg_bytes,
    size_t jpeg_len
) {
    if (!handle || !session_id || !frame_id || !jpeg_bytes || jpeg_len == 0) return;
    {
        std::lock_guard<std::mutex> lk(handle->screen_q_mtx);
        if (handle->last_pre_encoded_frame_id == frame_id) return;
        handle->pending_screen.session_id = session_id;
        handle->pending_screen.frame_id = frame_id;
        handle->pending_screen.jpeg.assign(jpeg_bytes, jpeg_bytes + jpeg_len);
        handle->has_pending_screen = true;
    }
    handle->screen_q_cv.notify_one();
}

void skydive_transport_get_last_pre_encoded_frame(
    SkydiveCppTransportHandle handle,
    char* out_frame_id,
    size_t cap
) {
    if (!out_frame_id || cap == 0) return;
    out_frame_id[0] = '\0';
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->screen_q_mtx);
    std::snprintf(out_frame_id, cap, "%s", handle->last_pre_encoded_frame_id.c_str());
}

void skydive_transport_clear_pre_encoded_frame(SkydiveCppTransportHandle handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->screen_q_mtx);
    handle->last_pre_encoded_frame_id.clear();
    handle->has_pending_screen = false;
}

void skydive_transport_enqueue_pre_stream_audio(
    SkydiveCppTransportHandle handle,
    const char* session_id,
    const char* stream_id,
    const char* lang,
    const uint8_t* pcm16_delta,
    size_t pcm16_len,
    int offset_bytes
) {
    if (!handle || !session_id || !stream_id || !pcm16_delta || pcm16_len == 0) return;
    {
        std::lock_guard<std::mutex> lk(handle->audio_q_mtx);
        if (offset_bytes == 0 && handle->acked_audio_bytes.find(stream_id) == handle->acked_audio_bytes.end()) {
            handle->acked_audio_bytes[stream_id] = 0;
        }
        AudioPreStreamJob job;
        job.session_id = session_id;
        job.stream_id = stream_id;
        job.lang = lang ? lang : "zh";
        job.pcm16_delta.assign(pcm16_delta, pcm16_delta + pcm16_len);
        job.offset_bytes = offset_bytes;
        handle->audio_queue.push_back(std::move(job));
    }
    handle->audio_q_cv.notify_one();
}

int skydive_transport_get_acked_audio_bytes(
    SkydiveCppTransportHandle handle,
    const char* stream_id
) {
    if (!handle || !stream_id) return 0;
    std::lock_guard<std::mutex> lk(handle->audio_q_mtx);
    auto it = handle->acked_audio_bytes.find(stream_id);
    return (it != handle->acked_audio_bytes.end()) ? it->second : 0;
}

void skydive_transport_reset_audio_stream(
    SkydiveCppTransportHandle handle,
    const char* stream_id
) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(handle->audio_q_mtx);
    if (stream_id && stream_id[0] != '\0') {
        handle->acked_audio_bytes.erase(stream_id);
    } else {
        handle->acked_audio_bytes.clear();
        handle->audio_queue.clear();
    }
}

void skydive_transport_warm_lanes(SkydiveCppTransportHandle handle) {
    if (!handle) return;
    std::string cur_host;
    int cur_port = 18710, cur_to = 60000;
    handle->snapshot_endpoint(cur_host, cur_port, cur_to);
    for (int i = 0; i < 3; ++i) {
        SocketLane& lane = handle->lanes[i];
        std::lock_guard<std::mutex> lk(lane.mtx);
        if (lane.fd < 0) {
            std::string err;
            lane.fd = connect_low_latency_socket(cur_host, cur_port, std::min(cur_to, 3000), err);
        }
    }
}

void skydive_transport_flush_inflight_prestreams(
    SkydiveCppTransportHandle handle,
    int max_wait_ms
) {
    if (!handle) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms > 0 ? max_wait_ms : 2000);
    {
        std::unique_lock<std::mutex> lk(handle->screen_q_mtx);
        handle->screen_idle_cv.wait_until(lk, deadline, [handle]() {
            return (!handle->has_pending_screen && !handle->screen_inflight) || handle->shutting_down.load();
        });
    }
    {
        std::unique_lock<std::mutex> lk(handle->audio_q_mtx);
        handle->audio_idle_cv.wait_until(lk, deadline, [handle]() {
            return (handle->audio_queue.empty() && !handle->audio_inflight) || handle->shutting_down.load();
        });
    }
}

void skydive_http_response_free(SkydiveHttpResponse* resp) {
    if (!resp) return;
    if (resp->body) {
        std::free(resp->body);
        resp->body = nullptr;
    }
    resp->body_len = 0;
}

int skydive_base64_encode_alloc(
    const uint8_t* src,
    size_t src_len,
    char** out_b64,
    size_t* out_b64_len
) {
    if (!out_b64 || !out_b64_len) return -1;
    std::string enc = fast_base64_encode(src, src_len);
    char* buf = static_cast<char*>(std::malloc(enc.size() + 1));
    if (!buf) return -1;
    if (!enc.empty()) std::memcpy(buf, enc.data(), enc.size());
    buf[enc.size()] = '\0';
    *out_b64 = buf;
    *out_b64_len = enc.size();
    return 0;
}

void skydive_buffer_free(void* ptr) {
    if (ptr) std::free(ptr);
}

} // extern "C"
