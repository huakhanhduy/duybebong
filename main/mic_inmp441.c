#include "mic_inmp441.h"
#include "audio_dsp.h"
#include "net_stream.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/stream_buffer.h"
#include "freertos/semphr.h"

#include "esp_log.h"
#include "esp_timer.h"
#include "driver/i2s_std.h"

#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "lwip/netdb.h"

static const char *TAG = "MIC_INMP441";

/* ============================================================================
 * CAU HINH KHUNG AM THANH & BO NHO TOI UU CHO ESP32-C3 (CHI ~28 KB DRAM)
 * ============================================================================ */
#define FRAME_SAMPLES               320     // 20 ms @ 16 kHz
#define FRAME_BYTES_PCM16           (FRAME_SAMPLES * sizeof(int16_t))  // 640 bytes
#define PREROLL_FRAMES              15      // 300 ms pre-roll (~9.6 KB) giu tron phu am dau cau
#define MAX_UTTERANCE_FRAMES        170     // Toi da 3.4 giay (khop cua so 3.6s cua CRNN)
#define SILENCE_HOLD_FRAMES         28      // 560 ms im lang -> ket thuc cau noi gon gang
#define MIN_SPEECH_FRAMES           20      // 400 ms toi thieu -> bo qua tieng go ban / ho / click ngan
#define ONSET_CONFIRM_FRAMES        4       // 80 ms lien tiep vuot nguong moi kich hoat VAD
#define POST_UTT_COOLDOWN_MS        900     // Nghi 0.9s sau moi cau de tranh cat doi & nhan lenh MUTE tu loa
#define STREAM_BUF_BYTES            16384   // 16 KB (~512 ms dem: 300ms pre-roll + 212ms headroom TCP)

/* ============================================================================
 * TRANG THAI NOI BO (Toan bo chuoi loc HPF90 + Notch50 + NLMS AEC + Wiener256
 * nam gon trong audio_dsp.c de de kiem chung & do luong ERLE / NR truc tiep!)
 * ============================================================================ */
static i2s_chan_handle_t s_rx_chan = NULL;
static StreamBufferHandle_t s_stream_buf = NULL;
static SemaphoreHandle_t s_cfg_mutex = NULL;
static TaskHandle_t s_stream_task_handle = NULL;

static mic_inmp441_callbacks_t s_cbs = {0};

static net_endpoint_t s_server_ep = {0};
static volatile bool s_started = false;
static volatile bool s_mic_enabled = true;
static volatile bool s_mic_hw_detected = false;
static volatile mic_sensitivity_t s_sensitivity = MIC_SENS_BALANCED;
static volatile int64_t s_mute_until_us = 0;

static volatile bool s_utt_active = false;
static volatile bool s_utt_eof = false;
static volatile bool s_utt_abort = false;
static volatile bool s_stream_busy = false;
static volatile float s_noise_floor_rms = 0.0025f;
static volatile float s_last_rms = 0.0f;
static volatile float s_agc_gain = 4.5f;
static volatile uint32_t s_utt_seq = 0;

static int16_t s_preroll_ring[PREROLL_FRAMES][FRAME_SAMPLES];
static int s_preroll_head = 0;
static int s_preroll_count = 0;

// Dat cac mang dem lon o vung static (tranh tran stack cua task FreeRTOS!)
static int32_t s_raw_i2s[FRAME_SAMPLES];
static float s_filt_buf[FRAME_SAMPLES];
static int16_t s_pcm16_buf[FRAME_SAMPLES];
static uint8_t s_http_chunk_buf[1280];
static char s_http_resp_buf[3072];

/* ============================================================================
 * CONG CU HO TRO CAU HINH & TRANG THAI
 * ============================================================================ */
static const char *sens_to_str(mic_sensitivity_t s)
{
    switch (s) {
    case MIC_SENS_LOW:      return "noisy";
    case MIC_SENS_HIGH:     return "sensitive";
    default:                return "balanced";
    }
}

void mic_inmp441_publish_status_now(void)
{
    if (!s_cbs.on_status_publish) {
        return;
    }
    net_endpoint_t ep_copy = {0};
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        ep_copy = s_server_ep;
        xSemaphoreGive(s_cfg_mutex);
    } else {
        ep_copy = s_server_ep;
    }
    char server_str[128] = {0};
    net_format_url(&ep_copy, server_str, sizeof(server_str));

    float nf = s_noise_floor_rms;
    float nf_db = 20.0f * log10f(nf > 1e-6f ? nf : 1e-6f);
    float rms = s_last_rms;
    float rms_db = 20.0f * log10f(rms > 1e-6f ? rms : 1e-6f);

    audio_dsp_stats_t dsp = {0};
    audio_dsp_get_stats(&dsp);

    char payload[460];
    snprintf(payload, sizeof(payload),
             "{\"hw\":\"INMP441\",\"detected\":%s,\"enabled\":%s,\"speaking\":%s,\"sensitivity\":\"%s\","
             "\"noise_db\":%.1f,\"rms_db\":%.1f,\"agc_gain\":%.1f,"
             "\"dsp\":{\"sr\":%d,\"bits\":\"24->16\",\"hpf_hz\":90,\"wiener\":%s,\"wiener_nr_db\":%.1f,"
             "\"aec\":%s,\"aec_erle_db\":%.1f,\"preroll_ms\":%d,\"postroll_ms\":%d,\"clip_guard\":%lu},"
             "\"server\":\"%s\",\"seq\":%lu}",
             s_mic_hw_detected ? "true" : "false",
             s_mic_enabled ? "true" : "false",
             (s_utt_active || s_stream_busy) ? "true" : "false",
             sens_to_str(s_sensitivity),
             nf_db,
             rms_db,
             s_agc_gain,
             MIC_SAMPLE_RATE_HZ,
             dsp.wiener_enabled ? "true" : "false",
             dsp.wiener_nr_db,
             dsp.aec_enabled ? "true" : "false",
             dsp.aec_erle_db,
             PREROLL_FRAMES * 20,
             SILENCE_HOLD_FRAMES * 20,
             (unsigned long)dsp.clip_guard_hits,
             server_str,
             (unsigned long)s_utt_seq);
    s_cbs.on_status_publish(payload);
}

void mic_inmp441_set_server_url(const char *url)
{
    net_endpoint_t ep = {0};
    if (!net_parse_url(url, MIC_DEFAULT_SERVER_PORT, &ep)) {
        return;
    }
    bool changed = false;
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(200)) == pdTRUE) {
        if (strcmp(s_server_ep.host, ep.host) != 0 || s_server_ep.port != ep.port || s_server_ep.use_tls != ep.use_tls) {
            s_server_ep = ep;
            changed = true;
        }
        xSemaphoreGive(s_cfg_mutex);
    } else {
        if (strcmp(s_server_ep.host, ep.host) != 0 || s_server_ep.port != ep.port || s_server_ep.use_tls != ep.use_tls) {
            s_server_ep = ep;
            changed = true;
        }
    }
    if (changed) {
        char fmt[128] = {0};
        net_format_url(&ep, fmt, sizeof(fmt));
        ESP_LOGI(TAG, ">>> Da cap nhat AI Voice Server: %s/api/voice/esp32", fmt);
        if (s_cbs.on_server_updated) {
            s_cbs.on_server_updated(fmt, ep.port);
        }
        mic_inmp441_publish_status_now();
    }
}

void mic_inmp441_set_server(const char *host, uint16_t port)
{
    if (!host || !host[0]) {
        return;
    }
    if (strncasecmp(host, "http://", 7) == 0 || strncasecmp(host, "https://", 8) == 0) {
        mic_inmp441_set_server_url(host);
        return;
    }
    char url[128];
    uint16_t eff_port = (port > 0) ? port : MIC_DEFAULT_SERVER_PORT;
    if (eff_port == 443) {
        snprintf(url, sizeof(url), "https://%s", host);
    } else {
        snprintf(url, sizeof(url), "http://%s:%u", host, (unsigned)eff_port);
    }
    mic_inmp441_set_server_url(url);
}

void mic_inmp441_set_enabled(bool enabled)
{
    s_mic_enabled = enabled;
    ESP_LOGI(TAG, "Mic INMP441: %s", enabled ? "DA BAT (LISTENING)" : "DA TAT (MUTED)");
    mic_inmp441_publish_status_now();
}

void mic_inmp441_set_sensitivity(mic_sensitivity_t sens)
{
    s_sensitivity = sens;
    ESP_LOGI(TAG, "Do nhay VAD INMP441 -> %s", sens_to_str(sens));
    mic_inmp441_publish_status_now();
}

void mic_inmp441_notify_relay_click(uint32_t duration_ms)
{
    int64_t now_us = esp_timer_get_time();
    if (duration_ms == 0) {
        // Mo lai mic sau 500ms duoi vang phong (khi dung nhac / dung phat loa)
        s_mute_until_us = now_us + 500000LL;
        return;
    }
    int64_t until = now_us + (int64_t)duration_ms * 1000LL;
    if (until > s_mute_until_us) {
        s_mute_until_us = until;
    }
}

/* ============================================================================
 * TU DONG TIM IP MAY TINH CHAY AI SERVER QUA UDP BROADCAST LAN (PORT 8187)
 * ============================================================================ */
static bool try_udp_discover_server(void)
{
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        return false;
    }

    int broadcast = 1;
    setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &broadcast, sizeof(broadcast));

    struct timeval tv = { .tv_sec = 0, .tv_usec = 800000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    struct sockaddr_in dest = {0};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(MIC_UDP_DISCOVERY_PORT);
    dest.sin_addr.s_addr = htonl(INADDR_BROADCAST);

    const char *probe = "EX01_VOICE_DISCOVER";
    sendto(sock, probe, strlen(probe), 0, (struct sockaddr *)&dest, sizeof(dest));

    char rx[96] = {0};
    struct sockaddr_in src = {0};
    socklen_t src_len = sizeof(src);
    int n = recvfrom(sock, rx, sizeof(rx) - 1, 0, (struct sockaddr *)&src, &src_len);
    close(sock);

    if (n > 0) {
        rx[n] = '\0';
        const char *prefix = "EX01_VOICE_SERVER:";
        if (strncmp(rx, prefix, strlen(prefix)) == 0) {
            uint16_t port = (uint16_t)atoi(rx + strlen(prefix));
            if (port == 0) {
                port = MIC_DEFAULT_SERVER_PORT;
            }
            char ip_str[32] = {0};
            inet_ntoa_r(src.sin_addr, ip_str, sizeof(ip_str) - 1);
            if (ip_str[0]) {
                mic_inmp441_set_server(ip_str, port);
                return true;
            }
        }
    }
    return false;
}

/* ============================================================================
 * PHAN TICH NHANH PHAN HOI JSON TU SERVER (KHONG CAN THU VIEN NGOAI)
 * ============================================================================ */
static bool json_extract_string(const char *json, const char *key, char *out, size_t out_sz)
{
    if (!json || !key || !out || out_sz < 2) {
        return false;
    }
    char pattern[48];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) {
        return false;
    }
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t') {
        p++;
    }
    if (*p != '"') {
        return false;
    }
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i < out_sz - 1) {
        out[i++] = *p++;
    }
    out[i] = '\0';
    return i > 0;
}

static float json_extract_float(const char *json, const char *key, float def_val)
{
    if (!json || !key) {
        return def_val;
    }
    char pattern[48];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) {
        return def_val;
    }
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t') {
        p++;
    }
    if (*p == '\0') {
        return def_val;
    }
    return strtof(p, NULL);
}

static bool send_http_chunk(net_stream_t *stream, const uint8_t *data, size_t len)
{
    if (len == 0) {
        return true;
    }
    char hdr[16];
    int hlen = snprintf(hdr, sizeof(hdr), "%x\r\n", (unsigned)len);
    if (!net_stream_write_all(stream, hdr, (size_t)hlen)) {
        return false;
    }
    if (!net_stream_write_all(stream, data, len)) {
        return false;
    }
    return net_stream_write_all(stream, "\r\n", 2);
}

/* ============================================================================
 * TASK 2: STREAMING HTTP/HTTPS CHUNKED PCM16 LE VE AI SERVER (CLOUD RENDER HOAC LAN)
 * ============================================================================ */
static void mic_stream_task(void *arg)
{
    (void)arg;
    uint8_t *chunk_buf = s_http_chunk_buf;
    char *resp_buf = s_http_resp_buf;
    int64_t last_disc_us = 0;
    int64_t last_status_us = 0;

    while (1) {
        int64_t now_us = esp_timer_get_time();

        // Neu chua co Server (Cloud URL hoac IP LAN) -> tu dong do tim LAN moi 5 giay
        net_endpoint_t ep = {0};
        if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            ep = s_server_ep;
            xSemaphoreGive(s_cfg_mutex);
        } else {
            ep = s_server_ep;
        }
        bool has_server = (ep.host[0] != '\0');

        if (!has_server && (now_us - last_disc_us) > 5000000LL) {
            last_disc_us = now_us;
            try_udp_discover_server();
        }

        if ((now_us - last_status_us) > 5000000LL) {
            last_status_us = now_us;
            mic_inmp441_publish_status_now();
        }

        uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(250));
        if (notified == 0 && !s_utt_active) {
            continue;
        }

        if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            ep = s_server_ep;
            xSemaphoreGive(s_cfg_mutex);
        } else {
            ep = s_server_ep;
        }
        has_server = (ep.host[0] != '\0');

        if (!has_server) {
            if (try_udp_discover_server()) {
                if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
                    ep = s_server_ep;
                    xSemaphoreGive(s_cfg_mutex);
                } else {
                    ep = s_server_ep;
                }
                has_server = (ep.host[0] != '\0');
            }
        }

        if (!has_server) {
            ESP_LOGW(TAG, "Phat hien giong noi nhung chua co AI Server (gan URL Render tren Web hoac chay run_ex01.bat)!");
            while (s_utt_active && !s_utt_eof && !s_utt_abort) {
                xStreamBufferReceive(s_stream_buf, chunk_buf, sizeof(s_http_chunk_buf), pdMS_TO_TICKS(50));
            }
            xStreamBufferReset(s_stream_buf);
            s_utt_active = false;
            continue;
        }

        s_stream_busy = true;
        mic_inmp441_publish_status_now();

        int conn_to = ep.use_tls ? 9000 : 3000;
        int io_to = ep.use_tls ? 15000 : 6000;
        net_stream_t *stream = net_stream_connect(&ep, conn_to, io_to);
        if (!stream) {
            char url_str[128] = {0};
            net_format_url(&ep, url_str, sizeof(url_str));
            ESP_LOGW(TAG, "Khong ket noi duoc AI Server %s", url_str);
            xStreamBufferReset(s_stream_buf);
            s_utt_active = false;
            s_stream_busy = false;
            continue;
        }

        float nf = s_noise_floor_rms;
        float nf_db = 20.0f * log10f(nf > 1e-6f ? nf : 1e-6f);
        uint32_t seq = ++s_utt_seq;
        bool relay_on = s_cbs.get_relay_state ? s_cbs.get_relay_state() : false;
        bool spk_ready = s_cbs.get_speaker_ready ? s_cbs.get_speaker_ready() : false;

        char host_hdr[112] = {0};
        net_format_host_header(&ep, host_hdr, sizeof(host_hdr));

        char req_hdr[512];
        int hdr_len = snprintf(
            req_hdr, sizeof(req_hdr),
            "POST /api/voice/esp32 HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Content-Type: audio/pcm\r\n"
            "Accept-Encoding: identity\r\n"
            "Transfer-Encoding: chunked\r\n"
            "X-Device: esp32c3-inmp441\r\n"
            "X-Sample-Rate: %d\r\n"
            "X-Seq: %lu\r\n"
            "X-Noise-Floor-Db: %.1f\r\n"
            "X-Relay-State: %s\r\n"
            "X-Speaker-Ready: %d\r\n"
            "Connection: close\r\n\r\n",
            host_hdr, MIC_SAMPLE_RATE_HZ, (unsigned long)seq, nf_db,
            relay_on ? "ON" : "OFF", spk_ready ? 1 : 0);

        bool tx_ok = net_stream_write_all(stream, req_hdr, (size_t)hdr_len);
        size_t total_sent = 0;

        while (tx_ok) {
            if (s_utt_abort) {
                tx_ok = false;
                break;
            }
            size_t got = xStreamBufferReceive(s_stream_buf, chunk_buf, sizeof(s_http_chunk_buf), pdMS_TO_TICKS(40));
            if (got > 0) {
                if (!send_http_chunk(stream, chunk_buf, got)) {
                    tx_ok = false;
                    break;
                }
                total_sent += got;
            } else if (s_utt_eof) {
                got = xStreamBufferReceive(s_stream_buf, chunk_buf, sizeof(s_http_chunk_buf), 0);
                if (got > 0) {
                    if (!send_http_chunk(stream, chunk_buf, got)) {
                        tx_ok = false;
                    }
                    total_sent += got;
                }
                break;
            }
        }

        if (tx_ok && total_sent >= (size_t)(MIC_SAMPLE_RATE_HZ * 2 / 3)) {
            if (net_stream_write_all(stream, "0\r\n\r\n", 5)) {
                int total_rx = 0;
                while (total_rx < (int)sizeof(s_http_resp_buf) - 1) {
                    int r = net_stream_read(stream, resp_buf + total_rx, sizeof(s_http_resp_buf) - 1 - total_rx);
                    if (r <= 0) {
                        break;
                    }
                    total_rx += r;
                }
                resp_buf[total_rx] = '\0';

                // Dong TLS/TCP NGAY TRUOC KHI goi callback loa de giai phong mutex TLS & RAM!
                net_stream_close(stream);
                stream = NULL;

                const char *body = strstr(resp_buf, "\r\n\r\n");
                body = body ? (body + 4) : resp_buf;

                char intent[32] = {0};
                char mqtt_cmd[16] = {0};
                char reply_pcm_url[128] = {0};
                float conf = json_extract_float(body, "confidence", 0.0f);
                float snr = json_extract_float(body, "snr_db", 0.0f);
                int reply_dur_ms = (int)json_extract_float(body, "reply_duration_ms", 0.0f);
                json_extract_string(body, "intent", intent, sizeof(intent));
                bool has_cmd = json_extract_string(body, "mqtt_command", mqtt_cmd, sizeof(mqtt_cmd));
                bool has_reply = json_extract_string(body, "reply_pcm_url", reply_pcm_url, sizeof(reply_pcm_url));
                bool is_dedup = (strstr(body, "\"deduplicated\":true") != NULL ||
                                 strstr(body, "\"deduplicated\": true") != NULL);
                bool is_rel = (strstr(body, "\"is_relevant\":true") != NULL ||
                               strstr(body, "\"is_relevant\": true") != NULL);

                if (is_dedup) {
                    ESP_LOGI(TAG, "<<< AI #%lu (%.2fs): [GOP LAP] trung muc dich '%s' -> bo qua xu ly du thua!",
                             (unsigned long)seq,
                             (float)total_sent / (float)(MIC_SAMPLE_RATE_HZ * 2),
                             intent[0] ? intent : "?");
                } else {
                    ESP_LOGI(TAG, "<<< AI #%lu (%.2fs, SNR=%.1fdB): intent='%s' conf=%.1f%% cmd='%s' spk='%s'",
                             (unsigned long)seq,
                             (float)total_sent / (float)(MIC_SAMPLE_RATE_HZ * 2),
                             snr,
                             intent[0] ? intent : "none",
                             conf * 100.0f,
                             has_cmd ? mqtt_cmd : "-",
                             has_reply ? reply_pcm_url : "-");
                }

                if (s_cbs.on_voice_intent) {
                    s_cbs.on_voice_intent(intent, conf, is_rel, is_dedup);
                }
                if (has_cmd && s_cbs.on_voice_cmd) {
                    s_cbs.on_voice_cmd(mqtt_cmd, intent, conf);
                }
                if (has_reply && s_cbs.on_voice_reply) {
                    uint32_t pre_mute = (reply_dur_ms > 0) ? (uint32_t)(reply_dur_ms + 900) : 2500U;
                    if (pre_mute > 12000U) pre_mute = 12000U;
                    mic_inmp441_notify_relay_click(pre_mute);
                    s_cbs.on_voice_reply(reply_pcm_url, intent, reply_dur_ms);
                }
            }
        } else if (s_utt_abort) {
            ESP_LOGD(TAG, "Huy luong #%lu (tieng dong ngan khong phai cau noi)", (unsigned long)seq);
        }

        if (stream) {
            net_stream_close(stream);
        }
        xStreamBufferReset(s_stream_buf);
        s_utt_active = false;
        s_utt_eof = false;
        s_utt_abort = false;
        s_stream_busy = false;
        mic_inmp441_publish_status_now();
    }
}

/* ============================================================================
 * TASK 1: THU AM I2S INMP441 + CHUOI XU LY AM THANH DSP DAY DU TREN ESP32-C3:
 *   24-bit->16-bit @ 16kHz -> HPF 90Hz + Notch 50Hz -> NLMS AEC -> Wiener 256-pt
 *   -> Smart VAD (Pre-roll 300ms / Post-roll 560ms) -> AGC + Soft-Limiter
 * ============================================================================ */
static void mic_capture_task(void *arg)
{
    (void)arg;
    int32_t *raw_i2s = s_raw_i2s;
    float *filt_buf = s_filt_buf;
    int16_t *pcm16_buf = s_pcm16_buf;

    audio_dsp_init();

    bool speaking = false;
    int onset_streak = 0;
    int speech_frames = 0;
    int silence_frames = 0;
    int total_utt_frames = 0;
    int warmup_frames = 45; // 900 ms hieu chuan nen nhieu phong ban dau
    int zero_streak = 0;
    int64_t last_hw_warn_us = 0;

    ESP_LOGI(TAG, "Bat dau thu am INMP441 (16kHz 24-bit I2S Left | SCK=GPIO%d WS=GPIO%d SD=GPIO%d)",
             (int)MIC_I2S_SCK_GPIO, (int)MIC_I2S_WS_GPIO, (int)MIC_I2S_SD_GPIO);

    while (1) {
        size_t bytes_read = 0;
        esp_err_t err = i2s_channel_read(s_rx_chan, raw_i2s, sizeof(s_raw_i2s), &bytes_read, pdMS_TO_TICKS(200));
        if (err != ESP_OK || bytes_read < sizeof(s_raw_i2s)) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        // Kiem tra phan cung INMP441 co ket noi chua (tranh bao loi gia khi chua cam mic)
        bool all_same = true;
        int32_t first_v = raw_i2s[0];
        for (int i = 1; i < FRAME_SAMPLES; i++) {
            if (raw_i2s[i] != first_v) {
                all_same = false;
                break;
            }
        }
        if (all_same && (first_v == 0 || first_v == -1)) {
            zero_streak++;
            if (zero_streak >= 100) {
                s_mic_hw_detected = false;
                int64_t now_us = esp_timer_get_time();
                if (now_us - last_hw_warn_us > 20000000LL) {
                    last_hw_warn_us = now_us;
                    ESP_LOGW(TAG, "Chua thay tin hieu INMP441 (SD=0). Kiem tra: VDD->3V3, GND->GND, L/R->GND, SCK->GPIO%d, WS->GPIO%d, SD->GPIO%d",
                             (int)MIC_I2S_SCK_GPIO, (int)MIC_I2S_WS_GPIO, (int)MIC_I2S_SD_GPIO);
                }
            }
            continue;
        }
        zero_streak = 0;
        if (!s_mic_hw_detected) {
            s_mic_hw_detected = true;
            ESP_LOGI(TAG, ">>> DA PHAT HIEN MICRO DA HUONG INMP441 HOAT DONG TOT!");
            mic_inmp441_publish_status_now();
        }

        // 1. Chay tron ven chuoi DSP tren ESP32-C3:
        //    24-bit MSB-aligned (raw >> 8) -> HPF 90Hz + Notch 50Hz -> NLMS AEC -> Wiener 256-pt (50% OLA)
        //    Dong thoi giu dong bang pho nhieu Wiener khi dang noi hoac loa dang phat de khong an vao giong!
        int64_t now_us = esp_timer_get_time();
        bool hold_noise_psd = speaking || (now_us < s_mute_until_us);
        audio_dsp_process_mic_frame(raw_i2s, filt_buf, FRAME_SAMPLES, hold_noise_psd);

        // Do dac trung nang luong / ZCR / dai tan giong noi tren tin hieu da loc sach
        float sum_sq = 0.0f;
        float hi_sum_sq = 0.0f;
        float frame_peak = 0.0f;
        int zero_crossings = 0;
        float prev_y = 0.0f;
        for (int i = 0; i < FRAME_SAMPLES; i++) {
            float y = filt_buf[i];
            sum_sq += y * y;
            float ay = fabsf(y);
            if (ay > frame_peak) frame_peak = ay;
            if (i > 0) {
                float dy = y - prev_y; // sai phan bac 1 nhan manh dai > 300Hz cua giong noi
                hi_sum_sq += dy * dy;
                if ((y >= 0.0f && prev_y < 0.0f) || (y < 0.0f && prev_y >= 0.0f)) {
                    zero_crossings++;
                }
            }
            prev_y = y;
        }
        float rms = sqrtf(sum_sq / (float)FRAME_SAMPLES + 1e-12f);
        float zcr = (float)zero_crossings / (float)FRAME_SAMPLES;
        float hi_ratio = hi_sum_sq / (sum_sq + 1e-10f);
        s_last_rms = rms;

        // 2. Giai doan hieu chuan nen nhieu phong ban dau (~0.9s)
        if (warmup_frames > 0) {
            warmup_frames--;
            float nf = s_noise_floor_rms;
            nf = nf * 0.85f + rms * 0.15f;
            if (nf < 0.0005f) nf = 0.0005f;
            if (nf > 0.04f) nf = 0.04f;
            s_noise_floor_rms = nf;
            continue;
        }

        // 3. Kiem tra Mute / Echo Blankout (sau khi AEC da chay thich nghi) / Relay Click Blankout
        if (!s_mic_enabled || now_us < s_mute_until_us) {
            if (speaking) {
                s_utt_abort = true;
                speaking = false;
                onset_streak = 0;
            }
            s_preroll_count = 0;
            continue;
        }

        // 4. Smart Multi-Feature VAD chong nhieu cho mic da huong (RMS + SNR + ZCR + Speech-Band)
        float min_rms = 0.0085f;
        float snr_mult = 3.2f;
        if (s_sensitivity == MIC_SENS_LOW) {
            min_rms = 0.0150f;
            snr_mult = 4.2f;
        } else if (s_sensitivity == MIC_SENS_HIGH) {
            min_rms = 0.0048f;
            snr_mult = 2.4f;
        }

        float nf = s_noise_floor_rms;
        float start_thresh = fmaxf(min_rms, nf * snr_mult);
        float cont_thresh = start_thresh * 0.62f;
        bool voice_spectral_ok = (zcr >= 0.018f && zcr <= 0.44f && hi_ratio >= 0.015f);
        bool is_voice_frame = speaking
            ? (rms >= cont_thresh)
            : (rms >= start_thresh && voice_spectral_ok);

        // Cap nhat nen nhieu moi truong chi khi dang im lang
        if (!speaking && !is_voice_frame) {
            nf = nf * 0.965f + rms * 0.035f;
            if (nf < 0.0005f) nf = 0.0005f;
            if (nf > 0.050f) nf = 0.050f;
            s_noise_floor_rms = nf;
        }

        // 5. AGC em ai, KHONG vo tieng, KHONG keo nen on (gioi han 1.5x - 8.5x, muc tieu RMS=0.095)
        float gain = s_agc_gain;
        if (speaking || is_voice_frame) {
            float desired = 0.095f / (rms + 1e-4f);
            // Bao ve chong vo dinh (giu peak <= 0.72 -> khong bao gio clip/meo thanh dieu!)
            if (frame_peak > 1e-4f) {
                float max_clean_gain = 0.72f / frame_peak;
                if (desired > max_clean_gain) desired = max_clean_gain;
            }
            if (desired < 1.5f) desired = 1.5f;
            if (desired > 8.5f) desired = 8.5f;
            float alpha = (desired < gain) ? 0.45f : 0.04f; // Ha gain cuc nhanh khi noi gan, tang cham khi xa
            gain = gain * (1.0f - alpha) + desired * alpha;
            s_agc_gain = gain;
        } else {
            // Khi im lang, hoi gain tu tu ve muc mac dinh 4.5x de khong bi ket o gain cao
            gain = gain * 0.992f + 4.5f * 0.008f;
            s_agc_gain = gain;
        }

        // Ap dung gain + soft-limiter bao hoa bien chong tran so -> PCM16 sach cho AI Server
        for (int i = 0; i < FRAME_SAMPLES; i++) {
            float v = filt_buf[i] * gain;
            pcm16_buf[i] = audio_dsp_soft_limit_to_pcm16(v, 0.85f, NULL);
        }

        // 6. May trang thai VAD + Pre-roll + Day khung vao StreamBuffer
        if (!speaking) {
            // Luu vao vong dem pre-roll 360ms
            memcpy(s_preroll_ring[s_preroll_head], pcm16_buf, FRAME_BYTES_PCM16);
            s_preroll_head = (s_preroll_head + 1) % PREROLL_FRAMES;
            if (s_preroll_count < PREROLL_FRAMES) {
                s_preroll_count++;
            }

            if (is_voice_frame && !s_stream_busy) {
                onset_streak++;
                if (onset_streak >= ONSET_CONFIRM_FRAMES) {
                    speaking = true;
                    onset_streak = 0;
                    speech_frames = ONSET_CONFIRM_FRAMES;
                    silence_frames = 0;
                    total_utt_frames = 0;

                    xStreamBufferReset(s_stream_buf);
                    s_utt_eof = false;
                    s_utt_abort = false;

                    // Day toan bo pre-roll 360ms truoc khi kich hoat task HTTP streaming
                    int start_slot = (s_preroll_head - s_preroll_count + PREROLL_FRAMES) % PREROLL_FRAMES;
                    for (int k = 0; k < s_preroll_count; k++) {
                        int slot = (start_slot + k) % PREROLL_FRAMES;
                        xStreamBufferSend(s_stream_buf, s_preroll_ring[slot], FRAME_BYTES_PCM16, 0);
                    }
                    s_preroll_count = 0;

                    s_utt_active = true;
                    if (s_cbs.on_listening_state) {
                        s_cbs.on_listening_state(true);
                    }
                    if (s_stream_task_handle) {
                        xTaskNotifyGive(s_stream_task_handle);
                    }
                    ESP_LOGI(TAG, ">>> VAD: Phat hien giong noi (rms=%.4f, noise=%.4f, gain=%.1fx) -> Dang stream...",
                             rms, nf, gain);
                }
            } else {
                onset_streak = 0;
            }
            continue;
        }

        // Dang thu mot cau noi
        xStreamBufferSend(s_stream_buf, pcm16_buf, FRAME_BYTES_PCM16, 0);
        total_utt_frames++;

        if (is_voice_frame) {
            speech_frames++;
            silence_frames = 0;
        } else {
            silence_frames++;
        }

        bool ended_by_silence = (silence_frames >= SILENCE_HOLD_FRAMES);
        bool ended_by_maxlen = (total_utt_frames >= MAX_UTTERANCE_FRAMES);
        if (ended_by_silence || ended_by_maxlen) {
            speaking = false;
            if (speech_frames < MIN_SPEECH_FRAMES) {
                s_utt_abort = true;
            } else {
                s_utt_eof = true;
                if (s_cbs.on_listening_state) {
                    s_cbs.on_listening_state(false);
                }
                // Nghi nhip 900ms sau khi ket thuc cau noi de tranh cat doi cau & cho lenh MUTE tu loa Web
                mic_inmp441_notify_relay_click(POST_UTT_COOLDOWN_MS);
            }
        }
    }
}

/* ============================================================================
 * GND AO CHO INMP441:
 *   - Da tat (MIC_USE_VIRTUAL_GND = 0) de nhuong GPIO 0 & GPIO 1 cho man hinh IPS ST7789 (SCL/SDA)!
 *   - Noi truc tiep chan GND va L/R cua INMP441 vao thanh GND chung cua mach.
 * ============================================================================ */
void mic_inmp441_init_virtual_gnd(void)
{
#if MIC_USE_VIRTUAL_GND
    gpio_config_t gnd_cfg = {
        .pin_bit_mask = (1ULL << MIC_VIRTUAL_GND_GPIO) | (1ULL << MIC_VIRTUAL_LR_GPIO),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_ENABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&gnd_cfg);
    gpio_set_drive_capability(MIC_VIRTUAL_GND_GPIO, GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(MIC_VIRTUAL_LR_GPIO, GPIO_DRIVE_CAP_3);
    gpio_set_level(MIC_VIRTUAL_GND_GPIO, 0);
    gpio_set_level(MIC_VIRTUAL_LR_GPIO, 0);
    ESP_LOGI(TAG, "Da bat GND ao 0V cho INMP441: GND=GPIO%d | L/R=GPIO%d (Drive Cap MAX)",
             (int)MIC_VIRTUAL_GND_GPIO, (int)MIC_VIRTUAL_LR_GPIO);
#else
    ESP_LOGI(TAG, "INMP441 dung GND that (GPIO0/GPIO1 da nhuong cho man hinh ST7789 SCL/SDA)");
#endif
}

/* ============================================================================
 * KHOI TAO I2S STANDARD MODE (ESP-IDF v5.1 CHO ESP32-C3 + INMP441)
 * ============================================================================ */
esp_err_t mic_inmp441_start(const mic_inmp441_callbacks_t *callbacks)
{
    if (s_started) {
        return ESP_OK;
    }
    mic_inmp441_init_virtual_gnd();
    vTaskDelay(pdMS_TO_TICKS(50)); // Cho INMP441 on dinh nguon truoc khi bat clock I2S
    if (callbacks) {
        s_cbs = *callbacks;
    }

    s_cfg_mutex = xSemaphoreCreateMutex();
    s_stream_buf = xStreamBufferCreate(STREAM_BUF_BYTES, FRAME_BYTES_PCM16);
    if (!s_cfg_mutex || !s_stream_buf) {
        ESP_LOGE(TAG, "Khong du RAM khoi tao bo dem micro INMP441!");
        return ESP_ERR_NO_MEM;
    }

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = FRAME_SAMPLES;
    chan_cfg.auto_clear = true;

    esp_err_t err = i2s_new_channel(&chan_cfg, NULL, &s_rx_chan);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_new_channel that bai: %s", esp_err_to_name(err));
        return err;
    }

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(MIC_SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = MIC_I2S_SCK_GPIO,
            .ws   = MIC_I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din  = MIC_I2S_SD_GPIO,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv   = false,
            },
        },
    };
    // BAT BUOC: tren ESP32-C3, macro mac dinh dat slot_mask = I2S_STD_SLOT_BOTH;
    // INMP441 voi chan L/R noi GND chi phat du lieu o kenh TRAI (LEFT)!
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    err = i2s_channel_init_std_mode(s_rx_chan, &std_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_init_std_mode that bai: %s", esp_err_to_name(err));
        return err;
    }

    err = i2s_channel_enable(s_rx_chan);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_enable that bai: %s", esp_err_to_name(err));
        return err;
    }

    s_started = true;
    xTaskCreate(mic_stream_task, "mic_stream", 8192, NULL, 5, &s_stream_task_handle);
    xTaskCreate(mic_capture_task, "mic_inmp441", 6144, NULL, 6, NULL);
    return ESP_OK;
}
