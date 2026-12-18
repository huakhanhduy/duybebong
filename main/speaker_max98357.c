#include "speaker_max98357.h"
#include "audio_dsp.h"
#include "net_stream.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <errno.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"

#include "esp_log.h"
#include "esp_timer.h"
#include "driver/i2s_std.h"

#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "lwip/netdb.h"

static const char *TAG = "SPK_MAX98357";

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SPK_QUEUE_LEN           4
#define SPK_NET_BUF_BYTES       1024
#define SPK_PCM_CHUNK_SAMPLES   512     // 32 ms @ 16 kHz (1024 bytes)
#define SPK_FADE_IN_SAMPLES     192     // 12 ms fade-in chong tieng "bop" luc mo loa

typedef enum {
    SPK_JOB_CHIME = 0,
    SPK_JOB_HTTP_PCM = 1,
} spk_job_type_t;

typedef struct {
    spk_job_type_t type;
    speaker_chime_t chime;
    char path[128];
} spk_job_t;

static i2s_chan_handle_t s_tx_chan = NULL;
static QueueHandle_t s_job_queue = NULL;
static SemaphoreHandle_t s_cfg_mutex = NULL;
static speaker_max98357_callbacks_t s_cbs = {0};

static net_endpoint_t s_server_ep = {0};

static volatile bool s_started = false;
static volatile bool s_enabled = true;
static volatile bool s_playing = false;
static volatile bool s_stop_requested = false;
static volatile int s_volume_pct = SPEAKER_DEFAULT_VOLUME_PCT;

// Bo dem tinh dat ngoai stack FreeRTOS de tiet kiem RAM & tranh tran stack tren ESP32-C3
// Xuat chuan Stereo 16-bit [L, R] (nhan doi mau mono) -> tuong thich 100% moi ban MAX98357A!
static uint8_t s_net_buf[SPK_NET_BUF_BYTES];
static char s_hdr_buf[2048];
static int16_t s_pcm_out[SPK_PCM_CHUNK_SAMPLES * 2];
static int16_t s_aec_ref_buf[SPK_PCM_CHUNK_SAMPLES];

static void mute_mic_safe(uint32_t ms)
{
    if (s_cbs.on_mute_mic) {
        s_cbs.on_mute_mic(ms);
    }
}

void speaker_max98357_publish_status_now(void)
{
    if (!s_cbs.on_status_publish) {
        return;
    }
    char payload[200];
    snprintf(payload, sizeof(payload),
             "{\"hw\":\"MAX98357A\",\"ready\":%s,\"enabled\":%s,\"playing\":%s,\"volume\":%d,"
             "\"pins\":{\"lrc\":%d,\"bclk\":%d,\"din\":%d}}",
             s_started ? "true" : "false",
             s_enabled ? "true" : "false",
             s_playing ? "true" : "false",
             (int)s_volume_pct,
             (int)SPEAKER_I2S_LRC_GPIO,
             (int)SPEAKER_I2S_BCLK_GPIO,
             (int)SPEAKER_I2S_DIN_GPIO);
    s_cbs.on_status_publish(payload);
}

void speaker_max98357_set_server_url(const char *url)
{
    net_endpoint_t ep = {0};
    if (!net_parse_url(url, SPEAKER_DEFAULT_SERVER_PORT, &ep)) {
        return;
    }
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(150)) == pdTRUE) {
        s_server_ep = ep;
        xSemaphoreGive(s_cfg_mutex);
    } else {
        s_server_ep = ep;
    }
}

void speaker_max98357_set_server(const char *host, uint16_t port)
{
    if (!host || !host[0]) {
        return;
    }
    if (strncasecmp(host, "http://", 7) == 0 || strncasecmp(host, "https://", 8) == 0) {
        speaker_max98357_set_server_url(host);
        return;
    }
    char url[128];
    uint16_t eff_port = (port > 0) ? port : SPEAKER_DEFAULT_SERVER_PORT;
    if (eff_port == 443) {
        snprintf(url, sizeof(url), "https://%s", host);
    } else {
        snprintf(url, sizeof(url), "http://%s:%u", host, (unsigned)eff_port);
    }
    speaker_max98357_set_server_url(url);
}

void speaker_max98357_set_enabled(bool enabled)
{
    s_enabled = enabled;
    if (!enabled) {
        s_stop_requested = true;
    }
    ESP_LOGI(TAG, "Loa MAX98357A: %s", enabled ? "DA BAT" : "DA TAT (MUTED)");
    speaker_max98357_publish_status_now();
}

void speaker_max98357_set_volume(int volume_pct)
{
    if (volume_pct < 0) volume_pct = 0;
    if (volume_pct > SPEAKER_MAX_VOLUME_PCT) volume_pct = SPEAKER_MAX_VOLUME_PCT;
    s_volume_pct = volume_pct;
    ESP_LOGI(TAG, "Am luong loa MAX98357A -> %d%%", (int)s_volume_pct);
    speaker_max98357_publish_status_now();
}

void speaker_max98357_stop_now(void)
{
    s_stop_requested = true;
    if (s_job_queue) {
        xQueueReset(s_job_queue);
    }
}

bool speaker_max98357_is_active(void)
{
    return s_started && s_enabled;
}

bool speaker_max98357_play_url(const char *path)
{
    if (!s_started || !s_enabled || !s_job_queue || !path || path[0] == '\0') {
        return false;
    }
    // Ngat clip cu neu co de phat cau tra loi moi nhat ngay lap tuc
    if (s_playing) {
        s_stop_requested = true;
    }
    spk_job_t job = {0};
    job.type = SPK_JOB_HTTP_PCM;
    strncpy(job.path, path, sizeof(job.path) - 1);
    job.path[sizeof(job.path) - 1] = '\0';

    if (xQueueSend(s_job_queue, &job, pdMS_TO_TICKS(50)) != pdTRUE) {
        spk_job_t dropped;
        xQueueReceive(s_job_queue, &dropped, 0);
        return xQueueSend(s_job_queue, &job, 0) == pdTRUE;
    }
    return true;
}

bool speaker_max98357_play_chime(speaker_chime_t chime)
{
    if (!s_started || !s_enabled || !s_job_queue) {
        return false;
    }
    spk_job_t job = {0};
    job.type = SPK_JOB_CHIME;
    job.chime = chime;
    return xQueueSend(s_job_queue, &job, pdMS_TO_TICKS(20)) == pdTRUE;
}

static void flush_silence_ms(int ms)
{
    if (!s_tx_chan || ms <= 0) {
        return;
    }
    memset(s_pcm_out, 0, sizeof(s_pcm_out));
    int remaining = (SPEAKER_SAMPLE_RATE_HZ * ms) / 1000;
    while (remaining > 0) {
        int n = (remaining > SPK_PCM_CHUNK_SAMPLES) ? SPK_PCM_CHUNK_SAMPLES : remaining;
        size_t written = 0;
        i2s_channel_write(s_tx_chan, s_pcm_out, (size_t)n * 2 * sizeof(int16_t), &written, pdMS_TO_TICKS(200));
        remaining -= n;
    }
}

static void play_sine_tone(float freq_hz, int duration_ms, float amp)
{
    if (!s_tx_chan || duration_ms <= 0) {
        return;
    }
    int total_samples = (SPEAKER_SAMPLE_RATE_HZ * duration_ms) / 1000;
    int fade_samples = (SPEAKER_SAMPLE_RATE_HZ * 14) / 1000;
    if (fade_samples * 2 > total_samples) {
        fade_samples = total_samples / 2;
    }

    float vol = ((float)s_volume_pct / 100.0f) * amp;
    if (vol > 0.95f) vol = 0.95f;
    float phase_inc = 2.0f * (float)M_PI * freq_hz / (float)SPEAKER_SAMPLE_RATE_HZ;
    float phase = 0.0f;
    int idx = 0;

    while (idx < total_samples && !s_stop_requested) {
        int chunk = total_samples - idx;
        if (chunk > SPK_PCM_CHUNK_SAMPLES) {
            chunk = SPK_PCM_CHUNK_SAMPLES;
        }
        for (int i = 0; i < chunk; i++) {
            int pos = idx + i;
            float env = 1.0f;
            if (pos < fade_samples) {
                env = (float)pos / (float)fade_samples;
            } else if (pos > total_samples - fade_samples) {
                env = (float)(total_samples - pos) / (float)fade_samples;
            }
            float s = sinf(phase) * vol * env * 0.86f;
            phase += phase_inc;
            if (phase >= 2.0f * (float)M_PI) {
                phase -= 2.0f * (float)M_PI;
            }
            int16_t sample = audio_dsp_soft_limit_to_pcm16(s, 0.88f, NULL);
            s_aec_ref_buf[i]     = sample;
            s_pcm_out[2 * i]     = sample; // Left
            s_pcm_out[2 * i + 1] = sample; // Right
        }
        audio_dsp_aec_push_far_end(s_aec_ref_buf, chunk);
        size_t written = 0;
        i2s_channel_write(s_tx_chan, s_pcm_out, (size_t)chunk * 2 * sizeof(int16_t), &written, pdMS_TO_TICKS(300));
        idx += chunk;
    }
}

static void execute_chime(speaker_chime_t chime)
{
    mute_mic_safe(1400);
    if (chime == SPEAKER_CHIME_READY) {
        play_sine_tone(523.25f, 130, 0.72f); // C5
        flush_silence_ms(20);
        play_sine_tone(783.99f, 180, 0.78f); // G5
    } else if (chime == SPEAKER_CHIME_BEEP_ON) {
        play_sine_tone(880.0f, 95, 0.65f);
    } else {
        play_sine_tone(587.33f, 95, 0.65f);
    }
    flush_silence_ms(45);
    audio_dsp_aec_notify_speaker_idle();
    mute_mic_safe(550);
}

static const char *find_header_ci(const char *haystack, const char *end, const char *needle)
{
    if (!haystack || !needle || !*needle) {
        return NULL;
    }
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0' && (!end || p < end); p++) {
        if (strncasecmp(p, needle, nlen) == 0) {
            return p;
        }
    }
    return NULL;
}

typedef struct {
    bool has_carry;
    uint8_t carry_byte;
    uint32_t total_samples;
    int64_t last_mute_us;
} pcm_stream_state_t;

static void write_pcm16_stream_bytes(const uint8_t *data, size_t len, pcm_stream_state_t *st)
{
    if (!data || len == 0 || !s_tx_chan) {
        return;
    }

    int64_t now_us = esp_timer_get_time();
    if (now_us - st->last_mute_us >= 350000LL) {
        st->last_mute_us = now_us;
        mute_mic_safe(1500);
    }

    // Tuyen tinh toi 100% (1.0x) va khuếch dai mem toi 1.95x o 150% + soft-limiter tanh chong re/vo tieng!
    float vol_scale;
    if (s_volume_pct <= 100) {
        vol_scale = (float)s_volume_pct / 100.0f;
    } else {
        vol_scale = 1.0f + ((float)(s_volume_pct - 100) / 50.0f) * 0.95f;
    }

    size_t pos = 0;
    while (pos < len && !s_stop_requested) {
        int out_n = 0;
        while (out_n < SPK_PCM_CHUNK_SAMPLES && pos < len) {
            uint8_t lo, hi;
            if (st->has_carry) {
                lo = st->carry_byte;
                hi = data[pos++];
                st->has_carry = false;
            } else if (pos + 1 < len) {
                lo = data[pos++];
                hi = data[pos++];
            } else {
                st->carry_byte = data[pos++];
                st->has_carry = true;
                break;
            }

            int16_t raw = (int16_t)((uint16_t)lo | ((uint16_t)hi << 8));
            float gain = vol_scale;
            if (st->total_samples < SPK_FADE_IN_SAMPLES) {
                gain *= (float)st->total_samples / (float)SPK_FADE_IN_SAMPLES;
            }
            float norm = ((float)raw * (1.0f / 32768.0f)) * gain;
            int16_t sample = audio_dsp_soft_limit_to_pcm16(norm, 0.85f, NULL);
            s_aec_ref_buf[out_n]     = sample;
            s_pcm_out[2 * out_n]     = sample; // Left
            s_pcm_out[2 * out_n + 1] = sample; // Right
            out_n++;
            st->total_samples++;
        }

        if (out_n > 0) {
            audio_dsp_aec_push_far_end(s_aec_ref_buf, out_n);
            size_t written = 0;
            i2s_channel_write(s_tx_chan, s_pcm_out, (size_t)out_n * 2 * sizeof(int16_t), &written, pdMS_TO_TICKS(500));
        }
    }
}

static void execute_http_pcm(const char *path)
{
    net_endpoint_t ep = {0};
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        ep = s_server_ep;
        xSemaphoreGive(s_cfg_mutex);
    } else {
        ep = s_server_ep;
    }
    if (ep.host[0] == '\0') {
        ESP_LOGW(TAG, "Chua co AI Server -> bo qua phat '%s'", path);
        return;
    }

    // Khoa mic ngay truoc khi mo ket noi tai am thanh
    mute_mic_safe(3000);

    int conn_to = ep.use_tls ? 8000 : 3000;
    int io_to = ep.use_tls ? 10000 : 4000;
    net_stream_t *stream = net_stream_connect(&ep, conn_to, io_to);
    if (!stream) {
        ESP_LOGW(TAG, "Khong ket noi duoc AI Server %s:%u de phat loa", ep.host, (unsigned)ep.port);
        return;
    }

    char host_hdr[112] = {0};
    net_format_host_header(&ep, host_hdr, sizeof(host_hdr));

    char req[320];
    int req_len = snprintf(
        req, sizeof(req),
        "GET %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Accept-Encoding: identity\r\n"
        "Connection: close\r\n\r\n",
        path, host_hdr);

    if (!net_stream_write_all(stream, req, (size_t)req_len)) {
        net_stream_close(stream);
        return;
    }

    // Doc phan HTTP Header cho toi "\r\n\r\n"
    int hdr_len = 0;
    char *body_start = NULL;
    while (hdr_len < (int)sizeof(s_hdr_buf) - 1 && !s_stop_requested) {
        int r = net_stream_read(stream, s_hdr_buf + hdr_len, sizeof(s_hdr_buf) - 1 - hdr_len);
        if (r <= 0) {
            break;
        }
        hdr_len += r;
        s_hdr_buf[hdr_len] = '\0';
        body_start = strstr(s_hdr_buf, "\r\n\r\n");
        if (body_start) {
            break;
        }
    }

    if (!body_start) {
        ESP_LOGW(TAG, "Phan hoi HTTP loa khong hop le cho '%s'", path);
        net_stream_close(stream);
        return;
    }

    int http_code = 0;
    const char *sp = strchr(s_hdr_buf, ' ');
    if (sp) {
        http_code = atoi(sp + 1);
    }
    if (http_code != 200) {
        ESP_LOGW(TAG, "Server tra ve HTTP %d cho '%s'", http_code, path);
        net_stream_close(stream);
        return;
    }

    int content_length = -1;
    const char *cl = find_header_ci(s_hdr_buf, body_start, "Content-Length:");
    if (cl && cl < body_start) {
        content_length = atoi(cl + 15);
    }

    ESP_LOGI(TAG, ">>> DANG PHAT LOA MAX98357A (%s): %s (%d bytes, vol=%d%%)",
             ep.use_tls ? "HTTPS" : "HTTP", path, content_length, (int)s_volume_pct);

    pcm_stream_state_t st = {
        .has_carry = false,
        .carry_byte = 0,
        .total_samples = 0,
        .last_mute_us = 0,
    };

    int hdr_total = (int)((body_start + 4) - s_hdr_buf);
    int initial_body = hdr_len - hdr_total;
    int bytes_received = 0;
    if (initial_body > 0) {
        if (content_length > 0 && initial_body > content_length) {
            initial_body = content_length;
        }
        write_pcm16_stream_bytes((const uint8_t *)(body_start + 4), (size_t)initial_body, &st);
        bytes_received += initial_body;
    }

    while (!s_stop_requested) {
        if (content_length > 0 && bytes_received >= content_length) {
            break;
        }
        int to_read = (int)sizeof(s_net_buf);
        if (content_length > 0 && (content_length - bytes_received) < to_read) {
            to_read = content_length - bytes_received;
        }
        int r = net_stream_read(stream, s_net_buf, (size_t)to_read);
        if (r <= 0) {
            break;
        }
        write_pcm16_stream_bytes(s_net_buf, (size_t)r, &st);
        bytes_received += r;
    }

    net_stream_close(stream);

    // Xa 48ms khung 0 de chong tieng "tach" cuoi cau & giu khoa mic 750ms chong duoi vang phong
    flush_silence_ms(48);
    audio_dsp_aec_notify_speaker_idle();
    mute_mic_safe(750);

    ESP_LOGI(TAG, "<<< PHAT XONG: %.2fs (%u mau PCM16)",
             (float)st.total_samples / (float)SPEAKER_SAMPLE_RATE_HZ,
             (unsigned)st.total_samples);
}

static void speaker_play_task(void *arg)
{
    (void)arg;
    spk_job_t job;
    while (1) {
        if (xQueueReceive(s_job_queue, &job, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (!s_enabled) {
            continue;
        }
        s_stop_requested = false;
        s_playing = true;
        speaker_max98357_publish_status_now();

        if (job.type == SPK_JOB_CHIME) {
            execute_chime(job.chime);
        } else if (job.type == SPK_JOB_HTTP_PCM && job.path[0] != '\0') {
            execute_http_pcm(job.path);
        }

        s_playing = false;
        s_stop_requested = false;
        speaker_max98357_publish_status_now();
    }
}

esp_err_t speaker_max98357_start(const speaker_max98357_callbacks_t *callbacks)
{
    if (s_started) {
        return ESP_OK;
    }
    if (callbacks) {
        s_cbs = *callbacks;
    }

    s_cfg_mutex = xSemaphoreCreateMutex();
    s_job_queue = xQueueCreate(SPK_QUEUE_LEN, sizeof(spk_job_t));
    if (!s_cfg_mutex || !s_job_queue) {
        ESP_LOGE(TAG, "Khong du RAM khoi tao loa MAX98357A!");
        return ESP_ERR_NO_MEM;
    }

    // Reset sach 3 chan GPIO (dac biet GPIO 20 von mac dinh la U0RXD) truoc khi gan I2S TX
    gpio_reset_pin(SPEAKER_I2S_LRC_GPIO);
    gpio_reset_pin(SPEAKER_I2S_BCLK_GPIO);
    gpio_reset_pin(SPEAKER_I2S_DIN_GPIO);

    // Tren ESP32-C3 (SOC_I2S_HW_VERSION_2), I2S0 ho tro kenh TX doc lap voi RX (Simplex)
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = 256;
    chan_cfg.auto_clear = true; // Tu dong xoa DMA ve 0 khi nghi -> khong re/u nen

    esp_err_t err = i2s_new_channel(&chan_cfg, &s_tx_chan, NULL);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_new_channel TX that bai: %s", esp_err_to_name(err));
        return err;
    }

    // Dung chuan Philips 16-bit STEREO (nhan doi L=R bang phan mem) -> tuong thich 100% moi ban clone MAX98357A
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SPEAKER_SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = SPEAKER_I2S_BCLK_GPIO,
            .ws   = SPEAKER_I2S_LRC_GPIO,
            .dout = SPEAKER_I2S_DIN_GPIO,
            .din  = I2S_GPIO_UNUSED,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv   = false,
            },
        },
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;

    err = i2s_channel_init_std_mode(s_tx_chan, &std_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_init_std_mode TX that bai: %s", esp_err_to_name(err));
        return err;
    }

    err = i2s_channel_enable(s_tx_chan);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_enable TX that bai: %s", esp_err_to_name(err));
        return err;
    }

    s_started = true;
    xTaskCreate(speaker_play_task, "spk_max98357", 8192, NULL, 6, NULL);
    ESP_LOGI(TAG, ">>> LOA MAX98357A SAN SANG (16kHz 16-bit Mono | LRC=GPIO%d BCLK=GPIO%d DIN=GPIO%d | Vol=%d%%)",
             (int)SPEAKER_I2S_LRC_GPIO, (int)SPEAKER_I2S_BCLK_GPIO, (int)SPEAKER_I2S_DIN_GPIO,
             (int)s_volume_pct);

    // Phat am "tinh-tong" nhe bao hieu loa da noi dung day va san sang!
    speaker_max98357_play_chime(SPEAKER_CHIME_READY);
    speaker_max98357_publish_status_now();
    return ESP_OK;
}
