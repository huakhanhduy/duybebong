#include "lcd_st7789.h"
#include "net_stream.h"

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
#include "esp_attr.h"
#include "nvs.h"
#include "driver/spi_master.h"
#include "driver/gpio.h"
#include "esp_lcd_panel_io.h"
#include "esp_lcd_panel_vendor.h"
#include "esp_lcd_panel_ops.h"
#include "esp32c3/rom/tjpgd.h"
#include "qrcode.h"

static const char *TAG = "LCD_ST7789";

/* ============================================================================
 * 12 ANH CHIBI 240x240 BASELINE JPEG NHUNG SAN TRONG FLASH (EMBED_FILES)
 * ============================================================================ */
#define DECLARE_CHIBI_ASSET(sym) \
    extern const uint8_t sym##_jpg_start[] asm("_binary_" #sym "_jpg_start"); \
    extern const uint8_t sym##_jpg_end[]   asm("_binary_" #sym "_jpg_end")

DECLARE_CHIBI_ASSET(happy);
DECLARE_CHIBI_ASSET(listening);
DECLARE_CHIBI_ASSET(lamp_on);
DECLARE_CHIBI_ASSET(lamp_off);
DECLARE_CHIBI_ASSET(comfort);
DECLARE_CHIBI_ASSET(sad);
DECLARE_CHIBI_ASSET(love);
DECLARE_CHIBI_ASSET(laugh);
DECLARE_CHIBI_ASSET(sleepy);
DECLARE_CHIBI_ASSET(hungry);
DECLARE_CHIBI_ASSET(thinking);
DECLARE_CHIBI_ASSET(confused);

typedef struct {
    const char *name;
    const uint8_t *start;
    const uint8_t *end;
    uint32_t auto_hold_ms;  // 0 = giu lau dai, >0 = quay ve happy sau auto_hold_ms
} chibi_asset_t;

static const chibi_asset_t s_chibi_assets[CHIBI_EMOTION_COUNT] = {
    [CHIBI_HAPPY]     = { "happy",     happy_jpg_start,     happy_jpg_end,     0     },
    [CHIBI_LISTENING] = { "listening", listening_jpg_start, listening_jpg_end, 6000  },
    [CHIBI_LAMP_ON]   = { "lamp_on",   lamp_on_jpg_start,   lamp_on_jpg_end,   0     },
    [CHIBI_LAMP_OFF]  = { "lamp_off",  lamp_off_jpg_start,  lamp_off_jpg_end,  0     },
    [CHIBI_COMFORT]   = { "comfort",   comfort_jpg_start,   comfort_jpg_end,   15000 },
    [CHIBI_SAD]       = { "sad",       sad_jpg_start,       sad_jpg_end,       12000 },
    [CHIBI_LOVE]      = { "love",      love_jpg_start,      love_jpg_end,      12000 },
    [CHIBI_LAUGH]     = { "laugh",     laugh_jpg_start,     laugh_jpg_end,     12000 },
    [CHIBI_SLEEPY]    = { "sleepy",    sleepy_jpg_start,    sleepy_jpg_end,    0     },
    [CHIBI_HUNGRY]    = { "hungry",    hungry_jpg_start,    hungry_jpg_end,    12000 },
    [CHIBI_THINKING]  = { "thinking",  thinking_jpg_start,  thinking_jpg_end,  10000 },
    [CHIBI_CONFUSED]  = { "confused",  confused_jpg_start,  confused_jpg_end,  8000  },
};

/* ============================================================================
 * BO DEM TINH TOI UU RAM CHO ESP32-C3 (~12 KB DRAM TONG CONG!)
 * ============================================================================ */
#define LCD_STRIP_MAX_ROWS      16
#define LCD_QUEUE_LEN           4
#define TJPGD_WORK_SZ           3840
#define HTTP_HDR_BUF_SZ         2048
#define HTTP_READ_BUF_SZ        512
#define NVS_LCD_NAMESPACE       "lcd_cfg"

// Strip DMA buffer: 240 * 16 * 2 = 7680 bytes (internal DRAM = DMA-capable tren ESP32-C3)
static DMA_ATTR uint16_t s_strip_buf[LCD_ST7789_WIDTH * LCD_STRIP_MAX_ROWS];
static uint32_t s_tjpgd_work[TJPGD_WORK_SZ / sizeof(uint32_t)];
static char s_http_hdr_buf[HTTP_HDR_BUF_SZ];
static uint8_t s_http_rx_buf[HTTP_READ_BUF_SZ];

typedef enum {
    LCD_JOB_EMOTION = 0,
    LCD_JOB_HTTP_JPEG = 1,
    LCD_JOB_RECONFIG = 2,
    LCD_JOB_POWER = 3,
    LCD_JOB_QR = 4,
} lcd_job_type_t;

typedef struct {
    lcd_job_type_t type;
    chibi_emotion_t emotion;
    bool pin;
    bool flag_val;
    int int_val;
    char path[180];
} lcd_job_t;

static esp_lcd_panel_io_handle_t s_io_handle = NULL;
static esp_lcd_panel_handle_t s_panel_handle = NULL;
static QueueHandle_t s_job_queue = NULL;
static SemaphoreHandle_t s_cfg_mutex = NULL;
static SemaphoreHandle_t s_tx_done_sem = NULL;
static lcd_st7789_callbacks_t s_cbs = {0};

static net_endpoint_t s_server_ep = {0};

static volatile bool s_started = false;
static volatile bool s_ready = false;
static volatile bool s_disp_on = true;
static volatile bool s_auto_mode = true;
static volatile bool s_custom_pinned = false;
static volatile bool s_pending_qr = false;
static volatile bool s_last_relay_on = false;
static volatile int s_rotation_deg = 0;
static volatile bool s_invert_colors = true; // IPS 240x240 ST7789 mac dinh INVON = true
static volatile chibi_emotion_t s_cur_emotion = CHIBI_HAPPY;
static char s_cur_mode[16] = "chibi";        // "chibi" | "custom" | "qr"
static char s_cur_custom_url[180] = {0};
static char s_cur_qr_payload[180] = {0};
static volatile int64_t s_auto_revert_at_us = 0;

/* ============================================================================
 * CALLBACK HOAN TAT DMA SPI
 * ============================================================================ */
static bool IRAM_ATTR lcd_color_trans_done_cb(esp_lcd_panel_io_handle_t panel_io,
                                              esp_lcd_panel_io_event_data_t *edata,
                                              void *user_ctx)
{
    (void)panel_io;
    (void)edata;
    (void)user_ctx;
    BaseType_t hp_woken = pdFALSE;
    if (s_tx_done_sem) {
        xSemaphoreGiveFromISR(s_tx_done_sem, &hp_woken);
    }
    return hp_woken == pdTRUE;
}

static void lcd_flush_strip(int y_top, int height)
{
    if (!s_panel_handle || height <= 0 || y_top < 0 || y_top >= LCD_ST7789_HEIGHT) {
        return;
    }
    int y_end = y_top + height;
    if (y_end > LCD_ST7789_HEIGHT) {
        y_end = LCD_ST7789_HEIGHT;
    }
    // Dam bao khong co semaphore du thua truoc khi day DMA
    xSemaphoreTake(s_tx_done_sem, 0);
    if (esp_lcd_panel_draw_bitmap(s_panel_handle, 0, y_top, LCD_ST7789_WIDTH, y_end, s_strip_buf) == ESP_OK) {
        xSemaphoreTake(s_tx_done_sem, pdMS_TO_TICKS(250));
    }
}

/* ============================================================================
 * LUU & NAP CAU HINH XOAY / DAO MAU TRONG NVS
 * ============================================================================ */
static void lcd_load_nvs_cfg(void)
{
    nvs_handle_t h;
    if (nvs_open(NVS_LCD_NAMESPACE, NVS_READONLY, &h) == ESP_OK) {
        int32_t rot = 0;
        uint8_t inv = 1;
        if (nvs_get_i32(h, "rot", &rot) == ESP_OK) {
            if (rot == 0 || rot == 90 || rot == 180 || rot == 270) {
                s_rotation_deg = (int)rot;
            }
        }
        if (nvs_get_u8(h, "inv", &inv) == ESP_OK) {
            s_invert_colors = (inv != 0);
        }
        nvs_close(h);
    }
}

static void lcd_save_nvs_cfg(void)
{
    nvs_handle_t h;
    if (nvs_open(NVS_LCD_NAMESPACE, NVS_READWRITE, &h) == ESP_OK) {
        nvs_set_i32(h, "rot", (int32_t)s_rotation_deg);
        nvs_set_u8(h, "inv", s_invert_colors ? 1 : 0);
        nvs_commit(h);
        nvs_close(h);
    }
}

static void lcd_apply_panel_orientation(void)
{
    if (!s_panel_handle) {
        return;
    }
    // RAM ST7789 la 240x320 -> can dat gap 80px khi xoay 180 hoac 270 do
    switch (s_rotation_deg) {
    case 90:
        esp_lcd_panel_swap_xy(s_panel_handle, true);
        esp_lcd_panel_mirror(s_panel_handle, true, false);
        esp_lcd_panel_set_gap(s_panel_handle, 0, 0);
        break;
    case 180:
        esp_lcd_panel_swap_xy(s_panel_handle, false);
        esp_lcd_panel_mirror(s_panel_handle, true, true);
        esp_lcd_panel_set_gap(s_panel_handle, 0, 80);
        break;
    case 270:
        esp_lcd_panel_swap_xy(s_panel_handle, true);
        esp_lcd_panel_mirror(s_panel_handle, false, true);
        esp_lcd_panel_set_gap(s_panel_handle, 80, 0);
        break;
    case 0:
    default:
        esp_lcd_panel_swap_xy(s_panel_handle, false);
        esp_lcd_panel_mirror(s_panel_handle, false, false);
        esp_lcd_panel_set_gap(s_panel_handle, 0, 0);
        break;
    }
    esp_lcd_panel_invert_color(s_panel_handle, s_invert_colors);
}

/* ============================================================================
 * GIAI MA JPEG BANG ROM TJPGDEC (HO TRO CA FLASH LAN HTTP STREAMING)
 * ============================================================================ */
typedef struct {
    bool is_http;
    // Nguon Flash
    const uint8_t *mem_data;
    size_t mem_len;
    size_t mem_pos;
    // Nguon HTTP / HTTPS
    net_stream_t *stream;
    int content_length;
    int net_total_read;
    const uint8_t *pre_buf;
    int pre_len;
    int pre_pos;
    int rx_pos;
    int rx_len;
    bool io_err;
    // Trang thai gom strip 16 hang de day 1 luot DMA cuc nhanh
    int strip_y;
    int strip_h;
    int x_off;
    int y_off;
} jpg_decode_ctx_t;

static UINT jpg_infunc(JDEC *jd, BYTE *buff, UINT nbyte)
{
    jpg_decode_ctx_t *ctx = (jpg_decode_ctx_t *)jd->device;
    if (!ctx || ctx->io_err) {
        return 0;
    }

    if (!ctx->is_http) {
        size_t avail = (ctx->mem_pos < ctx->mem_len) ? (ctx->mem_len - ctx->mem_pos) : 0;
        size_t take = (nbyte < avail) ? (size_t)nbyte : avail;
        if (buff && take > 0) {
            memcpy(buff, ctx->mem_data + ctx->mem_pos, take);
        }
        ctx->mem_pos += take;
        return (UINT)take;
    }

    // Doc streaming tu HTTP TCP voi bo dem nho 512 byte (khong can cap phat mang anh trong RAM!)
    UINT got = 0;
    while (got < nbyte) {
        // 1. Lay phan body da nam san ngay sau HTTP header "\r\n\r\n"
        if (ctx->pre_pos < ctx->pre_len) {
            int rem = ctx->pre_len - ctx->pre_pos;
            int chunk = ((int)(nbyte - got) < rem) ? (int)(nbyte - got) : rem;
            if (buff) {
                memcpy(buff + got, ctx->pre_buf + ctx->pre_pos, (size_t)chunk);
            }
            ctx->pre_pos += chunk;
            got += (UINT)chunk;
            continue;
        }
        // 2. Lay tu bo dem doc 512 byte
        if (ctx->rx_pos < ctx->rx_len) {
            int rem = ctx->rx_len - ctx->rx_pos;
            int chunk = ((int)(nbyte - got) < rem) ? (int)(nbyte - got) : rem;
            if (buff) {
                memcpy(buff + got, s_http_rx_buf + ctx->rx_pos, (size_t)chunk);
            }
            ctx->rx_pos += chunk;
            got += (UINT)chunk;
            continue;
        }
        // 3. Kiem tra da doc het Content-Length chua
        if (ctx->content_length > 0 && ctx->net_total_read >= ctx->content_length) {
            break;
        }
        int to_read = HTTP_READ_BUF_SZ;
        if (ctx->content_length > 0 && (ctx->content_length - ctx->net_total_read) < to_read) {
            to_read = ctx->content_length - ctx->net_total_read;
        }
        int r = net_stream_read(ctx->stream, s_http_rx_buf, (size_t)to_read);
        if (r <= 0) {
            if (r < 0) {
                ctx->io_err = true;
            }
            break;
        }
        ctx->rx_pos = 0;
        ctx->rx_len = r;
        ctx->net_total_read += r;
    }
    return got;
}

static UINT jpg_outfunc(JDEC *jd, void *bitmap, JRECT *rect)
{
    jpg_decode_ctx_t *ctx = (jpg_decode_ctx_t *)jd->device;
    if (!ctx || !bitmap || !rect) {
        return 0;
    }

    int dst_x0 = (int)rect->left + ctx->x_off;
    int dst_y0 = (int)rect->top + ctx->y_off;
    int w = (int)(rect->right - rect->left + 1);
    int h = (int)(rect->bottom - rect->top + 1);

    if (dst_y0 >= LCD_ST7789_HEIGHT || dst_y0 + h <= 0) {
        return 1;
    }

    // Neu sang hang MCU moi (hoac block cao hon strip 16 dong) -> day strip cu ra SPI DMA
    if (ctx->strip_h > 0 && (dst_y0 < ctx->strip_y || (dst_y0 + h) > (ctx->strip_y + LCD_STRIP_MAX_ROWS))) {
        lcd_flush_strip(ctx->strip_y, ctx->strip_h);
        ctx->strip_h = 0;
    }
    if (ctx->strip_h == 0) {
        ctx->strip_y = (dst_y0 < 0) ? 0 : dst_y0;
        memset(s_strip_buf, 0, sizeof(s_strip_buf));
    }

    int rel_y0 = dst_y0 - ctx->strip_y;
    if (rel_y0 + h > ctx->strip_h) {
        int nh = rel_y0 + h;
        if (nh > LCD_STRIP_MAX_ROWS) {
            nh = LCD_STRIP_MAX_ROWS;
        }
        if (nh > ctx->strip_h) {
            ctx->strip_h = nh;
        }
    }

    // ROM tjpgd tren ESP32-C3 xuat RGB888 (3 byte/pixel) -> doi sang RGB565 Big-Endian cho ST7789
    const uint8_t *src = (const uint8_t *)bitmap;
    for (int row = 0; row < h; row++) {
        int dy = rel_y0 + row;
        int screen_y = ctx->strip_y + dy;
        if (dy < 0 || dy >= LCD_STRIP_MAX_ROWS || screen_y < 0 || screen_y >= LCD_ST7789_HEIGHT) {
            src += w * 3;
            continue;
        }
        uint16_t *dst_row = &s_strip_buf[dy * LCD_ST7789_WIDTH];
        for (int col = 0; col < w; col++) {
            int dx = dst_x0 + col;
            uint8_t r = src[0];
            uint8_t g = src[1];
            uint8_t b = src[2];
            src += 3;
            if (dx >= 0 && dx < LCD_ST7789_WIDTH) {
                uint16_t c = (uint16_t)(((r & 0xF8U) << 8) | ((g & 0xFCU) << 3) | (b >> 3));
                dst_row[dx] = (uint16_t)((c >> 8) | (c << 8));
            }
        }
    }

    return 1;
}

static bool lcd_render_jpeg_ctx(jpg_decode_ctx_t *ctx)
{
    JDEC jdec;
    JRESULT res = jd_prepare(&jdec, jpg_infunc, s_tjpgd_work, TJPGD_WORK_SZ, ctx);
    if (res != JDR_OK) {
        ESP_LOGW(TAG, "jd_prepare that bai (err=%d) - kiem tra anh Baseline JPEG!", (int)res);
        return false;
    }

    // Tu dong chon ty le thu nho neu anh > 240px (1, 1/2, 1/4, 1/8)
    BYTE scale = 0;
    while (scale < 3 && (((int)jdec.width >> scale) > LCD_ST7789_WIDTH || ((int)jdec.height >> scale) > LCD_ST7789_HEIGHT)) {
        scale++;
    }
    int out_w = (int)jdec.width >> scale;
    int out_h = (int)jdec.height >> scale;
    ctx->x_off = (LCD_ST7789_WIDTH - out_w) / 2;
    ctx->y_off = (LCD_ST7789_HEIGHT - out_h) / 2;
    ctx->strip_y = 0;
    ctx->strip_h = 0;

    res = jd_decomp(&jdec, jpg_outfunc, scale);
    if (ctx->strip_h > 0) {
        lcd_flush_strip(ctx->strip_y, ctx->strip_h);
        ctx->strip_h = 0;
    }
    if (res != JDR_OK) {
        ESP_LOGW(TAG, "jd_decomp that bai (err=%d)", (int)res);
        return false;
    }
    return true;
}

static bool render_embedded_emotion(chibi_emotion_t emotion)
{
    if (emotion < 0 || emotion >= CHIBI_EMOTION_COUNT) {
        emotion = CHIBI_HAPPY;
    }
    const chibi_asset_t *asset = &s_chibi_assets[emotion];
    size_t len = (size_t)(asset->end - asset->start);
    if (!asset->start || len < 128) {
        return false;
    }

    jpg_decode_ctx_t ctx = {0};
    ctx.is_http = false;
    ctx.mem_data = asset->start;
    ctx.mem_len = len;
    ctx.mem_pos = 0;

    int64_t t0 = esp_timer_get_time();
    bool ok = lcd_render_jpeg_ctx(&ctx);
    int elapsed_ms = (int)((esp_timer_get_time() - t0) / 1000LL);
    if (ok) {
        s_cur_emotion = emotion;
        strncpy(s_cur_mode, "chibi", sizeof(s_cur_mode) - 1);
        s_cur_mode[sizeof(s_cur_mode) - 1] = '\0';
        ESP_LOGI(TAG, ">>> Chibi '%s' (%u B) da hien thi (%d ms)", asset->name, (unsigned)len, elapsed_ms);
    }
    return ok;
}

/* ============================================================================
 * VE MA QR BLE PROVISIONING SAC NET TREN MAN HINH IPS 240x240 (QUET TRUC TIEP!)
 * ============================================================================ */
static void lcd_qr_draw_cb(esp_qrcode_handle_t qrcode)
{
    int qsize = esp_qrcode_get_size(qrcode);
    if (qsize <= 0) {
        return;
    }

    // Giu vien trang quiet-zone >= 12px moi ben de camera dien thoai quet cuc nhay!
    int scale = (LCD_ST7789_WIDTH - 24) / qsize;
    if (scale < 1) scale = 1;
    int total_px = qsize * scale;
    int margin_x = (LCD_ST7789_WIDTH - total_px) / 2;
    int margin_y = (LCD_ST7789_HEIGHT - total_px) / 2;

    const uint16_t color_white = 0xFFFF;
    const uint16_t color_black = 0x0000;
    // Mau vien nhan xanh cyan nhe (RGB565 big-endian: #22d3ee)
    const uint16_t raw_accent = (uint16_t)(((0x22U & 0xF8U) << 8) | ((0xD3U & 0xFCU) << 3) | (0xEEU >> 3));
    const uint16_t color_accent = (uint16_t)((raw_accent >> 8) | (raw_accent << 8));

    for (int y0 = 0; y0 < LCD_ST7789_HEIGHT; y0 += LCD_STRIP_MAX_ROWS) {
        int rows = LCD_ST7789_HEIGHT - y0;
        if (rows > LCD_STRIP_MAX_ROWS) {
            rows = LCD_STRIP_MAX_ROWS;
        }
        for (int dy = 0; dy < rows; dy++) {
            int y = y0 + dy;
            uint16_t *dst_row = &s_strip_buf[dy * LCD_ST7789_WIDTH];
            bool is_accent_bar = (y < 4 || y >= LCD_ST7789_HEIGHT - 4);
            if (is_accent_bar) {
                for (int x = 0; x < LCD_ST7789_WIDTH; x++) {
                    dst_row[x] = color_accent;
                }
                continue;
            }
            int qy = (y >= margin_y && y < margin_y + total_px) ? ((y - margin_y) / scale) : -1;
            for (int x = 0; x < LCD_ST7789_WIDTH; x++) {
                if (qy >= 0 && x >= margin_x && x < margin_x + total_px) {
                    int qx = (x - margin_x) / scale;
                    dst_row[x] = esp_qrcode_get_module(qrcode, qx, qy) ? color_black : color_white;
                } else {
                    dst_row[x] = color_white;
                }
            }
        }
        lcd_flush_strip(y0, rows);
    }
}

static bool render_qr_code(const char *payload)
{
    if (!payload || payload[0] == '\0') {
        return false;
    }
    esp_qrcode_config_t cfg = ESP_QRCODE_CONFIG_DEFAULT();
    cfg.display_func = lcd_qr_draw_cb;
    cfg.qrcode_ecc_level = ESP_QRCODE_ECC_LOW;
    cfg.max_qrcode_version = 10;

    int64_t t0 = esp_timer_get_time();
    esp_err_t err = esp_qrcode_generate(&cfg, payload);
    int elapsed_ms = (int)((esp_timer_get_time() - t0) / 1000LL);
    if (err == ESP_OK) {
        strncpy(s_cur_mode, "qr", sizeof(s_cur_mode) - 1);
        s_cur_mode[sizeof(s_cur_mode) - 1] = '\0';
        strncpy(s_cur_qr_payload, payload, sizeof(s_cur_qr_payload) - 1);
        s_cur_qr_payload[sizeof(s_cur_qr_payload) - 1] = '\0';
        ESP_LOGI(TAG, ">>> Da hien thi ma QR BLE Provisioning len man hinh ST7789 (%d ms)", elapsed_ms);
        return true;
    }
    ESP_LOGW(TAG, "Khong ve duoc ma QR len man hinh ST7789 (err=%s)", esp_err_to_name(err));
    return false;
}

/* ============================================================================
 * TAI & STREAM ANH NGUOI DUNG UPLOAD TU AI SERVER (HTTPS RENDER HOAC HTTP LAN)
 * ============================================================================ */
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

static bool render_http_jpeg(const char *path)
{
    net_endpoint_t ep = {0};
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        ep = s_server_ep;
        xSemaphoreGive(s_cfg_mutex);
    } else {
        ep = s_server_ep;
    }
    if (ep.host[0] == '\0' || !path || path[0] == '\0') {
        ESP_LOGW(TAG, "Chua co AI Server de tai anh '%s'", path ? path : "");
        return false;
    }

    int conn_to = ep.use_tls ? 8000 : 3000;
    int io_to = ep.use_tls ? 10000 : 5000;
    net_stream_t *stream = net_stream_connect(&ep, conn_to, io_to);
    if (!stream) {
        ESP_LOGW(TAG, "Khong ket noi duoc AI Server %s:%u de tai anh", ep.host, (unsigned)ep.port);
        return false;
    }

    char host_hdr[112] = {0};
    net_format_host_header(&ep, host_hdr, sizeof(host_hdr));

    char req[360];
    int req_len = snprintf(
        req, sizeof(req),
        "GET %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Accept-Encoding: identity\r\n"
        "Connection: close\r\n\r\n",
        path, host_hdr);

    if (!net_stream_write_all(stream, req, (size_t)req_len)) {
        net_stream_close(stream);
        return false;
    }

    int hdr_len = 0;
    char *body_start = NULL;
    while (hdr_len < (int)sizeof(s_http_hdr_buf) - 1) {
        int r = net_stream_read(stream, s_http_hdr_buf + hdr_len, sizeof(s_http_hdr_buf) - 1 - hdr_len);
        if (r <= 0) {
            break;
        }
        hdr_len += r;
        s_http_hdr_buf[hdr_len] = '\0';
        body_start = strstr(s_http_hdr_buf, "\r\n\r\n");
        if (body_start) {
            break;
        }
    }

    if (!body_start) {
        ESP_LOGW(TAG, "Phan hoi HTTP anh khong hop le cho '%s'", path);
        net_stream_close(stream);
        return false;
    }

    int http_code = 0;
    const char *sp = strchr(s_http_hdr_buf, ' ');
    if (sp) {
        http_code = atoi(sp + 1);
    }
    if (http_code != 200) {
        ESP_LOGW(TAG, "Server tra ve HTTP %d cho anh '%s'", http_code, path);
        net_stream_close(stream);
        return false;
    }

    int content_length = -1;
    const char *cl = find_header_ci(s_http_hdr_buf, body_start, "Content-Length:");
    if (cl && cl < body_start) {
        content_length = atoi(cl + 15);
    }

    int hdr_total = (int)((body_start + 4) - s_http_hdr_buf);
    int initial_body = hdr_len - hdr_total;
    if (initial_body < 0) initial_body = 0;

    jpg_decode_ctx_t ctx = {0};
    ctx.is_http = true;
    ctx.stream = stream;
    ctx.content_length = content_length;
    ctx.net_total_read = initial_body;
    ctx.pre_buf = (const uint8_t *)(body_start + 4);
    ctx.pre_len = initial_body;
    ctx.pre_pos = 0;

    int64_t t0 = esp_timer_get_time();
    bool ok = lcd_render_jpeg_ctx(&ctx);
    int elapsed_ms = (int)((esp_timer_get_time() - t0) / 1000LL);
    net_stream_close(stream);

    if (ok) {
        strncpy(s_cur_mode, "custom", sizeof(s_cur_mode) - 1);
        s_cur_mode[sizeof(s_cur_mode) - 1] = '\0';
        strncpy(s_cur_custom_url, path, sizeof(s_cur_custom_url) - 1);
        s_cur_custom_url[sizeof(s_cur_custom_url) - 1] = '\0';
        ESP_LOGI(TAG, ">>> Da tai & chieu anh tuy chinh (%s) '%s' (%d bytes, %d ms)",
                 ep.use_tls ? "HTTPS" : "HTTP", path, content_length, elapsed_ms);
    }
    return ok;
}

/* ============================================================================
 * ANH XA 19 NGU CANH AI -> 12 BIEU CAM CHIBI
 * ============================================================================ */
static chibi_emotion_t intent_to_emotion_enum(const char *intent, bool relay_is_on)
{
    if (!intent || !intent[0]) {
        return relay_is_on ? CHIBI_LAMP_ON : CHIBI_HAPPY;
    }
    if (strcasecmp(intent, "on") == 0 || strcasecmp(intent, "lamp_on") == 0) {
        return CHIBI_LAMP_ON;
    }
    if (strcasecmp(intent, "off") == 0 || strcasecmp(intent, "lamp_off") == 0) {
        return CHIBI_LAMP_OFF;
    }
    if (strcasecmp(intent, "scold") == 0 || strcasecmp(intent, "sad") == 0) {
        return CHIBI_SAD;
    }
    if (strcasecmp(intent, "mood") == 0 || strcasecmp(intent, "comfort") == 0) {
        return CHIBI_COMFORT;
    }
    if (strcasecmp(intent, "praise") == 0 || strcasecmp(intent, "thanks") == 0 || strcasecmp(intent, "love") == 0) {
        return CHIBI_LOVE;
    }
    if (strcasecmp(intent, "ask_joke") == 0 || strcasecmp(intent, "laugh") == 0) {
        return CHIBI_LAUGH;
    }
    if (strcasecmp(intent, "goodnight") == 0 || strcasecmp(intent, "sleepy") == 0) {
        return CHIBI_SLEEPY;
    }
    if (strcasecmp(intent, "ask_food") == 0 || strcasecmp(intent, "hungry") == 0) {
        return CHIBI_HUNGRY;
    }
    if (strcasecmp(intent, "wake") == 0 || strcasecmp(intent, "listening") == 0) {
        return CHIBI_LISTENING;
    }
    if (strcasecmp(intent, "greet") == 0 || strcasecmp(intent, "happy") == 0 || strcasecmp(intent, "idle") == 0) {
        return CHIBI_HAPPY;
    }
    if (strcasecmp(intent, "ask_time") == 0 ||
        strcasecmp(intent, "ask_date") == 0 ||
        strcasecmp(intent, "ask_weather") == 0 ||
        strcasecmp(intent, "ask_lamp") == 0 ||
        strcasecmp(intent, "timer_on") == 0 ||
        strcasecmp(intent, "timer_off") == 0 ||
        strcasecmp(intent, "timer_cancel") == 0 ||
        strcasecmp(intent, "thinking") == 0) {
        return CHIBI_THINKING;
    }
    if (strcasecmp(intent, "unclear") == 0 || strcasecmp(intent, "confused") == 0) {
        return CHIBI_CONFUSED;
    }
    return relay_is_on ? CHIBI_LAMP_ON : CHIBI_HAPPY;
}

static bool name_to_emotion_enum(const char *name, chibi_emotion_t *out)
{
    if (!name || !name[0] || !out) {
        return false;
    }
    for (int i = 0; i < CHIBI_EMOTION_COUNT; i++) {
        if (strcasecmp(name, s_chibi_assets[i].name) == 0) {
            *out = (chibi_emotion_t)i;
            return true;
        }
    }
    return false;
}

const char *lcd_st7789_emotion_name_for_intent(const char *intent, bool relay_is_on)
{
    chibi_emotion_t e = intent_to_emotion_enum(intent, relay_is_on);
    return s_chibi_assets[e].name;
}

/* ============================================================================
 * QUEUE & TASK HIEN THI CHUYEN DUNG
 * ============================================================================ */
static bool enqueue_lcd_job(const lcd_job_t *job)
{
    if (!s_ready || !s_job_queue || !job) {
        return false;
    }
    if (xQueueSend(s_job_queue, job, pdMS_TO_TICKS(30)) != pdTRUE) {
        lcd_job_t dropped;
        xQueueReceive(s_job_queue, &dropped, 0);
        return xQueueSend(s_job_queue, job, 0) == pdTRUE;
    }
    return true;
}

void lcd_st7789_publish_status_now(void)
{
    if (!s_cbs.on_status_publish) {
        return;
    }
    char payload[280];
    snprintf(payload, sizeof(payload),
             "{\"hw\":\"ST7789_240x240\",\"ready\":%s,\"on\":%s,\"mode\":\"%s\",\"emotion\":\"%s\","
             "\"auto\":%s,\"pinned\":%s,\"rotation\":%d,\"invert\":%s,"
             "\"pins\":{\"scl\":%d,\"sda\":%d,\"dc\":%d,\"res\":%d}}",
             s_ready ? "true" : "false",
             s_disp_on ? "true" : "false",
             s_cur_mode,
             s_chibi_assets[s_cur_emotion].name,
             s_auto_mode ? "true" : "false",
             s_custom_pinned ? "true" : "false",
             (int)s_rotation_deg,
             s_invert_colors ? "true" : "false",
             (int)LCD_ST7789_SCL_GPIO,
             (int)LCD_ST7789_SDA_GPIO,
             (int)LCD_ST7789_DC_GPIO,
             (int)LCD_ST7789_RES_GPIO);
    s_cbs.on_status_publish(payload);
}

static void lcd_render_task(void *arg)
{
    (void)arg;
    lcd_job_t job;

    // Khoi tao phan cung ST7789 & ve ngay QR BLE (neu dang cho cap Wi-Fi) hoac Chibi chao mung!
    if (esp_lcd_panel_reset(s_panel_handle) == ESP_OK) {
        vTaskDelay(pdMS_TO_TICKS(120)); // Cho ST7789 on dinh hoan toan sau reset cung
        if (esp_lcd_panel_init(s_panel_handle) == ESP_OK) {
            lcd_apply_panel_orientation();
            esp_lcd_panel_disp_on_off(s_panel_handle, true);
            s_ready = true;
            s_disp_on = true;
            if (s_pending_qr && s_cur_qr_payload[0] != '\0') {
                s_pending_qr = false;
                render_qr_code(s_cur_qr_payload);
            } else {
                render_embedded_emotion(CHIBI_HAPPY);
            }
            ESP_LOGI(TAG, ">>> MAN HINH IPS 240x240 ST7789 SAN SANG (SCL=GPIO%d SDA=GPIO%d DC=GPIO%d RES=GPIO%d | SPI Mode 3 @ %dMHz | Rot=%d Inv=%d)",
                     (int)LCD_ST7789_SCL_GPIO, (int)LCD_ST7789_SDA_GPIO,
                     (int)LCD_ST7789_DC_GPIO, (int)LCD_ST7789_RES_GPIO,
                     (int)(LCD_ST7789_SPI_CLOCK_HZ / 1000000),
                     (int)s_rotation_deg, s_invert_colors ? 1 : 0);
            lcd_st7789_publish_status_now();
        }
    }

    while (1) {
        BaseType_t got = xQueueReceive(s_job_queue, &job, pdMS_TO_TICKS(500));
        if (got != pdTRUE) {
            int64_t rev = s_auto_revert_at_us;
            if (rev > 0 && s_auto_mode && !s_custom_pinned && s_disp_on &&
                strcmp(s_cur_mode, "qr") != 0 && esp_timer_get_time() >= rev) {
                s_auto_revert_at_us = 0;
                chibi_emotion_t rest = CHIBI_HAPPY;
                if (s_cur_emotion != rest || strcmp(s_cur_mode, "chibi") != 0) {
                    if (render_embedded_emotion(rest)) {
                        lcd_st7789_publish_status_now();
                    }
                }
            }
            continue;
        }

        lcd_job_t newer;
        while (job.type == LCD_JOB_EMOTION && xQueuePeek(s_job_queue, &newer, 0) == pdTRUE &&
               (newer.type == LCD_JOB_EMOTION || newer.type == LCD_JOB_HTTP_JPEG)) {
            xQueueReceive(s_job_queue, &job, 0);
        }

        if (job.type == LCD_JOB_EMOTION) {
            if (!s_disp_on) {
                s_disp_on = true;
                esp_lcd_panel_disp_on_off(s_panel_handle, true);
            }
            if (render_embedded_emotion(job.emotion)) {
                s_custom_pinned = job.pin;
                uint32_t hold_ms = (!job.pin && s_auto_mode) ? s_chibi_assets[job.emotion].auto_hold_ms : 0;
                s_auto_revert_at_us = (hold_ms > 0) ? (esp_timer_get_time() + (int64_t)hold_ms * 1000LL) : 0;
                lcd_st7789_publish_status_now();
            }
        } else if (job.type == LCD_JOB_HTTP_JPEG) {
            if (!s_disp_on) {
                s_disp_on = true;
                esp_lcd_panel_disp_on_off(s_panel_handle, true);
            }
            if (render_http_jpeg(job.path)) {
                s_custom_pinned = job.pin;
                s_auto_revert_at_us = 0;
                lcd_st7789_publish_status_now();
            }
        } else if (job.type == LCD_JOB_QR) {
            if (!s_disp_on) {
                s_disp_on = true;
                esp_lcd_panel_disp_on_off(s_panel_handle, true);
            }
            if (render_qr_code(job.path)) {
                s_auto_revert_at_us = 0;
                lcd_st7789_publish_status_now();
            }
        } else if (job.type == LCD_JOB_RECONFIG) {
            lcd_apply_panel_orientation();
            lcd_save_nvs_cfg();
            if (strcmp(s_cur_mode, "qr") == 0 && s_cur_qr_payload[0] != '\0') {
                render_qr_code(s_cur_qr_payload);
            } else if (strcmp(s_cur_mode, "custom") == 0 && s_cur_custom_url[0] != '\0') {
                if (!render_http_jpeg(s_cur_custom_url)) {
                    render_embedded_emotion(s_cur_emotion);
                }
            } else {
                render_embedded_emotion(s_cur_emotion);
            }
            lcd_st7789_publish_status_now();
        } else if (job.type == LCD_JOB_POWER) {
            s_disp_on = job.flag_val;
            esp_lcd_panel_disp_on_off(s_panel_handle, s_disp_on);
            ESP_LOGI(TAG, "Man hinh ST7789: %s", s_disp_on ? "BAT" : "TAT (SLEEP)");
            lcd_st7789_publish_status_now();
        }
    }
}

/* ============================================================================
 * API CONG KHAI
 * ============================================================================ */
esp_err_t lcd_st7789_start(const lcd_st7789_callbacks_t *callbacks)
{
    if (s_started) {
        if (callbacks) {
            s_cbs = *callbacks;
        }
        return ESP_OK;
    }
    if (callbacks) {
        s_cbs = *callbacks;
    }

    s_cfg_mutex = xSemaphoreCreateMutex();
    s_tx_done_sem = xSemaphoreCreateBinary();
    s_job_queue = xQueueCreate(LCD_QUEUE_LEN, sizeof(lcd_job_t));
    if (!s_cfg_mutex || !s_tx_done_sem || !s_job_queue) {
        ESP_LOGE(TAG, "Khong du RAM khoi tao ST7789!");
        return ESP_ERR_NO_MEM;
    }

    lcd_load_nvs_cfg();

    // Reset sach 4 chan GPIO (dac biet GPIO 21 von la U0TXD, GPIO 0/1 truoc day la virtual GND)
    gpio_reset_pin(LCD_ST7789_SCL_GPIO);
    gpio_reset_pin(LCD_ST7789_SDA_GPIO);
    gpio_reset_pin(LCD_ST7789_DC_GPIO);
    gpio_reset_pin(LCD_ST7789_RES_GPIO);

    spi_bus_config_t buscfg = {
        .sclk_io_num = LCD_ST7789_SCL_GPIO,
        .mosi_io_num = LCD_ST7789_SDA_GPIO,
        .miso_io_num = -1,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = LCD_ST7789_WIDTH * LCD_STRIP_MAX_ROWS * sizeof(uint16_t) + 16,
    };
    esp_err_t err = spi_bus_initialize(SPI2_HOST, &buscfg, SPI_DMA_CH_AUTO);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "spi_bus_initialize(SPI2_HOST) that bai: %s", esp_err_to_name(err));
        return err;
    }

    // Mach ST7789 7 chan KHONG co CS -> BAT BUOC dung SPI Mode 3 (CPOL=1, CPHA=1) va cs_gpio_num = -1!
    esp_lcd_panel_io_spi_config_t io_config = {
        .dc_gpio_num = LCD_ST7789_DC_GPIO,
        .cs_gpio_num = -1,
        .pclk_hz = LCD_ST7789_SPI_CLOCK_HZ,
        .lcd_cmd_bits = 8,
        .lcd_param_bits = 8,
        .spi_mode = 3,
        .trans_queue_depth = 2,
        .on_color_trans_done = lcd_color_trans_done_cb,
        .user_ctx = NULL,
    };
    err = esp_lcd_new_panel_io_spi((esp_lcd_spi_bus_handle_t)SPI2_HOST, &io_config, &s_io_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_lcd_new_panel_io_spi that bai: %s", esp_err_to_name(err));
        return err;
    }

    esp_lcd_panel_dev_config_t panel_config = {
        .reset_gpio_num = LCD_ST7789_RES_GPIO,
        .rgb_ele_order = LCD_RGB_ELEMENT_ORDER_RGB,
        .bits_per_pixel = 16,
    };
    err = esp_lcd_new_panel_st7789(s_io_handle, &panel_config, &s_panel_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_lcd_new_panel_st7789 that bai: %s", esp_err_to_name(err));
        return err;
    }

    // Chay task rieng de khoi tao ST7789 + ve QR/Chibi (stack 8192 du cho HTTPS TLS)
    s_started = true;
    xTaskCreate(lcd_render_task, "lcd_st7789", 8192, NULL, 4, NULL);
    return ESP_OK;
}

void lcd_st7789_set_server_url(const char *url)
{
    net_endpoint_t ep = {0};
    if (!net_parse_url(url, LCD_DEFAULT_SERVER_PORT, &ep)) {
        return;
    }
    if (s_cfg_mutex && xSemaphoreTake(s_cfg_mutex, pdMS_TO_TICKS(150)) == pdTRUE) {
        s_server_ep = ep;
        xSemaphoreGive(s_cfg_mutex);
    } else {
        s_server_ep = ep;
    }
}

void lcd_st7789_set_server(const char *host, uint16_t port)
{
    if (!host || !host[0]) {
        return;
    }
    if (strncasecmp(host, "http://", 7) == 0 || strncasecmp(host, "https://", 8) == 0) {
        lcd_st7789_set_server_url(host);
        return;
    }
    char url[128];
    uint16_t eff_port = (port > 0) ? port : LCD_DEFAULT_SERVER_PORT;
    if (eff_port == 443) {
        snprintf(url, sizeof(url), "https://%s", host);
    } else {
        snprintf(url, sizeof(url), "http://%s:%u", host, (unsigned)eff_port);
    }
    lcd_st7789_set_server_url(url);
}

bool lcd_st7789_show_qr(const char *qr_payload)
{
    if (!qr_payload || qr_payload[0] == '\0') {
        return false;
    }
    strncpy(s_cur_qr_payload, qr_payload, sizeof(s_cur_qr_payload) - 1);
    s_cur_qr_payload[sizeof(s_cur_qr_payload) - 1] = '\0';
    if (!s_ready) {
        s_pending_qr = true;
        return true;
    }
    lcd_job_t job = {0};
    job.type = LCD_JOB_QR;
    strncpy(job.path, qr_payload, sizeof(job.path) - 1);
    job.path[sizeof(job.path) - 1] = '\0';
    return enqueue_lcd_job(&job);
}

bool lcd_st7789_show_emotion(chibi_emotion_t emotion, bool pin_manual)
{
    if (!s_ready) {
        return false;
    }
    lcd_job_t job = {0};
    job.type = LCD_JOB_EMOTION;
    job.emotion = (emotion >= 0 && emotion < CHIBI_EMOTION_COUNT) ? emotion : CHIBI_HAPPY;
    job.pin = pin_manual;
    return enqueue_lcd_job(&job);
}

bool lcd_st7789_show_emotion_name(const char *name, bool pin_manual)
{
    chibi_emotion_t e = CHIBI_HAPPY;
    if (!name_to_emotion_enum(name, &e)) {
        e = intent_to_emotion_enum(name, s_last_relay_on);
    }
    return lcd_st7789_show_emotion(e, pin_manual);
}

bool lcd_st7789_show_for_intent(const char *intent, bool relay_is_on)
{
    s_last_relay_on = relay_is_on;
    if (!s_ready || !s_auto_mode || s_custom_pinned) {
        return false;
    }
    // Neu la cau ngoai le (unknown / echo_muted) -> giu nguyen bieu cam hien tai, khong lam phien
    if (intent && (strcasecmp(intent, "unknown") == 0 || strcasecmp(intent, "echo_muted") == 0)) {
        return false;
    }
    chibi_emotion_t e = intent_to_emotion_enum(intent, relay_is_on);
    return lcd_st7789_show_emotion(e, false);
}

bool lcd_st7789_show_url(const char *path, bool pin_custom)
{
    if (!s_ready || !path || path[0] == '\0') {
        return false;
    }
    lcd_job_t job = {0};
    job.type = LCD_JOB_HTTP_JPEG;
    job.pin = pin_custom;
    strncpy(job.path, path, sizeof(job.path) - 1);
    job.path[sizeof(job.path) - 1] = '\0';
    return enqueue_lcd_job(&job);
}

void lcd_st7789_set_listening(bool listening, bool relay_is_on)
{
    s_last_relay_on = relay_is_on;
    if (!s_ready || !s_auto_mode || s_custom_pinned) {
        return;
    }
    if (listening) {
        if (s_cur_emotion != CHIBI_LISTENING || strcmp(s_cur_mode, "chibi") != 0) {
            lcd_st7789_show_emotion(CHIBI_LISTENING, false);
        }
    } else if (s_cur_emotion == CHIBI_LISTENING) {
        // Khi ngung noi, chuyen sang thinking ngan trong luc cho AI phan tich
        lcd_st7789_show_emotion(CHIBI_THINKING, false);
    }
}

void lcd_st7789_notify_relay_state(bool relay_is_on)
{
    s_last_relay_on = relay_is_on;
    if (!s_ready || !s_auto_mode || s_custom_pinned) {
        return;
    }
    lcd_st7789_show_emotion(relay_is_on ? CHIBI_LAMP_ON : CHIBI_LAMP_OFF, false);
}

void lcd_st7789_set_auto_mode(bool auto_mode)
{
    s_auto_mode = auto_mode;
    if (auto_mode) {
        s_custom_pinned = false;
    }
    ESP_LOGI(TAG, "Che do Chibi tu dong theo AI: %s", auto_mode ? "BAT" : "TAT (GHIM ANH)");
    lcd_st7789_publish_status_now();
}

void lcd_st7789_set_display_on(bool on)
{
    lcd_job_t job = {0};
    job.type = LCD_JOB_POWER;
    job.flag_val = on;
    enqueue_lcd_job(&job);
}

void lcd_st7789_set_rotation(int deg)
{
    int norm = ((deg % 360) + 360) % 360;
    if (norm != 0 && norm != 90 && norm != 180 && norm != 270) {
        norm = 0;
    }
    s_rotation_deg = norm;
    lcd_job_t job = {0};
    job.type = LCD_JOB_RECONFIG;
    enqueue_lcd_job(&job);
}

void lcd_st7789_set_invert(bool invert)
{
    s_invert_colors = invert;
    lcd_job_t job = {0};
    job.type = LCD_JOB_RECONFIG;
    enqueue_lcd_job(&job);
}

bool lcd_st7789_is_ready(void)
{
    return s_ready;
}
