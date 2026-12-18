#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "driver/gpio.h"
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * SO DO CHAN CHO MICRO DA HUONG INMP441 (I2S) TREN ESP32-C3 SUPERMINI
 * (Da nhuong GPIO 0 & GPIO 1 cho man hinh IPS ST7789 SCL/SDA -> noi GND & L/R vao GND that!)
 *   INMP441 VDD  -> 3V3    (BAT BUOC 3.3V, TUYET DOI KHONG CAM 5V!)
 *   INMP441 GND  -> GND    (GND chung voi ESP32-C3, Relay, MAX98357A, ST7789)
 *   INMP441 L/R  -> GND    (Noi GND de chon kenh TRAI - Left channel mono)
 *   INMP441 SCK  -> GPIO 5 (BCLK)
 *   INMP441 WS   -> GPIO 6 (LRCLK)
 *   INMP441 SD   -> GPIO 7 (DOUT -> ESP32-C3 DIN)
 * ============================================================================ */
#define MIC_USE_VIRTUAL_GND         0
#define MIC_VIRTUAL_GND_GPIO        GPIO_NUM_1
#define MIC_VIRTUAL_LR_GPIO         GPIO_NUM_0
#define MIC_I2S_SCK_GPIO            GPIO_NUM_5
#define MIC_I2S_WS_GPIO             GPIO_NUM_6
#define MIC_I2S_SD_GPIO             GPIO_NUM_7

#define MIC_SAMPLE_RATE_HZ          16000
#define MIC_UDP_DISCOVERY_PORT      8187
#define MIC_DEFAULT_SERVER_PORT     8186

typedef enum {
    MIC_SENS_LOW = 0,       // Chong on manh (phong nhieu quat/nguoi)
    MIC_SENS_BALANCED = 1,  // Can bang (mac dinh)
    MIC_SENS_HIGH = 2,      // Nhay cao (noi xa 2-3m trong phong yen tinh)
} mic_sensitivity_t;

typedef void (*mic_voice_cmd_cb_t)(const char *mqtt_cmd, const char *intent, float confidence);
typedef void (*mic_voice_reply_cb_t)(const char *reply_pcm_url, const char *intent, int duration_ms);
typedef void (*mic_voice_intent_cb_t)(const char *intent, float confidence, bool is_relevant, bool is_dedup);
typedef void (*mic_listening_cb_t)(bool listening);
typedef void (*mic_server_updated_cb_t)(const char *host, uint16_t port);
typedef bool (*mic_bool_query_cb_t)(void);
typedef void (*mic_status_pub_cb_t)(const char *json_payload);

typedef struct {
    mic_voice_cmd_cb_t on_voice_cmd;
    mic_voice_reply_cb_t on_voice_reply;
    mic_voice_intent_cb_t on_voice_intent;
    mic_listening_cb_t on_listening_state;
    mic_server_updated_cb_t on_server_updated;
    mic_bool_query_cb_t get_relay_state;
    mic_bool_query_cb_t get_speaker_ready;
    mic_status_pub_cb_t on_status_publish;
} mic_inmp441_callbacks_t;

/**
 * Keo cung GPIO 1 (INMP441 GND) va GPIO 0 (INMP441 L/R) xuong 0V voi dong tai toi da.
 * Goi ngay dau app_main() de cap GND on dinh cho INMP441 ma khong can chia day GND.
 */
void mic_inmp441_init_virtual_gnd(void);

/**
 * Khoi tao driver I2S cho INMP441 + DSP (HPF 90Hz, Notch 50Hz, AGC, Smart VAD)
 * va chay task thu am + streaming HTTP chunked ve Local AI Voice Server.
 */
esp_err_t mic_inmp441_start(const mic_inmp441_callbacks_t *callbacks);

/** Cap nhat IP & Port cua Local AI Server (nhan qua MQTT hoac UDP Discovery). */
void mic_inmp441_set_server(const char *host, uint16_t port);

/** Cap nhat URL day du (ho tro ca https://xxx.onrender.com lan http://192.168.x.x:8186). */
void mic_inmp441_set_server_url(const char *url);

/** Bat/tat thu am tren mic INMP441 (dieu khien tu xa qua MQTT / Web). */
void mic_inmp441_set_enabled(bool enabled);

/** Chinh do nhay VAD: MIC_SENS_LOW (chong on manh), MIC_SENS_BALANCED, MIC_SENS_HIGH. */
void mic_inmp441_set_sensitivity(mic_sensitivity_t sens);

/**
 * Tam ngung VAD trong duration_ms (vd: 350ms) khi Relay vua dong/ngat
 * de tranh tieng "tach" cua relay gay kich hoat nham mic.
 */
void mic_inmp441_notify_relay_click(uint32_t duration_ms);

/** Gui ngay ban tin trang thai JSON cua mic len MQTT (khi moi ket noi hoac duoc hoi). */
void mic_inmp441_publish_status_now(void);

#ifdef __cplusplus
}
#endif
