#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "driver/gpio.h"
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * SO DO CHAN CHO MACH KHUECH DAI AM THANH I2S MAX98357A TREN ESP32-C3 SUPERMINI
 * (Khong can Breadboard — giu nguyen Mic INMP441 & Relay, chi chia day Y 5V/GND)
 *   MAX98357A LRC  -> GPIO 20 (I2S TX Word Select / LRCLK)
 *   MAX98357A BCLK -> GPIO 10 (I2S TX Bit Clock)
 *   MAX98357A DIN  -> GPIO 3  (I2S TX Data Out)
 *   MAX98357A GAIN -> De trong (mac dinh 9 dB)
 *   MAX98357A SD   -> De trong (mac dinh bat mono (L+R)/2)
 *   MAX98357A GND  -> Day chu Y Den (chung GND ESP32-C3 + Relay)
 *   MAX98357A Vin  -> Day chu Y Do  (chung 5V  ESP32-C3 + Relay)
 * ============================================================================ */
#define SPEAKER_I2S_LRC_GPIO        GPIO_NUM_20
#define SPEAKER_I2S_BCLK_GPIO       GPIO_NUM_10
#define SPEAKER_I2S_DIN_GPIO        GPIO_NUM_3

#define SPEAKER_SAMPLE_RATE_HZ      16000
#define SPEAKER_DEFAULT_SERVER_PORT 8186
#define SPEAKER_DEFAULT_VOLUME_PCT  100     // 100% mac dinh (ho tro tang cuong toi da 150% co soft-limiter chong re)
#define SPEAKER_MAX_VOLUME_PCT      150

typedef enum {
    SPEAKER_CHIME_READY = 0,    // Am "tinh-tong" nhe khi loa san sang
    SPEAKER_CHIME_BEEP_ON = 1,  // Bip ngan khi bat
    SPEAKER_CHIME_BEEP_OFF = 2, // Bip tram khi tat
} speaker_chime_t;

typedef void (*speaker_mute_mic_cb_t)(uint32_t duration_ms);
typedef void (*speaker_status_pub_cb_t)(const char *json_payload);

typedef struct {
    speaker_mute_mic_cb_t on_mute_mic;
    speaker_status_pub_cb_t on_status_publish;
} speaker_max98357_callbacks_t;

/**
 * Khoi tao kenh I2S0 TX doc lap (Simplex) cho MAX98357A (16kHz 16-bit Mono)
 * va chay task phat am thanh / streaming HTTP PCM16 tu Local AI Server.
 */
esp_err_t speaker_max98357_start(const speaker_max98357_callbacks_t *callbacks);

/** Cap nhat IP & Port cua Local AI Server (dong bo chung voi Mic INMP441). */
void speaker_max98357_set_server(const char *host, uint16_t port);

/** Cap nhat URL day du (ho tro ca HTTPS Render Cloud lan HTTP LAN). */
void speaker_max98357_set_server_url(const char *url);

/** Bat/tat loa MAX98357A (tu xa qua MQTT / Web). */
void speaker_max98357_set_enabled(bool enabled);

/** Chinh am luong phan mem 0..100% (khuyen dung 55..80% khi dung nguon USB laptop). */
void speaker_max98357_set_volume(int volume_pct);

/** Dung ngay luong am thanh dang phat. */
void speaker_max98357_stop_now(void);

/** Dua yeu cau phat 1 duong dan PCM16 tren Local AI Server (vd: "/api/esp32/speaker_pcm/abc123"). */
bool speaker_max98357_play_url(const char *path);

/** Phat am bao ngan noi bo (khong can mang). */
bool speaker_max98357_play_chime(speaker_chime_t chime);

/** Kiem tra loa MAX98357A da khoi tao va dang bat hay khong. */
bool speaker_max98357_is_active(void);

/** Gui ngay ban tin JSON trang thai loa len MQTT. */
void speaker_max98357_publish_status_now(void);

#ifdef __cplusplus
}
#endif
