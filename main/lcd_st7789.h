#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "driver/gpio.h"
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * SO DO CHAN MAN HINH MAU IPS 1.3" 240x240 ST7789 (7 CHAN, KHONG CS)
 * TREN ESP32-C3 SUPERMINI (CHAY SONG SONG VOI RELAY + MIC INMP441 + LOA MAX98357A)
 *
 *   ST7789 GND  -> GND     (GND chung voi ESP32-C3, Relay, MAX98357A, INMP441 GND & L/R)
 *   ST7789 VCC  -> 3V3     (BAT BUOC 3.3V! TUYET DOI KHONG CAM 5V)
 *   ST7789 SCL  -> GPIO 0  (SPI2 SCLK — chuyen INMP441 L/R sang GND that!)
 *   ST7789 SDA  -> GPIO 1  (SPI2 MOSI — chuyen INMP441 GND sang GND that!)
 *   ST7789 DC   -> GPIO 2  (Data/Command — ngo vao CMOS tro khang cao, an toan boot)
 *   ST7789 RES  -> GPIO 21 (Hardware Reset — goi gpio_reset_pin truoc khi init)
 *   ST7789 BLK  -> 3V3     (hoac de trong — den nen sang 100%, tat/bat man bang lenh ST7789)
 * ============================================================================ */
#define LCD_ST7789_WIDTH            240
#define LCD_ST7789_HEIGHT           240
#define LCD_ST7789_SCL_GPIO         GPIO_NUM_0
#define LCD_ST7789_SDA_GPIO         GPIO_NUM_1
#define LCD_ST7789_DC_GPIO          GPIO_NUM_2
#define LCD_ST7789_RES_GPIO         GPIO_NUM_21
#define LCD_ST7789_SPI_CLOCK_HZ     (20 * 1000 * 1000)  // 20 MHz on dinh tren day cam Dupont
#define LCD_DEFAULT_SERVER_PORT     8186

typedef enum {
    CHIBI_HAPPY = 0,        // Vui ve / chao hoi / mac dinh (greet, boot, idle)
    CHIBI_LISTENING = 1,    // Dang lang nghe mic INMP441 / goi ten (wake, VAD active)
    CHIBI_LAMP_ON = 2,      // Bat den sang ruc ro (on, relay ON)
    CHIBI_LAMP_OFF = 3,     // Tat den diu nhe (off, relay OFF)
    CHIBI_COMFORT = 4,      // An ui, thuong yeu (mood - met/buon/nhac Khi Em Lon)
    CHIBI_SAD = 5,          // Buon / doi / rung rung (scold - bi mang/chui)
    CHIBI_LOVE = 6,         // Ngai ngung / hanh phuc (praise, thanks)
    CHIBI_LAUGH = 7,        // Cuoi tit mat tinh nghich (ask_joke)
    CHIBI_SLEEPY = 8,       // Ngu ngon / buon ngu (goodnight)
    CHIBI_HUNGRY = 9,       // Them an / hao hung (ask_food)
    CHIBI_THINKING = 10,    // Suy nghi / tra cuu (ask_time, ask_date, ask_weather, ask_lamp, timer_*)
    CHIBI_CONFUSED = 11,    // Ngo ngac / boi roi (unclear - khong nghe ro)
    CHIBI_EMOTION_COUNT
} chibi_emotion_t;

typedef void (*lcd_status_pub_cb_t)(const char *json_payload);

typedef struct {
    lcd_status_pub_cb_t on_status_publish;
} lcd_st7789_callbacks_t;

/**
 * Khoi tao SPI2 + man hinh IPS 240x240 ST7789 (SPI Mode 3 cho mach 7 chan khong CS),
 * hien ngay hinh chibi chao mung tu Flash va chay task render/stream anh tuy chinh.
 */
esp_err_t lcd_st7789_start(const lcd_st7789_callbacks_t *callbacks);

/** Cap nhat IP & Port cua Local AI Server (de tai anh nguoi dung upload qua HTTP). */
void lcd_st7789_set_server(const char *host, uint16_t port);

/** Cap nhat URL day du (ho tro ca HTTPS Render Cloud lan HTTP LAN). */
void lcd_st7789_set_server_url(const char *url);

/** Ve ma QR BLE Provisioning sac net tren man hinh IPS 240x240 khi cho cap Wi-Fi. */
bool lcd_st7789_show_qr(const char *qr_payload);

/** Hien 1 bieu cam chibi tich hop san trong Flash (<50ms, khong can mang). */
bool lcd_st7789_show_emotion(chibi_emotion_t emotion, bool pin_manual);

/** Hien bieu cam theo ten chuoi ("happy", "sad", "love", ...). */
bool lcd_st7789_show_emotion_name(const char *name, bool pin_manual);

/** Tu dong chon & hien bieu cam chibi phu hop voi 1 trong 19 ngu canh AI. */
bool lcd_st7789_show_for_intent(const char *intent, bool relay_is_on);

/** Tai va chieu anh tuy chinh (240x240 Baseline JPEG) tu Local AI Server qua HTTP stream. */
bool lcd_st7789_show_url(const char *path, bool pin_custom);

/** Thong bao trang thai dang thu am tu mic INMP441 de chibi gio tay lang nghe. */
void lcd_st7789_set_listening(bool listening, bool relay_is_on);

/** Thong bao trang thai Relay thay doi (bam nut / MQTT) de cap nhat chibi neu dang o che do Auto. */
void lcd_st7789_notify_relay_state(bool relay_is_on);

/** Bat/tat che do tu dong doi bieu cam theo ngu canh AI (false = giu nguyen anh dang ghim). */
void lcd_st7789_set_auto_mode(bool auto_mode);

/** Bat/tat hien thi man hinh (DISPON/DISPOFF). */
void lcd_st7789_set_display_on(bool on);

/** Xoay man hinh (0, 90, 180, 270 do) va luu vao NVS. */
void lcd_st7789_set_rotation(int deg);

/** Dao mau IPS (true = chuan man IPS 240x240 ST7789) va luu vao NVS. */
void lcd_st7789_set_invert(bool invert);

/** Tra ve ten chuoi cua bieu cam ung voi 1 intent AI. */
const char *lcd_st7789_emotion_name_for_intent(const char *intent, bool relay_is_on);

/** Kiem tra man hinh da khoi tao thanh cong chua. */
bool lcd_st7789_is_ready(void);

/** Gui ngay ban tin trang thai JSON cua man hinh len MQTT. */
void lcd_st7789_publish_status_now(void);

#ifdef __cplusplus
}
#endif
