#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <string.h>
#include <strings.h>
#include <stdbool.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"

#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_system.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "driver/gpio.h"
#include "mqtt_client.h"

#include "wifi_provisioning/manager.h"
#include "wifi_provisioning/scheme_ble.h"
#include "qrcode.h"
#include "audio_dsp.h"
#include "net_stream.h"
#include "mic_inmp441.h"
#include "speaker_max98357.h"
#include "lcd_st7789.h"

static const char *TAG = "EX01_RELAY_QR_MQTT";

/* ============================================================================
 * 1. CAU HINH BLE PROVISIONING (QUET QR KET NOI WI-FI CHO CHIP)
 *    Tuong thich 100% voi App Ex201 (localhost:8085 / vibeapp0101.web.app)
 *    va App chinh chu ESP BLE Prov (Android / iOS).
 * ============================================================================ */
// 1 = Moi lan khoi dong luon hien ma QR de quet ket noi Wi-Fi moi (tien demo)
// 0 = Tu nho Wi-Fi da ket noi trong NVS (nhan giu nut BOOT 3 giay de reset QR)
#define RESET_PROV_ON_BOOT          1

#define PROV_SEC2_USERNAME          "wifiprov"
#define PROV_SEC2_PWD               "abcd1234"
#define PROV_QR_VERSION             "v1"
#define PROV_TRANSPORT_BLE          "ble"
#define QRCODE_BASE_URL             "https://espressif.github.io/esp-jumpstart/qrcode.html"

/* ============================================================================
 * 2. CAU HINH MQTT BROKER & TOPICS
 * ============================================================================ */
// Mac dinh dung EMQX Public Broker (khong can mo Firewall, dieu khien moi noi)
// Neu dung EMQX Docker local: doi thanh "mqtt://<IP_MAY_TINH>:1883"
#define ESP_BROKER_URI              "mqtt://broker.emqx.io:1883"

// URL Backend AI Cloud (Render.com) mac dinh (de trong "" neu muon nap tu Web qua MQTT va luu NVS!)
// Vi du sau khi deploy len Render: "https://ex01-dybebong-ai.onrender.com"
#define DEFAULT_CLOUD_SERVER_URL    ""
#define NVS_SERVER_NAMESPACE        "srv_cfg"

#define MQTT_TOPIC_CMD              "/huakhanhduy/ex01/relay/cmd"
#define MQTT_TOPIC_STATE            "/huakhanhduy/ex01/relay/state"
#define MQTT_TOPIC_ONLINE           "/huakhanhduy/ex01/relay/online"
#define MQTT_TOPIC_VOICE_SERVER     "/huakhanhduy/ex01/voice/server"
#define MQTT_TOPIC_MIC_CMD          "/huakhanhduy/ex01/mic/cmd"
#define MQTT_TOPIC_MIC_STATE        "/huakhanhduy/ex01/mic/state"
#define MQTT_TOPIC_SPEAKER_CMD      "/huakhanhduy/ex01/speaker/cmd"
#define MQTT_TOPIC_SPEAKER_STATE    "/huakhanhduy/ex01/speaker/state"
#define MQTT_TOPIC_DISPLAY_CMD      "/huakhanhduy/ex01/display/cmd"
#define MQTT_TOPIC_DISPLAY_STATE    "/huakhanhduy/ex01/display/state"

/* ============================================================================
 * 3. CAU HINH CHAN GPIO CHO ESP32-C3 + MODULE RELAY DEN (GND | IN1 | VCC)
 * ============================================================================ */
// GPIO 4: chan an toan tren ESP32-C3 SuperMini (nam sat 5V & GND, khong gay loi boot)
// Neu ban cam day tin hieu vao GPIO 8 -> doi thanh GPIO_NUM_8
#define RELAY_GPIO                  GPIO_NUM_4

// Loai module Relay:
//   1 = Kich muc THAP (LOW = BAT / dong NO-COM) -> dung cho module Relay den (GND | IN1 | VCC)
//   0 = Kich muc CAO  (HIGH = BAT / dong NO-COM) -> doi thanh 0 neu test thay trang thai bi nguoc
#define RELAY_ACTIVE_LOW            1

#define RELAY_ON_LEVEL              (RELAY_ACTIVE_LOW ? 0 : 1)
#define RELAY_OFF_LEVEL             (RELAY_ACTIVE_LOW ? 1 : 0)

// LED xanh onboard tren ESP32-C3 SuperMini (GPIO 8, tich cuc muc thap)
#define STATUS_LED_GPIO             GPIO_NUM_8
#define STATUS_LED_ACTIVE_LOW       1
#define LED_ON_LEVEL                (STATUS_LED_ACTIVE_LOW ? 0 : 1)
#define LED_OFF_LEVEL               (STATUS_LED_ACTIVE_LOW ? 1 : 0)

// Nut BOOT (GPIO 9) tren ESP32-C3 SuperMini:
//   - Nhan nhanh (< 2.5s): Dao trang thai Relay tai cho (BAT/TAT)
//   - Nhan giu  (>= 3s)  : Xoa Wi-Fi & khoi dong lai de hien lai ma QR BLE
#define BOOT_BUTTON_GPIO            GPIO_NUM_9

/* ============================================================================
 * Security 2 (SRP6a) salt & verifier cho username="wifiprov", pop="abcd1234"
 * (Giong het Lab212_BLE_Provisioning)
 * ============================================================================ */
static const char sec2_salt[] = {
    0x03, 0x6e, 0xe0, 0xc7, 0xbc, 0xb9, 0xed, 0xa8, 0x4c, 0x9e, 0xac, 0x97, 0xd9, 0x3d, 0xec, 0xf4
};

static const char sec2_verifier[] = {
    0x7c, 0x7c, 0x85, 0x47, 0x65, 0x08, 0x94, 0x6d, 0xd6, 0x36, 0xaf, 0x37, 0xd7, 0xe8, 0x91, 0x43,
    0x78, 0xcf, 0xfd, 0x61, 0x6c, 0x59, 0xd2, 0xf8, 0x39, 0x08, 0x12, 0x72, 0x38, 0xde, 0x9e, 0x24,
    0xa4, 0x70, 0x26, 0x1c, 0xdf, 0xa9, 0x03, 0xc2, 0xb2, 0x70, 0xe7, 0xb1, 0x32, 0x24, 0xda, 0x11,
    0x1d, 0x97, 0x18, 0xdc, 0x60, 0x72, 0x08, 0xcc, 0x9a, 0xc9, 0x0c, 0x48, 0x27, 0xe2, 0xae, 0x89,
    0xaa, 0x16, 0x25, 0xb8, 0x04, 0xd2, 0x1a, 0x9b, 0x3a, 0x8f, 0x37, 0xf6, 0xe4, 0x3a, 0x71, 0x2e,
    0xe1, 0x27, 0x86, 0x6e, 0xad, 0xce, 0x28, 0xff, 0x54, 0x46, 0x60, 0x1f, 0xb9, 0x96, 0x87, 0xdc,
    0x57, 0x40, 0xa7, 0xd4, 0x6c, 0xc9, 0x77, 0x54, 0xdc, 0x16, 0x82, 0xf0, 0xed, 0x35, 0x6a, 0xc4,
    0x70, 0xad, 0x3d, 0x90, 0xb5, 0x81, 0x94, 0x70, 0xd7, 0xbc, 0x65, 0xb2, 0xd5, 0x18, 0xe0, 0x2e,
    0xc3, 0xa5, 0xf9, 0x68, 0xdd, 0x64, 0x7b, 0xb8, 0xb7, 0x3c, 0x9c, 0xfc, 0x00, 0xd8, 0x71, 0x7e,
    0xb7, 0x9a, 0x7c, 0xb1, 0xb7, 0xc2, 0xc3, 0x18, 0x34, 0x29, 0x32, 0x43, 0x3e, 0x00, 0x99, 0xe9,
    0x82, 0x94, 0xe3, 0xd8, 0x2a, 0xb0, 0x96, 0x29, 0xb7, 0xdf, 0x0e, 0x5f, 0x08, 0x33, 0x40, 0x76,
    0x52, 0x91, 0x32, 0x00, 0x9f, 0x97, 0x2c, 0x89, 0x6c, 0x39, 0x1e, 0xc8, 0x28, 0x05, 0x44, 0x17,
    0x3f, 0x68, 0x02, 0x8a, 0x9f, 0x44, 0x61, 0xd1, 0xf5, 0xa1, 0x7e, 0x5a, 0x70, 0xd2, 0xc7, 0x23,
    0x81, 0xcb, 0x38, 0x68, 0xe4, 0x2c, 0x20, 0xbc, 0x40, 0x57, 0x76, 0x17, 0xbd, 0x08, 0xb8, 0x96,
    0xbc, 0x26, 0xeb, 0x32, 0x46, 0x69, 0x35, 0x05, 0x8c, 0x15, 0x70, 0xd9, 0x1b, 0xe9, 0xbe, 0xcc,
    0xa9, 0x38, 0xa6, 0x67, 0xf0, 0xad, 0x50, 0x13, 0x19, 0x72, 0x64, 0xbf, 0x52, 0xc2, 0x34, 0xe2,
    0x1b, 0x11, 0x79, 0x74, 0x72, 0xbd, 0x34, 0x5b, 0xb1, 0xe2, 0xfd, 0x66, 0x73, 0xfe, 0x71, 0x64,
    0x74, 0xd0, 0x4e, 0xbc, 0x51, 0x24, 0x19, 0x40, 0x87, 0x0e, 0x92, 0x40, 0xe6, 0x21, 0xe7, 0x2d,
    0x4e, 0x37, 0x76, 0x2f, 0x2e, 0xe2, 0x68, 0xc7, 0x89, 0xe8, 0x32, 0x13, 0x42, 0x06, 0x84, 0x84,
    0x53, 0x4a, 0xb3, 0x0c, 0x1b, 0x4c, 0x8d, 0x1c, 0x51, 0x97, 0x19, 0xab, 0xae, 0x77, 0xff, 0xdb,
    0xec, 0xf0, 0x10, 0x95, 0x34, 0x33, 0x6b, 0xcb, 0x3e, 0x84, 0x0f, 0xb9, 0xd8, 0x5f, 0xb8, 0xa0,
    0xb8, 0x55, 0x53, 0x3e, 0x70, 0xf7, 0x18, 0xf5, 0xce, 0x7b, 0x4e, 0xbf, 0x27, 0xce, 0xce, 0xa8,
    0xb3, 0xbe, 0x40, 0xc5, 0xc5, 0x32, 0x29, 0x3e, 0x71, 0x64, 0x9e, 0xde, 0x8c, 0xf6, 0x75, 0xa1,
    0xe6, 0xf6, 0x53, 0xc8, 0x31, 0xa8, 0x78, 0xde, 0x50, 0x40, 0xf7, 0x62, 0xde, 0x36, 0xb2, 0xba
};

static esp_mqtt_client_handle_t s_mqtt_client = NULL;
static volatile bool s_mqtt_connected = false;
static volatile bool s_relay_is_on = false;
static volatile bool s_prov_failed = false;

/* ============================================================================
 * DIEU KHIEN RELAY & NUT BOOT
 * ============================================================================ */
static void relay_publish_state(void)
{
    if (s_mqtt_client != NULL && s_mqtt_connected)
    {
        const char *state_str = s_relay_is_on ? "ON" : "OFF";
        esp_mqtt_client_publish(s_mqtt_client, MQTT_TOPIC_STATE, state_str, 0, 1, 1);
        ESP_LOGI(TAG, "Published state '%s' -> %s", state_str, MQTT_TOPIC_STATE);
    }
}

static void relay_set(bool on, bool publish_mqtt)
{
    bool changed = (s_relay_is_on != on);
    s_relay_is_on = on;
    gpio_set_level(RELAY_GPIO, on ? RELAY_ON_LEVEL : RELAY_OFF_LEVEL);

    if (changed)
    {
        // Tam chan VAD 380ms de tieng "tach" cua Relay khong gay kich hoat nham mic INMP441
        mic_inmp441_notify_relay_click(380);
        lcd_st7789_notify_relay_state(on);
    }

    if (STATUS_LED_GPIO != RELAY_GPIO)
    {
        gpio_set_level(STATUS_LED_GPIO, on ? LED_ON_LEVEL : LED_OFF_LEVEL);
    }

    ESP_LOGI(TAG, ">>> RELAY (GPIO %d): %s (logic=%d)",
             (int)RELAY_GPIO,
             on ? "BAT / ON  [COM-NO DONG -> DEN SANG]" : "TAT / OFF [COM-NO MO   -> DEN TAT]",
             on ? RELAY_ON_LEVEL : RELAY_OFF_LEVEL);

    if (publish_mqtt)
    {
        relay_publish_state();
    }
}

static void relay_gpio_init(void)
{
    // Dat muc OFF truoc khi bat OUTPUT de tranh relay nhay khi khoi dong.
    // Voi module 5V kich muc THAP (ACTIVE_LOW = 1), dung che do Open-Drain (OUTPUT_OD)
    // de muc 0 keo IN1 xuong GND (BAT) va muc 1 tha noi High-Z (TAT sach hon voi GPIO 3.3V).
    gpio_reset_pin(RELAY_GPIO);
    gpio_set_level(RELAY_GPIO, RELAY_OFF_LEVEL);

    gpio_config_t relay_cfg = {
        .pin_bit_mask = (1ULL << RELAY_GPIO),
        .mode = RELAY_ACTIVE_LOW ? GPIO_MODE_OUTPUT_OD : GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = RELAY_ACTIVE_LOW ? GPIO_PULLDOWN_DISABLE : GPIO_PULLDOWN_ENABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&relay_cfg));
    gpio_set_level(RELAY_GPIO, RELAY_OFF_LEVEL);

    if (STATUS_LED_GPIO != RELAY_GPIO)
    {
        gpio_reset_pin(STATUS_LED_GPIO);
        gpio_set_level(STATUS_LED_GPIO, LED_OFF_LEVEL);
        gpio_set_direction(STATUS_LED_GPIO, GPIO_MODE_OUTPUT);
        gpio_set_level(STATUS_LED_GPIO, LED_OFF_LEVEL);
    }

    gpio_config_t btn_cfg = {
        .pin_bit_mask = (1ULL << BOOT_BUTTON_GPIO),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&btn_cfg));

    s_relay_is_on = false;
    ESP_LOGI(TAG, "Relay khoi tao an toan o trang thai OFF (GPIO %d, active_%s)",
             (int)RELAY_GPIO, RELAY_ACTIVE_LOW ? "LOW" : "HIGH");
}

static void button_task(void *arg)
{
    (void)arg;
    int last_level = 1;

    while (1)
    {
        int level = gpio_get_level(BOOT_BUTTON_GPIO);
        if (last_level == 1 && level == 0)
        {
            vTaskDelay(pdMS_TO_TICKS(50));
            if (gpio_get_level(BOOT_BUTTON_GPIO) == 0)
            {
                int held_ms = 50;
                bool reset_triggered = false;

                while (gpio_get_level(BOOT_BUTTON_GPIO) == 0)
                {
                    vTaskDelay(pdMS_TO_TICKS(50));
                    held_ms += 50;
                    if (held_ms >= 3000)
                    {
                        reset_triggered = true;
                        ESP_LOGW(TAG, "Giu nut BOOT >= 3s -> Xoa Wi-Fi & khoi dong lai che do quet QR BLE...");
                        relay_set(false, false);
                        esp_wifi_stop();
                        esp_wifi_restore();
                        vTaskDelay(pdMS_TO_TICKS(300));
                        esp_restart();
                    }
                }

                if (!reset_triggered)
                {
                    ESP_LOGI(TAG, "Nut BOOT duoc nhan -> Dao trang thai Relay tai cho");
                    relay_set(!s_relay_is_on, true);
                }
            }
        }
        last_level = level;
        vTaskDelay(pdMS_TO_TICKS(30));
    }
}

/* ============================================================================
 * XU LY LENH MQTT
 * ============================================================================ */
static bool contains_icase(const char *haystack, const char *needle)
{
    if (!haystack || !needle || !*needle)
    {
        return false;
    }
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++)
    {
        if (strncasecmp(p, needle, nlen) == 0)
        {
            return true;
        }
    }
    return false;
}

static void handle_relay_command(const char *data, int len)
{
    char buf[128] = {0};
    int copy_len = (len < (int)sizeof(buf) - 1) ? len : (int)sizeof(buf) - 1;
    if (copy_len > 0 && data != NULL)
    {
        memcpy(buf, data, copy_len);
    }

    char *s = buf;
    while (*s == ' ' || *s == '\r' || *s == '\n' || *s == '\t')
    {
        s++;
    }
    int slen = (int)strlen(s);
    while (slen > 0 && (s[slen - 1] == ' ' || s[slen - 1] == '\r' || s[slen - 1] == '\n' || s[slen - 1] == '\t'))
    {
        s[--slen] = '\0';
    }

    if (strcasecmp(s, "ON") == 0 ||
        strcmp(s, "1") == 0 ||
        strcasecmp(s, "true") == 0 ||
        contains_icase(s, "\"relay\":1") ||
        contains_icase(s, "\"relay\": 1") ||
        contains_icase(s, "\"state\":\"on\"") ||
        contains_icase(s, "\"state\": \"on\"") ||
        contains_icase(s, "\"led\":1") ||
        contains_icase(s, "\"led\": 1"))
    {
        relay_set(true, true);
    }
    else if (strcasecmp(s, "OFF") == 0 ||
             strcmp(s, "0") == 0 ||
             strcasecmp(s, "false") == 0 ||
             contains_icase(s, "\"relay\":0") ||
             contains_icase(s, "\"relay\": 0") ||
             contains_icase(s, "\"state\":\"off\"") ||
             contains_icase(s, "\"state\": \"off\"") ||
             contains_icase(s, "\"led\":0") ||
             contains_icase(s, "\"led\": 0"))
    {
        relay_set(false, true);
    }
    else if (strcasecmp(s, "TOGGLE") == 0)
    {
        relay_set(!s_relay_is_on, true);
    }
    else if (strcasecmp(s, "STATUS") == 0 || strcmp(s, "?") == 0)
    {
        relay_publish_state();
    }
    else
    {
        ESP_LOGW(TAG, "Lenh khong hop le: '%s' (Ho tro: ON, OFF, 1, 0, TOGGLE, STATUS)", s);
    }
}

static char s_last_qr_payload[168] = {0};

static void save_cloud_server_url_nvs(const char *url)
{
    nvs_handle_t h;
    if (nvs_open(NVS_SERVER_NAMESPACE, NVS_READWRITE, &h) == ESP_OK)
    {
        if (url && url[0])
        {
            nvs_set_str(h, "url", url);
        }
        else
        {
            nvs_erase_key(h, "url");
        }
        nvs_commit(h);
        nvs_close(h);
    }
}

static bool load_cloud_server_url_nvs(char *out, size_t out_sz)
{
    if (!out || out_sz < 8)
    {
        return false;
    }
    out[0] = '\0';
    nvs_handle_t h;
    if (nvs_open(NVS_SERVER_NAMESPACE, NVS_READONLY, &h) == ESP_OK)
    {
        size_t len = out_sz;
        esp_err_t err = nvs_get_str(h, "url", out, &len);
        nvs_close(h);
        if (err == ESP_OK && out[0] != '\0')
        {
            return true;
        }
    }
    if (DEFAULT_CLOUD_SERVER_URL[0] != '\0')
    {
        strncpy(out, DEFAULT_CLOUD_SERVER_URL, out_sz - 1);
        out[out_sz - 1] = '\0';
        return true;
    }
    return false;
}

static void apply_ai_server_url(const char *url, bool persist_nvs)
{
    net_endpoint_t ep = {0};
    if (!net_parse_url(url, MIC_DEFAULT_SERVER_PORT, &ep))
    {
        return;
    }
    char normalized[128] = {0};
    net_format_url(&ep, normalized, sizeof(normalized));
    if (persist_nvs)
    {
        save_cloud_server_url_nvs(normalized);
        ESP_LOGI(TAG, ">>> Da luu Cloud AI Server vao NVS: %s", normalized);
    }
    mic_inmp441_set_server_url(normalized);
    speaker_max98357_set_server_url(normalized);
    lcd_st7789_set_server_url(normalized);
}

static void handle_voice_server_msg(const char *data, int len)
{
    char buf[220] = {0};
    int copy_len = (len < (int)sizeof(buf) - 1) ? len : (int)sizeof(buf) - 1;
    if (copy_len <= 0 || data == NULL)
    {
        return;
    }
    memcpy(buf, data, copy_len);

    // Xoa Cloud URL da luu trong NVS neu nhan "CLEAR"
    if (strcasecmp(buf, "CLEAR") == 0)
    {
        save_cloud_server_url_nvs("");
        ESP_LOGW(TAG, "Da xoa Cloud AI Server khoi NVS -> tro lai che do do tim LAN.");
        return;
    }

    // Ho tro:
    //   1) JSON Cloud: {"url":"https://ex01-dybebong-ai.onrender.com"} (tu luu NVS!)
    //   2) JSON LAN  : {"host":"192.168.1.10","port":8186}
    //   3) Chuoi URL : "https://..." hoac "http://192.168.1.10:8186" hoac "192.168.1.10:8186"
    char url_buf[160] = {0};
    bool persist = contains_icase(buf, "\"persist\":true") || contains_icase(buf, "\"persist\": true");

    const char *up = strstr(buf, "\"url\"");
    if (up)
    {
        up = strchr(up + 5, '"');
        if (up)
        {
            up++;
            size_t i = 0;
            while (*up && *up != '"' && i < sizeof(url_buf) - 1)
            {
                url_buf[i++] = *up++;
            }
            url_buf[i] = '\0';
        }
    }
    else if (strstr(buf, "\"host\""))
    {
        char host[96] = {0};
        uint16_t port = MIC_DEFAULT_SERVER_PORT;
        const char *hp = strstr(buf, "\"host\"");
        hp = strchr(hp + 6, '"');
        if (hp)
        {
            hp++;
            size_t i = 0;
            while (*hp && *hp != '"' && i < sizeof(host) - 1)
            {
                host[i++] = *hp++;
            }
            host[i] = '\0';
        }
        const char *pp = strstr(buf, "\"port\"");
        if (pp)
        {
            pp = strchr(pp + 6, ':');
            if (pp)
            {
                int pv = atoi(pp + 1);
                if (pv > 0 && pv < 65536)
                {
                    port = (uint16_t)pv;
                }
            }
        }
        if (host[0] != '\0')
        {
            if (strncasecmp(host, "http://", 7) == 0 || strncasecmp(host, "https://", 8) == 0)
            {
                strncpy(url_buf, host, sizeof(url_buf) - 1);
            }
            else if (port == 443)
            {
                snprintf(url_buf, sizeof(url_buf), "https://%s", host);
            }
            else
            {
                snprintf(url_buf, sizeof(url_buf), "http://%s:%u", host, (unsigned)port);
            }
        }
    }
    else
    {
        strncpy(url_buf, buf, sizeof(url_buf) - 1);
    }

    if (url_buf[0] != '\0')
    {
        net_endpoint_t ep = {0};
        if (net_parse_url(url_buf, MIC_DEFAULT_SERVER_PORT, &ep))
        {
            // Neu la HTTPS Cloud (Render/HF/Cloud Run) -> tu dong luu NVS de lan sau cam nguon chay doc lap luon!
            bool should_save = persist || ep.use_tls;
            apply_ai_server_url(url_buf, should_save);
        }
    }
}

static void handle_mic_command(const char *data, int len)
{
    char buf[128] = {0};
    int copy_len = (len < (int)sizeof(buf) - 1) ? len : (int)sizeof(buf) - 1;
    if (copy_len <= 0 || data == NULL)
    {
        return;
    }
    memcpy(buf, data, copy_len);

    if (strcasecmp(buf, "ENABLE") == 0 || strcasecmp(buf, "ON") == 0 || strcmp(buf, "1") == 0)
    {
        mic_inmp441_set_enabled(true);
    }
    else if (strcasecmp(buf, "DISABLE") == 0 || strcasecmp(buf, "OFF") == 0 || strcmp(buf, "0") == 0)
    {
        mic_inmp441_set_enabled(false);
    }
    else if (strcasecmp(buf, "SENS:LOW") == 0 || strcasecmp(buf, "SENS:NOISY") == 0)
    {
        mic_inmp441_set_sensitivity(MIC_SENS_LOW);
    }
    else if (strcasecmp(buf, "SENS:BALANCED") == 0 || strcasecmp(buf, "SENS:MED") == 0)
    {
        mic_inmp441_set_sensitivity(MIC_SENS_BALANCED);
    }
    else if (strcasecmp(buf, "SENS:HIGH") == 0 || strcasecmp(buf, "SENS:SENSITIVE") == 0)
    {
        mic_inmp441_set_sensitivity(MIC_SENS_HIGH);
    }
    else if (strncasecmp(buf, "MUTE:", 5) == 0)
    {
        int ms = atoi(buf + 5);
        if (ms < 0) ms = 0;
        if (ms > 15000) ms = 15000; // Gioi han toi da 15s moi luot de khong bao gio bi ket mute lau
        mic_inmp441_notify_relay_click((uint32_t)ms);
    }
    else if (strncasecmp(buf, "SERVER:", 7) == 0)
    {
        handle_voice_server_msg(buf + 7, (int)strlen(buf + 7));
    }
    else if (strcasecmp(buf, "DSP:WIENER_ON") == 0)
    {
        audio_dsp_set_wiener_enabled(true);
        ESP_LOGI(TAG, "DSP On-Chip Wiener Filter -> BAT");
        mic_inmp441_publish_status_now();
    }
    else if (strcasecmp(buf, "DSP:WIENER_OFF") == 0)
    {
        audio_dsp_set_wiener_enabled(false);
        ESP_LOGI(TAG, "DSP On-Chip Wiener Filter -> TAT");
        mic_inmp441_publish_status_now();
    }
    else if (strcasecmp(buf, "DSP:AEC_ON") == 0)
    {
        audio_dsp_set_aec_enabled(true);
        ESP_LOGI(TAG, "DSP On-Chip NLMS AEC -> BAT");
        mic_inmp441_publish_status_now();
    }
    else if (strcasecmp(buf, "DSP:AEC_OFF") == 0)
    {
        audio_dsp_set_aec_enabled(false);
        ESP_LOGI(TAG, "DSP On-Chip NLMS AEC -> TAT");
        mic_inmp441_publish_status_now();
    }
    else if (strcasecmp(buf, "STATUS") == 0)
    {
        mic_inmp441_publish_status_now();
    }
}

static void handle_speaker_command(const char *data, int len)
{
    char buf[160] = {0};
    int copy_len = (len < (int)sizeof(buf) - 1) ? len : (int)sizeof(buf) - 1;
    if (copy_len <= 0 || data == NULL)
    {
        return;
    }
    memcpy(buf, data, copy_len);

    if (strcasecmp(buf, "ENABLE") == 0 || strcasecmp(buf, "ON") == 0 || strcmp(buf, "1") == 0)
    {
        speaker_max98357_set_enabled(true);
    }
    else if (strcasecmp(buf, "DISABLE") == 0 || strcasecmp(buf, "OFF") == 0 || strcmp(buf, "0") == 0)
    {
        speaker_max98357_set_enabled(false);
    }
    else if (strcasecmp(buf, "STOP") == 0)
    {
        speaker_max98357_stop_now();
    }
    else if (strcasecmp(buf, "TEST") == 0)
    {
        speaker_max98357_play_url("/api/esp32/speaker_pcm/test");
    }
    else if (strcasecmp(buf, "CHIME") == 0)
    {
        speaker_max98357_play_chime(SPEAKER_CHIME_READY);
    }
    else if (strncasecmp(buf, "VOL:", 4) == 0)
    {
        speaker_max98357_set_volume(atoi(buf + 4));
    }
    else if (strncasecmp(buf, "PLAY:", 5) == 0)
    {
        speaker_max98357_play_url(buf + 5);
    }
    else if (strcasecmp(buf, "STATUS") == 0)
    {
        speaker_max98357_publish_status_now();
    }
}

static void handle_display_command(const char *data, int len)
{
    char buf[192] = {0};
    int copy_len = (len < (int)sizeof(buf) - 1) ? len : (int)sizeof(buf) - 1;
    if (copy_len <= 0 || data == NULL)
    {
        return;
    }
    memcpy(buf, data, copy_len);

    if (strncasecmp(buf, "EMOTION:", 8) == 0)
    {
        lcd_st7789_set_auto_mode(true);
        lcd_st7789_show_emotion_name(buf + 8, false);
    }
    else if (strncasecmp(buf, "PIN:", 4) == 0)
    {
        lcd_st7789_show_emotion_name(buf + 4, true);
    }
    else if (strncasecmp(buf, "INTENT:", 7) == 0)
    {
        lcd_st7789_show_for_intent(buf + 7, s_relay_is_on);
    }
    else if (strncasecmp(buf, "URL:", 4) == 0)
    {
        lcd_st7789_show_url(buf + 4, true);
    }
    else if (strncasecmp(buf, "URL_TEMP:", 9) == 0)
    {
        lcd_st7789_show_url(buf + 9, false);
    }
    else if (strcasecmp(buf, "AUTO:1") == 0 || strcasecmp(buf, "AUTO:ON") == 0)
    {
        lcd_st7789_set_auto_mode(true);
        lcd_st7789_show_emotion(s_relay_is_on ? CHIBI_LAMP_ON : CHIBI_HAPPY, false);
    }
    else if (strcasecmp(buf, "AUTO:0") == 0 || strcasecmp(buf, "AUTO:OFF") == 0)
    {
        lcd_st7789_set_auto_mode(false);
    }
    else if (strcasecmp(buf, "ON") == 0 || strcasecmp(buf, "ENABLE") == 0 || strcmp(buf, "1") == 0)
    {
        lcd_st7789_set_display_on(true);
    }
    else if (strcasecmp(buf, "OFF") == 0 || strcasecmp(buf, "DISABLE") == 0 || strcmp(buf, "0") == 0)
    {
        lcd_st7789_set_display_on(false);
    }
    else if (strncasecmp(buf, "ROT:", 4) == 0)
    {
        lcd_st7789_set_rotation(atoi(buf + 4));
    }
    else if (strncasecmp(buf, "INVERT:", 7) == 0)
    {
        lcd_st7789_set_invert(atoi(buf + 7) != 0);
    }
    else if (strcasecmp(buf, "STATUS") == 0)
    {
        lcd_st7789_publish_status_now();
    }
}

static void on_mic_voice_command(const char *mqtt_cmd, const char *intent, float confidence)
{
    ESP_LOGI(TAG, ">>> LENH GIONG NOI TU MIC INMP441: intent=%s (%.1f%%) -> Relay %s",
             intent ? intent : "?", confidence * 100.0f, mqtt_cmd ? mqtt_cmd : "?");
    if (!mqtt_cmd)
    {
        return;
    }
    if (strcasecmp(mqtt_cmd, "ON") == 0)
    {
        relay_set(true, true);
    }
    else if (strcasecmp(mqtt_cmd, "OFF") == 0)
    {
        relay_set(false, true);
    }
    else if (strcasecmp(mqtt_cmd, "TOGGLE") == 0)
    {
        relay_set(!s_relay_is_on, true);
    }
}

static void on_mic_voice_reply(const char *reply_pcm_url, const char *intent, int duration_ms)
{
    ESP_LOGI(TAG, ">>> PHAT GIONG TRA LOI QUA LOA MAX98357A: intent=%s (%dms) -> %s",
             intent ? intent : "?", duration_ms, reply_pcm_url ? reply_pcm_url : "-");
    if (reply_pcm_url && reply_pcm_url[0] != '\0')
    {
        speaker_max98357_play_url(reply_pcm_url);
    }
}

static void on_mic_voice_intent(const char *intent, float confidence, bool is_relevant, bool is_dedup)
{
    (void)confidence;
    if (is_dedup)
    {
        return;
    }
    if (is_relevant && intent && intent[0] != '\0')
    {
        lcd_st7789_show_for_intent(intent, s_relay_is_on);
    }
    else if (intent && strcasecmp(intent, "unclear") == 0)
    {
        lcd_st7789_show_for_intent("unclear", s_relay_is_on);
    }
    else
    {
        // Hoi thoai ngoai le / echo_muted -> tro lai bieu cam than thien nhe nhang
        lcd_st7789_show_for_intent("happy", s_relay_is_on);
    }
}

static void on_mic_listening_state(bool listening)
{
    lcd_st7789_set_listening(listening, s_relay_is_on);
}

static void on_mic_server_updated(const char *host, uint16_t port)
{
    if (host && (strncasecmp(host, "http://", 7) == 0 || strncasecmp(host, "https://", 8) == 0))
    {
        speaker_max98357_set_server_url(host);
        lcd_st7789_set_server_url(host);
    }
    else
    {
        speaker_max98357_set_server(host, port);
        lcd_st7789_set_server(host, port);
    }
}

static bool query_relay_state(void)
{
    return s_relay_is_on;
}

static bool query_speaker_ready(void)
{
    return speaker_max98357_is_active();
}

static void on_mic_status_publish(const char *json_payload)
{
    if (s_mqtt_client != NULL && s_mqtt_connected && json_payload != NULL)
    {
        esp_mqtt_client_publish(s_mqtt_client, MQTT_TOPIC_MIC_STATE, json_payload, 0, 1, 1);
    }
}

static void on_speaker_mute_mic(uint32_t duration_ms)
{
    mic_inmp441_notify_relay_click(duration_ms);
}

static void on_speaker_status_publish(const char *json_payload)
{
    if (s_mqtt_client != NULL && s_mqtt_connected && json_payload != NULL)
    {
        esp_mqtt_client_publish(s_mqtt_client, MQTT_TOPIC_SPEAKER_STATE, json_payload, 0, 1, 1);
    }
}

static void on_display_status_publish(const char *json_payload)
{
    if (s_mqtt_client != NULL && s_mqtt_connected && json_payload != NULL)
    {
        esp_mqtt_client_publish(s_mqtt_client, MQTT_TOPIC_DISPLAY_STATE, json_payload, 0, 1, 1);
    }
}

static void mqtt_event_handler(void *handler_args, esp_event_base_t base, int32_t event_id, void *event_data)
{
    (void)handler_args;
    (void)base;
    esp_mqtt_event_handle_t event = event_data;

    switch ((esp_mqtt_event_id_t)event_id)
    {
    case MQTT_EVENT_CONNECTED:
        s_mqtt_connected = true;
        ESP_LOGI(TAG, ">>> MQTT CONNECTED to %s!", ESP_BROKER_URI);
        esp_mqtt_client_publish(event->client, MQTT_TOPIC_ONLINE, "online", 0, 1, 1);
        esp_mqtt_client_subscribe(event->client, MQTT_TOPIC_CMD, 1);
        esp_mqtt_client_subscribe(event->client, MQTT_TOPIC_VOICE_SERVER, 1);
        esp_mqtt_client_subscribe(event->client, MQTT_TOPIC_MIC_CMD, 1);
        esp_mqtt_client_subscribe(event->client, MQTT_TOPIC_SPEAKER_CMD, 1);
        esp_mqtt_client_subscribe(event->client, MQTT_TOPIC_DISPLAY_CMD, 1);
        relay_publish_state();
        mic_inmp441_publish_status_now();
        speaker_max98357_publish_status_now();
        lcd_st7789_publish_status_now();
        break;

    case MQTT_EVENT_DISCONNECTED:
        s_mqtt_connected = false;
        ESP_LOGW(TAG, "MQTT Disconnected! Dang tu dong ket noi lai...");
        break;

    case MQTT_EVENT_SUBSCRIBED:
        ESP_LOGI(TAG, "Subscribed (msg_id=%d) -> San sang DEN AC + MIC + LOA + MAN HINH IPS ST7789!", event->msg_id);
        break;

    case MQTT_EVENT_DATA:
        ESP_LOGI(TAG, "MQTT RX -> TOPIC=%.*s | DATA=%.*s",
                 event->topic_len, event->topic,
                 event->data_len, event->data_len > 0 ? event->data : "");
        if (event->topic_len == (int)strlen(MQTT_TOPIC_CMD) &&
            strncmp(event->topic, MQTT_TOPIC_CMD, event->topic_len) == 0)
        {
            handle_relay_command(event->data, event->data_len);
        }
        else if (event->topic_len == (int)strlen(MQTT_TOPIC_VOICE_SERVER) &&
                 strncmp(event->topic, MQTT_TOPIC_VOICE_SERVER, event->topic_len) == 0)
        {
            handle_voice_server_msg(event->data, event->data_len);
        }
        else if (event->topic_len == (int)strlen(MQTT_TOPIC_MIC_CMD) &&
                 strncmp(event->topic, MQTT_TOPIC_MIC_CMD, event->topic_len) == 0)
        {
            handle_mic_command(event->data, event->data_len);
        }
        else if (event->topic_len == (int)strlen(MQTT_TOPIC_SPEAKER_CMD) &&
                 strncmp(event->topic, MQTT_TOPIC_SPEAKER_CMD, event->topic_len) == 0)
        {
            handle_speaker_command(event->data, event->data_len);
        }
        else if (event->topic_len == (int)strlen(MQTT_TOPIC_DISPLAY_CMD) &&
                 strncmp(event->topic, MQTT_TOPIC_DISPLAY_CMD, event->topic_len) == 0)
        {
            handle_display_command(event->data, event->data_len);
        }
        break;

    case MQTT_EVENT_ERROR:
        ESP_LOGE(TAG, "MQTT_EVENT_ERROR! Kiem tra ket noi Internet / Broker.");
        break;

    default:
        break;
    }
}

static void mqtt_app_start(void)
{
    if (s_mqtt_client != NULL)
    {
        return;
    }

    ESP_LOGI(TAG, "Khoi dong MQTT Client -> %s", ESP_BROKER_URI);
    esp_mqtt_client_config_t mqtt_cfg = {
        .broker.address.uri = ESP_BROKER_URI,
        .session.last_will = {
            .topic = MQTT_TOPIC_ONLINE,
            .msg = "offline",
            .msg_len = 7,
            .qos = 1,
            .retain = 1,
        },
    };

    s_mqtt_client = esp_mqtt_client_init(&mqtt_cfg);
    esp_mqtt_client_register_event(s_mqtt_client, ESP_EVENT_ANY_ID, mqtt_event_handler, NULL);
    esp_mqtt_client_start(s_mqtt_client);
}

/* ============================================================================
 * BLE WI-FI PROVISIONING (QUET MA QR)
 * ============================================================================ */
static void get_device_service_name(char *service_name, size_t max)
{
    uint8_t eth_mac[6];
    esp_wifi_get_mac(WIFI_IF_STA, eth_mac);
    snprintf(service_name, max, "PROV_%02X%02X%02X", eth_mac[3], eth_mac[4], eth_mac[5]);
}

static esp_err_t custom_prov_data_handler(uint32_t session_id, const uint8_t *inbuf, ssize_t inlen,
                                          uint8_t **outbuf, ssize_t *outlen, void *priv_data)
{
    (void)session_id;
    (void)priv_data;
    if (inbuf)
    {
        ESP_LOGI(TAG, "Received custom-data: %.*s", (int)inlen, (const char *)inbuf);
    }
    const char response[] = "SUCCESS";
    *outbuf = (uint8_t *)strdup(response);
    if (*outbuf == NULL)
    {
        return ESP_ERR_NO_MEM;
    }
    *outlen = (ssize_t)(strlen(response) + 1);
    return ESP_OK;
}

static void wifi_prov_print_qr(const char *name, const char *username, const char *pop, const char *transport)
{
    if (!name || !transport)
    {
        return;
    }
    char payload[160] = {0};
    snprintf(payload, sizeof(payload),
             "{\"ver\":\"%s\",\"name\":\"%s\",\"username\":\"%s\",\"pop\":\"%s\",\"transport\":\"%s\"}",
             PROV_QR_VERSION, name, username, pop, transport);

    strncpy(s_last_qr_payload, payload, sizeof(s_last_qr_payload) - 1);
    s_last_qr_payload[sizeof(s_last_qr_payload) - 1] = '\0';

    // Ve ngay ma QR BLE Provisioning sac net len man hinh IPS 240x240 ST7789 (quet duoc ngay khong can PC!)
    lcd_st7789_show_qr(payload);

    printf("\n");
    ESP_LOGI(TAG, "============================================================");
    ESP_LOGI(TAG, "  QUET MA QR BEN DUOI BANG APP EX201 HOAC ESP BLE PROV");
    ESP_LOGI(TAG, "  Ten BLE  : %s", name);
    ESP_LOGI(TAG, "  Username : %s   |   PoP: %s", username, pop);
    ESP_LOGI(TAG, "============================================================");

    esp_qrcode_config_t cfg = ESP_QRCODE_CONFIG_DEFAULT();
    esp_qrcode_generate(&cfg, payload);

    ESP_LOGI(TAG, "QR JSON (co the copy dan truc tiep vao App Web Ex201):");
    ESP_LOGI(TAG, "%s", payload);
    ESP_LOGI(TAG, "Link xem QR tren trinh duyet:\n%s?data=%s", QRCODE_BASE_URL, payload);
    printf("\n");
}

static void event_handler(void *arg, esp_event_base_t event_base, int32_t event_id, void *event_data)
{
    (void)arg;
    static int retries = 0;

    if (event_base == WIFI_PROV_EVENT)
    {
        switch (event_id)
        {
        case WIFI_PROV_START:
            ESP_LOGI(TAG, "BLE Provisioning da san sang! Hay quet QR de cap Wi-Fi 2.4GHz cho chip.");
            break;
        case WIFI_PROV_CRED_RECV:
        {
            wifi_sta_config_t *wifi_sta_cfg = (wifi_sta_config_t *)event_data;
            s_prov_failed = false;
            retries = 0;
            lcd_st7789_show_emotion(CHIBI_THINKING, false);
            ESP_LOGI(TAG, "Da nhan thong tin Wi-Fi qua BLE:\n\tSSID     : %s\n\tPassword : %s",
                     (const char *)wifi_sta_cfg->ssid,
                     (const char *)wifi_sta_cfg->password);
            break;
        }
        case WIFI_PROV_CRED_FAIL:
        {
            wifi_prov_sta_fail_reason_t *reason = (wifi_prov_sta_fail_reason_t *)event_data;
            ESP_LOGE(TAG, "Ket noi Wi-Fi that bai! Ly do: %s",
                     (*reason == WIFI_PROV_STA_AUTH_ERROR)
                         ? "Sai mat khau Wi-Fi (Auth Error)"
                         : "Khong tim thay mang Wi-Fi 2.4GHz (AP Not Found)");
            retries++;
            if (retries >= CONFIG_EXAMPLE_PROV_MGR_MAX_RETRY_CNT)
            {
                ESP_LOGW(TAG, "Qua so lan thu -> Reset phien Provisioning, vui long gui lai Wi-Fi!");
                s_prov_failed = true;
                wifi_prov_mgr_reset_sm_state_on_failure();
                retries = 0;
                if (s_last_qr_payload[0] != '\0')
                {
                    lcd_st7789_show_qr(s_last_qr_payload);
                }
            }
            break;
        }
        case WIFI_PROV_CRED_SUCCESS:
            ESP_LOGI(TAG, ">>> PROVISIONING THANH CONG! Chip da ket noi Wi-Fi!");
            s_prov_failed = false;
            retries = 0;
            break;
        case WIFI_PROV_END:
            ESP_LOGI(TAG, "Ket thuc BLE Provisioning -> Giai phong RAM BLE.");
            wifi_prov_mgr_deinit();
            break;
        default:
            break;
        }
    }
    else if (event_base == WIFI_EVENT)
    {
        switch (event_id)
        {
        case WIFI_EVENT_STA_START:
            esp_wifi_connect();
            break;
        case WIFI_EVENT_STA_DISCONNECTED:
            if (!s_prov_failed)
            {
                ESP_LOGW(TAG, "Mat ket noi Wi-Fi. Dang thu ket noi lai...");
                esp_wifi_connect();
            }
            break;
        default:
            break;
        }
    }
    else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP)
    {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, ">>> WI-FI DA CO IP: " IPSTR " -> Ket noi MQTT, Mic INMP441, Loa MAX98357A & Chibi ST7789!",
                 IP2STR(&event->ip_info.ip));

        // Chuyen man hinh tu ma QR sang Chibi chao mung vui ve ngay khi vao Wi-Fi!
        lcd_st7789_show_emotion(CHIBI_HAPPY, false);

        // Nap san Cloud AI Server URL da luu trong NVS (hoac DEFAULT_CLOUD_SERVER_URL) -> chay doc lap khong can PC!
        char saved_url[128] = {0};
        if (load_cloud_server_url_nvs(saved_url, sizeof(saved_url)))
        {
            ESP_LOGI(TAG, ">>> Su dung Cloud AI Server: %s", saved_url);
            apply_ai_server_url(saved_url, false);
        }

        mqtt_app_start();

        mic_inmp441_callbacks_t mic_cbs = {
            .on_voice_cmd = on_mic_voice_command,
            .on_voice_reply = on_mic_voice_reply,
            .on_voice_intent = on_mic_voice_intent,
            .on_listening_state = on_mic_listening_state,
            .on_server_updated = on_mic_server_updated,
            .get_relay_state = query_relay_state,
            .get_speaker_ready = query_speaker_ready,
            .on_status_publish = on_mic_status_publish,
        };
        mic_inmp441_start(&mic_cbs);

        speaker_max98357_callbacks_t spk_cbs = {
            .on_mute_mic = on_speaker_mute_mic,
            .on_status_publish = on_speaker_status_publish,
        };
        speaker_max98357_start(&spk_cbs);
    }
    else if (event_base == PROTOCOMM_TRANSPORT_BLE_EVENT)
    {
        if (event_id == PROTOCOMM_TRANSPORT_BLE_CONNECTED)
        {
            ESP_LOGI(TAG, "BLE: Dien thoai / Web App da ket noi voi chip!");
        }
        else if (event_id == PROTOCOMM_TRANSPORT_BLE_DISCONNECTED)
        {
            ESP_LOGI(TAG, "BLE: Da ngat ket noi.");
        }
    }
    else if (event_base == PROTOCOMM_SECURITY_SESSION_EVENT)
    {
        if (event_id == PROTOCOMM_SECURITY_SESSION_SETUP_OK)
        {
            ESP_LOGI(TAG, "BLE Security 2: Thiet lap phien bao mat thanh cong!");
        }
        else if (event_id == PROTOCOMM_SECURITY_SESSION_CREDENTIALS_MISMATCH)
        {
            ESP_LOGE(TAG, "BLE Security 2: Sai username/PoP (dung: wifiprov / abcd1234)!");
        }
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND)
    {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_LOGI(TAG, "============================================================");
    ESP_LOGI(TAG, "  EX01 (EX 2.02) - DIEU KHIEN DEN AC QUA MQTT + QUET QR BLE");
    ESP_LOGI(TAG, "  Broker  : %s", ESP_BROKER_URI);
    ESP_LOGI(TAG, "  Cmd     : %s", MQTT_TOPIC_CMD);
    ESP_LOGI(TAG, "  State   : %s", MQTT_TOPIC_STATE);
    ESP_LOGI(TAG, "  Relay   : GPIO %d (Active %s)", (int)RELAY_GPIO, RELAY_ACTIVE_LOW ? "LOW" : "HIGH");
    ESP_LOGI(TAG, "  Mic I2S : INMP441 (VDD=3V3 | GND=GND | L/R=GND | SCK=GPIO%d | WS=GPIO%d | SD=GPIO%d)",
             (int)MIC_I2S_SCK_GPIO, (int)MIC_I2S_WS_GPIO, (int)MIC_I2S_SD_GPIO);
    ESP_LOGI(TAG, "  Loa I2S : MAX98357A (Vin=5V | GND=GND | LRC=GPIO%d | BCLK=GPIO%d | DIN=GPIO%d | Vol=%d%%)",
             (int)SPEAKER_I2S_LRC_GPIO, (int)SPEAKER_I2S_BCLK_GPIO, (int)SPEAKER_I2S_DIN_GPIO,
             (int)SPEAKER_DEFAULT_VOLUME_PCT);
    ESP_LOGI(TAG, "  LCD IPS : ST7789 240x240 (VCC=3V3 | GND=GND | SCL=GPIO%d | SDA=GPIO%d | DC=GPIO%d | RES=GPIO%d | BLK=3V3)",
             (int)LCD_ST7789_SCL_GPIO, (int)LCD_ST7789_SDA_GPIO,
             (int)LCD_ST7789_DC_GPIO, (int)LCD_ST7789_RES_GPIO);
    ESP_LOGI(TAG, "  DSP     : 24->16bit@16kHz | HPF 90Hz + Notch 50Hz | Wiener 256-pt | VAD 300/560ms | NLMS AEC | Soft-Limiter");
    ESP_LOGI(TAG, "  Nut BOOT: Nhan nhanh = BAT/TAT | Giu 3s = Reset QR Wi-Fi");
    ESP_LOGI(TAG, "============================================================");

    // 1. Khoi tao Relay an toan (OFF), Man hinh IPS ST7789 (hien ngay Chibi chao mung) & nut bam BOOT
    relay_gpio_init();
    lcd_st7789_callbacks_t lcd_cbs = {
        .on_status_publish = on_display_status_publish,
    };
    lcd_st7789_start(&lcd_cbs);
    xTaskCreate(button_task, "button_task", 4096, NULL, 5, NULL);

    // 2. Khoi tao mang & Event Loop
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_PROV_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(PROTOCOMM_TRANSPORT_BLE_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(PROTOCOMM_SECURITY_SESSION_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &event_handler, NULL));

    esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    // 3. Khoi tao BLE Wi-Fi Provisioning Manager
    wifi_prov_mgr_config_t prov_cfg = {
        .scheme = wifi_prov_scheme_ble,
        .scheme_event_handler = WIFI_PROV_SCHEME_BLE_EVENT_HANDLER_FREE_BTDM,
    };
    ESP_ERROR_CHECK(wifi_prov_mgr_init(prov_cfg));

    bool provisioned = false;
#if RESET_PROV_ON_BOOT
    wifi_prov_mgr_reset_provisioning();
#else
    ESP_ERROR_CHECK(wifi_prov_mgr_is_provisioned(&provisioned));
#endif

    if (!provisioned)
    {
        char service_name[16];
        get_device_service_name(service_name, sizeof(service_name));

        wifi_prov_security2_params_t sec2_params = {
            .salt = sec2_salt,
            .salt_len = sizeof(sec2_salt),
            .verifier = sec2_verifier,
            .verifier_len = sizeof(sec2_verifier),
        };

        // Giong het UUID cua Lab212 de App Ex201 & ESP BLE Prov ket noi ngay
        uint8_t custom_service_uuid[] = {
            0xb4, 0xdf, 0x5a, 0x1c, 0x3f, 0x6b, 0xf4, 0xbf,
            0xea, 0x4a, 0x82, 0x03, 0x04, 0x90, 0x1a, 0x02,
        };
        wifi_prov_scheme_ble_set_service_uuid(custom_service_uuid);
        wifi_prov_mgr_endpoint_create("custom-data");

        ESP_ERROR_CHECK(wifi_prov_mgr_start_provisioning(
            WIFI_PROV_SECURITY_2, (const void *)&sec2_params, service_name, NULL));
        wifi_prov_mgr_endpoint_register("custom-data", custom_prov_data_handler, NULL);

        wifi_prov_print_qr(service_name, PROV_SEC2_USERNAME, PROV_SEC2_PWD, PROV_TRANSPORT_BLE);
    }
    else
    {
        ESP_LOGI(TAG, "Chip da co san Wi-Fi trong NVS -> Dang ket noi Wi-Fi STA...");
        wifi_prov_mgr_deinit();
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_start());
    }
}
