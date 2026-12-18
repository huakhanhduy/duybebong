#include "net_stream.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <errno.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "esp_log.h"
#include "esp_tls.h"
#include "esp_crt_bundle.h"

#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "lwip/netdb.h"

static const char *TAG = "NET_STREAM";

// Gioi han toi da 1 phien TLS cung luc de tong RAM mbedTLS luon <= ~36 KB tren ESP32-C3!
static SemaphoreHandle_t s_tls_mutex = NULL;

struct net_stream {
    bool use_tls;
    bool holds_tls_lock;
    int sock;
    esp_tls_t *tls;
};

static void ensure_tls_mutex(void)
{
    if (s_tls_mutex == NULL) {
        s_tls_mutex = xSemaphoreCreateMutex();
    }
}

static bool ends_with_icase(const char *str, const char *suffix)
{
    if (!str || !suffix) return false;
    size_t sl = strlen(str);
    size_t sufl = strlen(suffix);
    if (sl < sufl) return false;
    return strcasecmp(str + (sl - sufl), suffix) == 0;
}

bool net_parse_url(const char *input, uint16_t default_port, net_endpoint_t *out)
{
    if (!input || !out) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    // Bo khoang trang dau
    while (*input == ' ' || *input == '\t' || *input == '\r' || *input == '\n') {
        input++;
    }
    if (*input == '\0') {
        return false;
    }

    bool explicit_scheme = false;
    bool use_tls = false;
    const char *p = input;
    if (strncasecmp(p, "https://", 8) == 0) {
        use_tls = true;
        explicit_scheme = true;
        p += 8;
    } else if (strncasecmp(p, "http://", 7) == 0) {
        use_tls = false;
        explicit_scheme = true;
        p += 7;
    }

    // Cat bo path phia sau '/' hoac '?' hoac khoang trang cuoi
    char hostport[128] = {0};
    size_t i = 0;
    while (*p && *p != '/' && *p != '?' && *p != ' ' && *p != '\r' && *p != '\n' && i < sizeof(hostport) - 1) {
        hostport[i++] = *p++;
    }
    hostport[i] = '\0';
    if (hostport[0] == '\0') {
        return false;
    }

    uint16_t port = 0;
    char *colon = strchr(hostport, ':');
    if (colon) {
        *colon = '\0';
        int pv = atoi(colon + 1);
        if (pv > 0 && pv < 65536) {
            port = (uint16_t)pv;
        }
    }

    if (hostport[0] == '\0') {
        return false;
    }

    if (!explicit_scheme) {
        if (port == 443 ||
            ends_with_icase(hostport, ".onrender.com") ||
            ends_with_icase(hostport, ".hf.space") ||
            ends_with_icase(hostport, ".run.app") ||
            ends_with_icase(hostport, ".koyeb.app") ||
            ends_with_icase(hostport, ".fly.dev") ||
            ends_with_icase(hostport, ".railway.app") ||
            ends_with_icase(hostport, ".trycloudflare.com")) {
            use_tls = true;
        }
    }

    if (port == 0) {
        port = use_tls ? 443 : (explicit_scheme ? 80 : (default_port > 0 ? default_port : 8186));
    }

    strncpy(out->host, hostport, sizeof(out->host) - 1);
    out->host[sizeof(out->host) - 1] = '\0';
    out->port = port;
    out->use_tls = use_tls;
    return true;
}

void net_format_url(const net_endpoint_t *ep, char *out, size_t out_sz)
{
    if (!ep || !out || out_sz < 2) {
        return;
    }
    if (ep->host[0] == '\0') {
        out[0] = '\0';
        return;
    }
    if (ep->use_tls && ep->port == 443) {
        snprintf(out, out_sz, "https://%s", ep->host);
    } else if (!ep->use_tls && ep->port == 80) {
        snprintf(out, out_sz, "http://%s", ep->host);
    } else {
        snprintf(out, out_sz, "%s://%s:%u", ep->use_tls ? "https" : "http", ep->host, (unsigned)ep->port);
    }
}

void net_format_host_header(const net_endpoint_t *ep, char *out, size_t out_sz)
{
    if (!ep || !out || out_sz < 2) {
        return;
    }
    if ((ep->use_tls && ep->port == 443) || (!ep->use_tls && ep->port == 80)) {
        snprintf(out, out_sz, "%s", ep->host);
    } else {
        snprintf(out, out_sz, "%s:%u", ep->host, (unsigned)ep->port);
    }
}

net_stream_t *net_stream_connect(const net_endpoint_t *ep, int connect_timeout_ms, int io_timeout_ms)
{
    if (!ep || ep->host[0] == '\0' || ep->port == 0) {
        return NULL;
    }
    if (connect_timeout_ms <= 0) connect_timeout_ms = 6000;
    if (io_timeout_ms <= 0) io_timeout_ms = 8000;

    net_stream_t *s = (net_stream_t *)calloc(1, sizeof(net_stream_t));
    if (!s) {
        return NULL;
    }
    s->use_tls = ep->use_tls;
    s->sock = -1;

    if (ep->use_tls) {
        ensure_tls_mutex();
        if (s_tls_mutex) {
            if (xSemaphoreTake(s_tls_mutex, pdMS_TO_TICKS(connect_timeout_ms + 4000)) != pdTRUE) {
                ESP_LOGW(TAG, "Cho mutex TLS qua lau cho %s", ep->host);
                free(s);
                return NULL;
            }
            s->holds_tls_lock = true;
        }

        esp_tls_t *tls = esp_tls_init();
        if (!tls) {
            ESP_LOGE(TAG, "esp_tls_init that bai (thieu RAM)");
            if (s->holds_tls_lock) xSemaphoreGive(s_tls_mutex);
            free(s);
            return NULL;
        }

        esp_tls_cfg_t cfg = {
            .crt_bundle_attach = esp_crt_bundle_attach,
            .timeout_ms = connect_timeout_ms,
        };
        int ret = esp_tls_conn_new_sync(ep->host, (int)strlen(ep->host), (int)ep->port, &cfg, tls);
        if (ret != 1) {
            ESP_LOGW(TAG, "Ket noi HTTPS that bai toi https://%s:%u (ret=%d)", ep->host, (unsigned)ep->port, ret);
            esp_tls_conn_destroy(tls);
            if (s->holds_tls_lock) xSemaphoreGive(s_tls_mutex);
            free(s);
            return NULL;
        }

        int sockfd = -1;
        if (esp_tls_get_conn_sockfd(tls, &sockfd) == ESP_OK && sockfd >= 0) {
            struct timeval tv = {
                .tv_sec = io_timeout_ms / 1000,
                .tv_usec = (io_timeout_ms % 1000) * 1000,
            };
            setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(sockfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        }

        s->tls = tls;
        return s;
    }

    // Che do TCP thuan (HTTP LAN)
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Khong tao duoc TCP socket (errno=%d)", errno);
        free(s);
        return NULL;
    }

    struct timeval tv_conn = {
        .tv_sec = connect_timeout_ms / 1000,
        .tv_usec = (connect_timeout_ms % 1000) * 1000,
    };
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv_conn, sizeof(tv_conn));
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv_conn, sizeof(tv_conn));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(ep->port);
    if (inet_pton(AF_INET, ep->host, &addr.sin_addr) != 1) {
        struct hostent *he = gethostbyname(ep->host);
        if (!he || !he->h_addr_list[0]) {
            ESP_LOGE(TAG, "Khong phan giai duoc host '%s'", ep->host);
            close(sock);
            free(s);
            return NULL;
        }
        memcpy(&addr.sin_addr, he->h_addr_list[0], sizeof(addr.sin_addr));
    }

    if (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        ESP_LOGW(TAG, "Khong ket noi duoc http://%s:%u (errno=%d)", ep->host, (unsigned)ep->port, errno);
        close(sock);
        free(s);
        return NULL;
    }

    struct timeval tv_io = {
        .tv_sec = io_timeout_ms / 1000,
        .tv_usec = (io_timeout_ms % 1000) * 1000,
    };
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv_io, sizeof(tv_io));
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv_io, sizeof(tv_io));

    s->sock = sock;
    return s;
}

bool net_stream_write_all(net_stream_t *s, const void *buf, size_t len)
{
    if (!s || (!buf && len > 0)) {
        return false;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n;
        if (s->use_tls) {
            n = esp_tls_conn_write(s->tls, p + sent, len - sent);
            if (n == ESP_TLS_ERR_SSL_WANT_WRITE || n == ESP_TLS_ERR_SSL_WANT_READ) {
                vTaskDelay(pdMS_TO_TICKS(5));
                continue;
            }
        } else {
            n = send(s->sock, p + sent, len - sent, 0);
        }
        if (n <= 0) {
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

int net_stream_read(net_stream_t *s, void *buf, size_t len)
{
    if (!s || !buf || len == 0) {
        return -1;
    }
    if (s->use_tls) {
        while (1) {
            ssize_t r = esp_tls_conn_read(s->tls, buf, len);
            if (r == ESP_TLS_ERR_SSL_WANT_READ || r == ESP_TLS_ERR_SSL_WANT_WRITE) {
                vTaskDelay(pdMS_TO_TICKS(5));
                continue;
            }
            return (int)r;
        }
    }
    return (int)recv(s->sock, buf, len, 0);
}

void net_stream_close(net_stream_t *s)
{
    if (!s) {
        return;
    }
    if (s->use_tls) {
        if (s->tls) {
            esp_tls_conn_destroy(s->tls);
            s->tls = NULL;
        }
        if (s->holds_tls_lock && s_tls_mutex) {
            xSemaphoreGive(s_tls_mutex);
            s->holds_tls_lock = false;
        }
    } else if (s->sock >= 0) {
        close(s->sock);
        s->sock = -1;
    }
    free(s);
}
