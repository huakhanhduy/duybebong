#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char host[96];
    uint16_t port;
    bool use_tls;
} net_endpoint_t;

typedef struct net_stream net_stream_t;

/**
 * Phan tich chuoi URL/host thanh net_endpoint_t.
 * Ho tro:
 *   - "https://ex01-dybebong.onrender.com" -> host, port=443, use_tls=true
 *   - "http://192.168.1.10:8186"           -> host, port=8186, use_tls=false
 *   - "192.168.1.10:8186"                  -> host, port=8186, use_tls=false
 *   - "ex01-dybebong.onrender.com"         -> tu nhan dien HTTPS port=443!
 */
bool net_parse_url(const char *input, uint16_t default_port, net_endpoint_t *out);

/** Dinh dang thanh "https://host" hoac "http://host:port". */
void net_format_url(const net_endpoint_t *ep, char *out, size_t out_sz);

/** Dinh dang gia tri cho HTTP Host header (bo :443 / :80 mac dinh). */
void net_format_host_header(const net_endpoint_t *ep, char *out, size_t out_sz);

/** Mo ket noi TCP thuan (HTTP) hoac TLS 1.2/1.3 (HTTPS, tu dong khoa mutex tiet kiem RAM). */
net_stream_t *net_stream_connect(const net_endpoint_t *ep, int connect_timeout_ms, int io_timeout_ms);

/** Gui toan bo len byte qua TCP hoac TLS. */
bool net_stream_write_all(net_stream_t *s, const void *buf, size_t len);

/** Doc toi da len byte (>0: so byte, 0: EOF, <0: loi). */
int net_stream_read(net_stream_t *s, void *buf, size_t len);

/** Dong ket noi va giai phong TLS / TCP / mutex. */
void net_stream_close(net_stream_t *s);

#ifdef __cplusplus
}
#endif
