#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CHUOI XU LY AM THANH THOI GIAN THUC TREN ESP32-C3 (16 kHz, 24-bit -> 16-bit)
 * Bam sat day du quy trinh DSP chuan cho Micro da huong INMP441 + Loa MAX98357A:
 *   0. Giai ma chinh xac 24-bit MSB-aligned trong word 32-bit I2S Philips (bits [31:8])
 *   1. Loc co ban (Basic Filter): High-Pass Butterworth bac 2 @ 90 Hz + Notch 50 Hz (Q=12)
 *      -> Giam DC offset, tieng rung ban, gio quat & u dien luoi 220V AC
 *   2. Khu vong thich nghi (AEC - Adaptive Echo Cancellation): NLMS Q15 + Geigel DTD
 *      -> Nhan tin hieu tham chieu truc tiep tu loa MAX98357A de tru am loa lot vao mic
 *   3. Giam nhieu quang pho (Wiener Filter): 256-point Radix-2 FFT + 50% Overlap-Add
 *      -> Uoc luong pho nhieu nen on dinh (quat, dieu hoa) & triet nhieu truoc khi vao VAD
 *   4. Bao hoa chong tran so (Soft-Limiter + int16 Clamp):
 *      -> Gioi han bien [-32767 .. +32767] khi tang am luong phan mem, khong bao gio tran so!
 * ============================================================================ */

#define AUDIO_DSP_SAMPLE_RATE_HZ    16000
#define AUDIO_DSP_WIENER_FFT_N      256     // 16 ms @ 16 kHz (do phan giai 62.5 Hz/bin)
#define AUDIO_DSP_WIENER_HOP        128     // 8 ms (50% overlap-add tai tao don vi 100%)
#define AUDIO_DSP_AEC_TAPS          64      // Bo loc thich nghi NLMS 64 tap (Q15 fixed-point)
#define AUDIO_DSP_AEC_REF_RING      2048    // Bo dem tham chieu loa 128 ms @ 16 kHz

typedef struct {
    bool hpf_enabled;           // High-pass 90 Hz + Notch 50 Hz
    bool wiener_enabled;        // Loc nhieu Wiener 256-pt tren ESP32-C3
    bool aec_enabled;           // Khu vong thich nghi NLMS AEC khi loa dang phat
    float wiener_nr_db;         // Do giam nhieu trung binh do duoc (dB)
    float aec_erle_db;          // Echo Return Loss Enhancement do duoc khi loa phat (dB)
    uint32_t aec_delay_samples; // Do tre am thanh + DMA uoc luong (mau @ 16kHz)
    uint32_t clip_guard_hits;   // So lan bo gioi han bien da ngan tran so int16
} audio_dsp_stats_t;

/**
 * Giai ma chinh xac du lieu 24-bit co dau (MSB-aligned) tu khung 32-bit I2S Philips cua INMP441.
 *   - Bit [31:8]: 24-bit bu 2 co dau [-8388608 .. +8388607]
 *   - Bit [7:0] : 0 (padding)
 *   - Dich so hoc 8 bit sang phai va chuan hoa ve [-1.0 .. +1.0)
 */
static inline int32_t audio_dsp_inmp441_word32_to_s24(int32_t raw_i2s_word32)
{
    // Phep chia so nguyen / 256 tuong duong dich so hoc >> 8 va khong phu thuoc trinh bien dich
    return raw_i2s_word32 >> 8;
}

/**
 * Chuyen doi mau float da chuan hoa [-1.0 .. +1.0] sang PCM 16-bit co gioi han bien mem
 * (soft-knee tanh limiter + clamp cung [-32767 .. +32767]) de tranh 100% tran so (overflow/wrap).
 */
int16_t audio_dsp_soft_limit_to_pcm16(float sample_norm, float knee, uint32_t *clip_counter);

/** Khoi tao toan bo bo loc DSP (HPF 90Hz, Notch 50Hz, NLMS AEC, Wiener 256-pt). */
void audio_dsp_init(void);

/** Bat/tat tung khoi loc (de thu nghiem A/B hoac dieu khien qua MQTT / Web). */
void audio_dsp_set_wiener_enabled(bool enabled);
void audio_dsp_set_aec_enabled(bool enabled);
bool audio_dsp_is_wiener_enabled(void);
bool audio_dsp_is_aec_enabled(void);

/**
 * Day mau tham chieu dau ra loa MAX98357A (far-end reference x[n]) vao vong dem AEC.
 * Goi tu speaker_max98357.c ngay khi ghi du lieu PCM16 (da nhan am luong) ra I2S TX.
 */
void audio_dsp_aec_push_far_end(const int16_t *mono_samples, int count);

/** Bao cho AEC biet loa da dung phat (giai phong nhanh trang thai far-end sau duoi vang). */
void audio_dsp_aec_notify_speaker_idle(void);

/**
 * Xu ly tron ven 1 khung mic INMP441 (320 mau = 20ms @ 16kHz):
 *   1. Giai ma 24-bit -> float + HPF 90 Hz + Notch 50 Hz
 *   2. Khu vong NLMS AEC (neu loa dang phat trong vong 140ms gan nhat)
 *   3. Loc nhieu quang pho Wiener 256-pt (50% Overlap-Add, Q15 fixed-point)
 * Dau ra: mang float da lam sach trong out_clean[0..count-1] de dua vao VAD & AGC.
 */
void audio_dsp_process_mic_frame(const int32_t *raw_i2s_32bit,
                                 float *out_clean,
                                 int count,
                                 bool vad_is_speaking_hint);

/** Lay thong so do luong DSP truc tiep (NR dB, ERLE dB, clip guard, trang thai bo loc). */
void audio_dsp_get_stats(audio_dsp_stats_t *out_stats);

#ifdef __cplusplus
}
#endif
