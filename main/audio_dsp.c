#include "audio_dsp.h"

#include <math.h>
#include <string.h>
#include "esp_timer.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 1. BO LOC CO BAN: BIQUAD BUTTERWORTH HPF 90 Hz + NOTCH 50 Hz (fs = 16000 Hz)
 * ============================================================================ */
typedef struct {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} biquad_sos_t;

static inline float biquad_run(biquad_sos_t *f, float x)
{
    float y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}

static void biquad_init_hp90(biquad_sos_t *f)
{
    // Butterworth High-Pass bac 2 @ fc = 90 Hz, fs = 16000 Hz
    f->b0 =  0.97531843f;
    f->b1 = -1.95063686f;
    f->b2 =  0.97531843f;
    f->a1 = -1.95002759f;
    f->a2 =  0.95124614f;
    f->z1 = 0.0f;
    f->z2 = 0.0f;
}

static void biquad_init_notch50(biquad_sos_t *f)
{
    // Notch hep @ f0 = 50 Hz (Q = 12), triet u dien luoi 220V AC Viet Nam
    f->b0 =  0.99918255f;
    f->b1 = -1.99797989f;
    f->b2 =  0.99918255f;
    f->a1 = -1.99797989f;
    f->a2 =  0.99836509f;
    f->z1 = 0.0f;
    f->z2 = 0.0f;
}

/* ============================================================================
 * 2. BANG TRA CO DINH CHO FFT 256 DIEM (Q15) VA CUA SO SINE (COLA 50% OVERLAP)
 *    Khoi tao 1 lan khi audio_dsp_init(), chay hoan toan so nguyen tren RISC-V!
 * ============================================================================ */
#define FFT_N       AUDIO_DSP_WIENER_FFT_N      // 256
#define FFT_HALF    (FFT_N / 2)                 // 128
#define FFT_BINS    (FFT_HALF + 1)              // 129
#define FFT_BITS    8                           // log2(256)

static int16_t s_win_q15[FFT_N];
static int16_t s_cos_q15[FFT_HALF];
static int16_t s_sin_q15[FFT_HALF];
static uint8_t s_bitrev[FFT_N];

// Trang thai Wiener Filter 256-pt (50% Overlap-Add)
static int16_t  s_w_in_fifo[FFT_N];             // 128 mau cu + 128 mau moi
static int16_t  s_w_pending_in[FFT_HALF];       // gom du 128 mau tu khung 320 mau
static int      s_w_pending_cnt = 0;
static int16_t  s_w_out_fifo[512];              // hang doi dau ra da loc
static uint32_t s_w_out_head = 0;
static uint32_t s_w_out_tail = 0;
static int16_t  s_w_ola_tail[FFT_HALF];         // nua sau cua so 128 mau cho OLA
static int16_t  s_stage_pcm[384];               // bo dem tinh khung 20ms (tranh ton stack task)
static int16_t  s_hop_out[FFT_HALF];            // bo dem tinh 128 mau dau ra moi hop
static int32_t  s_fft_re[FFT_N];
static int32_t  s_fft_im[FFT_N];
static uint64_t s_noise_psd[FFT_BINS];
static uint16_t s_gain_q15[FFT_BINS];
static uint32_t s_w_frames = 0;
static float    s_wiener_nr_db = 0.0f;

// Trang thai bo loc co ban
static biquad_sos_t s_hp90;
static biquad_sos_t s_notch50;

// Trang thai NLMS AEC (Fixed-Point Q15)
#define AEC_RING_MASK   (AUDIO_DSP_AEC_REF_RING - 1)
#define AEC_TAPS        AUDIO_DSP_AEC_TAPS

static volatile int16_t  s_aec_ref_ring[AUDIO_DSP_AEC_REF_RING];
static volatile uint32_t s_aec_ref_wr = 0;
static volatile int64_t  s_aec_last_far_us = 0;
static int32_t  s_aec_w_q15[AEC_TAPS];          // He so bo loc thich nghi w[0..63] (Q15)
static uint32_t s_aec_est_delay = 560;          // ~35 ms uoc luong tre DMA TX + duong am thanh
static float    s_aec_erle_db = 0.0f;
static uint32_t s_aec_delay_tick = 0;

// Cau hinh & Thong ke
static volatile bool s_wiener_en = true;
static volatile bool s_aec_en = true;
static volatile uint32_t s_clip_guard_hits = 0;
static bool s_initialized = false;

/* ============================================================================
 * GIOI HAN BIEN MEM CHONG TRAN SO PCM 16-BIT
 * ============================================================================ */
int16_t audio_dsp_soft_limit_to_pcm16(float sample_norm, float knee, uint32_t *clip_counter)
{
    if (knee < 0.50f) knee = 0.50f;
    if (knee > 0.96f) knee = 0.96f;
    float v = sample_norm;
    float av = fabsf(v);
    if (av > knee) {
        if (clip_counter) {
            (*clip_counter)++;
        }
        s_clip_guard_hits++;
        // Nen mem doi xung 2 chieu (+/-) bang ham tanh: tuyen tinh duoi knee, tranh cat dinh cung gay re
        float sign = (v >= 0.0f) ? 1.0f : -1.0f;
        float headroom = 0.985f - knee;
        v = sign * (knee + headroom * tanhf((av - knee) / headroom));
    }
    int32_t q = (int32_t)(v * 32767.0f);
    if (q > 32767) q = 32767;
    if (q < -32767) q = -32767;
    return (int16_t)q;
}

/* ============================================================================
 * RADIX-2 FFT 256 DIEM SO NGUYEN (CHAY SIEU NHANH TREN ESP32-C3 RISC-V!)
 * ============================================================================ */
static void fft256_init_tables(void)
{
    for (int i = 0; i < FFT_N; i++) {
        // Cua so Sine: w[n]^2 + w[n+128]^2 = 1.0 tuyet doi voi 50% overlap-add
        double w = sin(M_PI * ((double)i + 0.5) / (double)FFT_N);
        s_win_q15[i] = (int16_t)lround(w * 32767.0);

        uint8_t r = 0;
        int x = i;
        for (int b = 0; b < FFT_BITS; b++) {
            r = (uint8_t)((r << 1) | (x & 1));
            x >>= 1;
        }
        s_bitrev[i] = r;
    }
    for (int k = 0; k < FFT_HALF; k++) {
        double ang = -2.0 * M_PI * (double)k / (double)FFT_N;
        s_cos_q15[k] = (int16_t)lround(cos(ang) * 32767.0);
        s_sin_q15[k] = (int16_t)lround(sin(ang) * 32767.0);
    }
}

static void fft256_run(int32_t *re, int32_t *im, bool inverse)
{
    // 1. Hoan vi bit-reversal
    for (int i = 0; i < FFT_N; i++) {
        int j = s_bitrev[i];
        if (i < j) {
            int32_t tr = re[i]; re[i] = re[j]; re[j] = tr;
            int32_t ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    // 2. 8 tang buom Radix-2 DIT (khong tran int32 vi 32768 * 256 = 8.39M << 2.14B)
    for (int len = 2; len <= FFT_N; len <<= 1) {
        int half = len >> 1;
        int step = FFT_N / len;
        for (int i = 0; i < FFT_N; i += len) {
            int tw_idx = 0;
            for (int j = 0; j < half; j++) {
                int32_t wr = s_cos_q15[tw_idx];
                int32_t wi = inverse ? -s_sin_q15[tw_idx] : s_sin_q15[tw_idx];
                tw_idx += step;

                int u = i + j;
                int v = u + half;
                int32_t vr = re[v];
                int32_t vi = im[v];

                int32_t tr = (int32_t)(((int64_t)vr * wr - (int64_t)vi * wi) >> 15);
                int32_t ti = (int32_t)(((int64_t)vr * wi + (int64_t)vi * wr) >> 15);

                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] = re[u] + tr;
                im[u] = im[u] + ti;
            }
        }
    }

    if (inverse) {
        for (int i = 0; i < FFT_N; i++) {
            re[i] >>= FFT_BITS;
            im[i] >>= FFT_BITS;
        }
    }
}

/* ============================================================================
 * 3. WIENER NOISE SUPPRESSOR 256-PT (TREN CHIP ESP32-C3, 50% OVERLAP-ADD)
 * ============================================================================ */
static void wiener_process_hop128(const int16_t *hop128, int16_t *out128, bool is_speech_hint)
{
    // Ghep 128 mau cu + 128 mau moi thanh khung 256 mau
    memmove(s_w_in_fifo, s_w_in_fifo + FFT_HALF, FFT_HALF * sizeof(int16_t));
    memcpy(s_w_in_fifo + FFT_HALF, hop128, FFT_HALF * sizeof(int16_t));

    // Nhan cua so phan tich Sine (Q15)
    for (int i = 0; i < FFT_N; i++) {
        s_fft_re[i] = ((int32_t)s_w_in_fifo[i] * (int32_t)s_win_q15[i]) >> 15;
        s_fft_im[i] = 0;
    }

    fft256_run(s_fft_re, s_fft_im, false);

    // Tinh pho cong suat |Y[k]|^2 & cap nhat pho nhieu nen N[k]
    uint64_t total_in_e = 1;
    uint64_t total_out_e = 1;
    uint16_t raw_gain[FFT_BINS];

    s_w_frames++;
    for (int k = 0; k < FFT_BINS; k++) {
        int32_t r = s_fft_re[k] >> 5;
        int32_t q = s_fft_im[k] >> 5;
        uint64_t mag2 = (uint64_t)((int64_t)r * r + (int64_t)q * q);

        if (s_w_frames <= 14) {
            // Hieu chuan pho nhieu nen ban dau (~112 ms)
            s_noise_psd[k] = (s_w_frames == 1) ? mag2 : ((s_noise_psd[k] * 3ULL + mag2) >> 2);
        } else if (!is_speech_hint) {
            // Khi khong co giong noi: bam sat nhieu nen (quat / dieu hoa)
            if (mag2 < s_noise_psd[k]) {
                s_noise_psd[k] = (s_noise_psd[k] * 7ULL + mag2) >> 3;
            } else {
                s_noise_psd[k] = (s_noise_psd[k] * 15ULL + mag2) >> 4;
            }
        } else if (mag2 < s_noise_psd[k]) {
            // Cho phep ha nen nhieu ke ca luc dang noi neu nhieu thuc te giam
            s_noise_psd[k] = (s_noise_psd[k] * 15ULL + mag2) >> 4;
        }

        // Do loi Wiener thich nghi: G[k] = max(G_min, (|Y|^2 - alpha * N[k]) / |Y|^2)
        // alpha = 1.15 (loc em nhieu nen quat/phong ma van giu nguyen thanh dieu Tieng Viet)
        uint64_t noise_sub = (s_noise_psd[k] * 115ULL) / 100ULL;
        uint32_t g_inst = 7864U; // G_min = 0.24 (-12.4 dB floor chong meo giong)
        if (mag2 > noise_sub && mag2 > 0ULL) {
            uint64_t num = mag2 - noise_sub;
            uint32_t g_calc = (uint32_t)((num << 15) / mag2);
            if (g_calc > g_inst) g_inst = g_calc;
            if (g_inst > 32768U) g_inst = 32768U;
        }

        // Lam muot do loi theo truc thoi gian (Decision-Directed style)
        uint32_t g_sm = ((uint32_t)s_gain_q15[k] * 3U + g_inst * 5U) >> 3;
        if (g_sm < 7864U) g_sm = 7864U;
        if (g_sm > 32768U) g_sm = 32768U;
        s_gain_q15[k] = (uint16_t)g_sm;
        raw_gain[k] = (uint16_t)g_sm;
        total_in_e += mag2;
    }

    // Lam muot do loi 3 bin theo truc tan so de triet "musical noise"
    for (int k = 0; k < FFT_BINS; k++) {
        uint32_t g = raw_gain[k];
        if (k > 0 && k < FFT_BINS - 1) {
            g = ((uint32_t)raw_gain[k - 1] + ((uint32_t)raw_gain[k] << 1) + (uint32_t)raw_gain[k + 1]) >> 2;
        }
        s_fft_re[k] = (int32_t)(((int64_t)s_fft_re[k] * (int64_t)g) >> 15);
        s_fft_im[k] = (int32_t)(((int64_t)s_fft_im[k] * (int64_t)g) >> 15);

        int32_t r2 = s_fft_re[k] >> 5;
        int32_t q2 = s_fft_im[k] >> 5;
        total_out_e += (uint64_t)((int64_t)r2 * r2 + (int64_t)q2 * q2);
    }
    // Khoi phuc tinh doi xung lien hop cho tin hieu thuc
    s_fft_im[0] = 0;
    s_fft_im[FFT_HALF] = 0;
    for (int k = 1; k < FFT_HALF; k++) {
        s_fft_re[FFT_N - k] =  s_fft_re[k];
        s_fft_im[FFT_N - k] = -s_fft_im[k];
    }

    if (!is_speech_hint && total_in_e > 16ULL) {
        float nr = 10.0f * log10f((float)total_in_e / (float)total_out_e);
        if (nr < 0.0f) nr = 0.0f;
        if (nr > 18.0f) nr = 18.0f;
        s_wiener_nr_db = s_wiener_nr_db * 0.92f + nr * 0.08f;
    }

    // IFFT 256 diem + cua so tong hop Sine + Overlap-Add 50%
    fft256_run(s_fft_re, s_fft_im, true);

    for (int i = 0; i < FFT_HALF; i++) {
        int32_t s_lo = (int32_t)(((int64_t)s_fft_re[i] * (int64_t)s_win_q15[i]) >> 15);
        int32_t y = s_lo + (int32_t)s_w_ola_tail[i];
        if (y > 32767) y = 32767;
        if (y < -32767) y = -32767;
        out128[i] = (int16_t)y;

        int32_t s_hi = (int32_t)(((int64_t)s_fft_re[i + FFT_HALF] * (int64_t)s_win_q15[i + FFT_HALF]) >> 15);
        if (s_hi > 32767) s_hi = 32767;
        if (s_hi < -32767) s_hi = -32767;
        s_w_ola_tail[i] = (int16_t)s_hi;
    }
}

/* ============================================================================
 * 4. KHU VONG THICH NGHI NLMS AEC (ADAPTIVE ECHO CANCELLATION + GEIGEL DTD)
 * ============================================================================ */
void audio_dsp_aec_push_far_end(const int16_t *mono_samples, int count)
{
    if (!mono_samples || count <= 0) {
        return;
    }
    uint32_t wr = s_aec_ref_wr;
    for (int i = 0; i < count; i++) {
        s_aec_ref_ring[wr & AEC_RING_MASK] = mono_samples[i];
        wr++;
    }
    s_aec_ref_wr = wr;
    s_aec_last_far_us = esp_timer_get_time();
}

void audio_dsp_aec_notify_speaker_idle(void)
{
    // Day 256 mau 0 (16ms) vao vong dem tham chieu de AEC biet loa da im
    uint32_t wr = s_aec_ref_wr;
    for (int i = 0; i < 256; i++) {
        s_aec_ref_ring[wr & AEC_RING_MASK] = 0;
        wr++;
    }
    s_aec_ref_wr = wr;
}

static void aec_update_coarse_delay(const int16_t *mic_frame, int count, uint32_t ref_wr_now)
{
    // Uoc luong nhanh do tre giua loa va mic theo tuong quan bien do (decimate 8:1 -> cuc nhe CPU)
    // Quet do tre tu 16 ms (256 mau) toi 96 ms (1536 mau) voi buoc 32 mau (2 ms)
    int64_t best_score = 0;
    uint32_t best_lag = s_aec_est_delay;

    for (uint32_t lag = 256; lag <= 1440; lag += 32) {
        int64_t corr = 0;
        for (int i = 0; i < count; i += 8) {
            int32_t m = mic_frame[i];
            if (m < 0) m = -m;
            uint32_t ridx = (ref_wr_now - lag - (uint32_t)(count - i)) & AEC_RING_MASK;
            int32_t r = s_aec_ref_ring[ridx];
            if (r < 0) r = -r;
            corr += (int64_t)m * (int64_t)r;
        }
        if (corr > best_score) {
            best_score = corr;
            best_lag = lag;
        }
    }
    if (best_score > 500000LL) {
        // Dich chuyen cham de tranh nhay do tre gia
        s_aec_est_delay = (s_aec_est_delay * 3U + best_lag) >> 2;
    }
}

static void aec_process_frame_int16(int16_t *mic_pcm, int count)
{
    if (!s_aec_en) {
        return;
    }
    int64_t now_us = esp_timer_get_time();
    if (s_aec_last_far_us == 0 || (now_us - s_aec_last_far_us) > 160000LL) {
        // Loa khong phat -> bypass 100% (0% CPU, giu nguyen tin hieu goc)
        return;
    }

    uint32_t ref_wr = s_aec_ref_wr;
    if ((++s_aec_delay_tick & 7U) == 0U) {
        aec_update_coarse_delay(mic_pcm, count, ref_wr);
    }

    uint32_t lag = s_aec_est_delay;
    uint64_t mic_e = 1;
    uint64_t err_e = 1;

    // Loc thich nghi NLMS 64-tap Q15 voi Geigel Double-Talk Detector
    for (int n = 0; n < count; n++) {
        int32_t d = mic_pcm[n];
        mic_e += (uint64_t)((int64_t)d * d);

        uint32_t base_idx = ref_wr - lag - (uint32_t)(count - n);
        int64_t acc = 0;
        uint64_t px = 0;
        int32_t x_max = 0;

        for (int k = 0; k < AEC_TAPS; k++) {
            int32_t xk = s_aec_ref_ring[(base_idx - (uint32_t)k) & AEC_RING_MASK];
            acc += (int64_t)s_aec_w_q15[k] * (int64_t)xk;
            px += (uint64_t)((int64_t)xk * xk);
            int32_t ax = (xk < 0) ? -xk : xk;
            if (ax > x_max) x_max = ax;
        }

        int32_t y_hat = (int32_t)(acc >> 15);
        int32_t e = d - y_hat;
        if (e > 32767) e = 32767;
        if (e < -32767) e = -32767;
        mic_pcm[n] = (int16_t)e;
        err_e += (uint64_t)((int64_t)e * e);

        // Geigel DTD: chi cap nhat he so w[k] khi loa co tin hieu ro & khong bi noi chen qua manh
        int32_t ad = (d < 0) ? -d : d;
        bool double_talk = (ad > (x_max * 2));
        if (!double_talk && px > (uint64_t)(AEC_TAPS * 12000ULL)) {
            // Buoc hoc NLMS mu = 0.25 (Q15: 8192), chuan hoa theo nang luong px + eps
            // delta_w[k] = (mu * e * x[k]) / (px + eps)
            int32_t denom = (int32_t)((px >> 12) + 64ULL);
            int32_t step = (int32_t)(((int64_t)e * 1024LL) / (int64_t)denom); // ~0.25 * e / (px/4096)
            for (int k = 0; k < AEC_TAPS; k++) {
                int32_t xk = s_aec_ref_ring[(base_idx - (uint32_t)k) & AEC_RING_MASK];
                int32_t dw = (int32_t)(((int64_t)step * (int64_t)xk) >> 12);
                int32_t wn = s_aec_w_q15[k] + dw;
                // Ro ri nhe chong troi he so & bao hoa trong [-32768 .. +32767]
                wn -= (wn >> 13);
                if (wn > 32767) wn = 32767;
                if (wn < -32767) wn = -32767;
                s_aec_w_q15[k] = wn;
            }
        }
    }

    if (mic_e > 10000ULL) {
        float erle = 10.0f * log10f((float)mic_e / (float)err_e);
        if (erle < 0.0f) erle = 0.0f;
        if (erle > 25.0f) erle = 25.0f;
        s_aec_erle_db = s_aec_erle_db * 0.85f + erle * 0.15f;
    }
}

/* ============================================================================
 * KHOI TAO & HAM XU LY CHINH CHO MOI KHUNG MIC 20 MS
 * ============================================================================ */
void audio_dsp_init(void)
{
    if (s_initialized) {
        return;
    }
    biquad_init_hp90(&s_hp90);
    biquad_init_notch50(&s_notch50);
    fft256_init_tables();

    memset(s_w_in_fifo, 0, sizeof(s_w_in_fifo));
    memset(s_w_pending_in, 0, sizeof(s_w_pending_in));
    memset(s_w_out_fifo, 0, sizeof(s_w_out_fifo));
    memset(s_w_ola_tail, 0, sizeof(s_w_ola_tail));
    memset(s_noise_psd, 0, sizeof(s_noise_psd));
    for (int k = 0; k < FFT_BINS; k++) {
        s_gain_q15[k] = 32768U;
    }
    s_w_pending_cnt = 0;
    s_w_out_head = 0;
    s_w_out_tail = 0;
    s_w_frames = 0;
    s_wiener_nr_db = 0.0f;

    memset((void *)s_aec_ref_ring, 0, sizeof(s_aec_ref_ring));
    memset(s_aec_w_q15, 0, sizeof(s_aec_w_q15));
    s_aec_ref_wr = 0;
    s_aec_last_far_us = 0;
    s_aec_est_delay = 560;
    s_aec_erle_db = 0.0f;
    s_clip_guard_hits = 0;

    s_initialized = true;
}

void audio_dsp_set_wiener_enabled(bool enabled)
{
    s_wiener_en = enabled;
}

void audio_dsp_set_aec_enabled(bool enabled)
{
    s_aec_en = enabled;
}

bool audio_dsp_is_wiener_enabled(void)
{
    return s_wiener_en;
}

bool audio_dsp_is_aec_enabled(void)
{
    return s_aec_en;
}

void audio_dsp_process_mic_frame(const int32_t *raw_i2s_32bit,
                                 float *out_clean,
                                 int count,
                                 bool vad_is_speaking_hint)
{
    if (!s_initialized) {
        audio_dsp_init();
    }

    int n = (count > 384) ? 384 : count;

    // BUOC 0 & 1: Giai ma 24-bit MSB-aligned -> HPF 90 Hz (khu DC/rung/u) + Notch 50 Hz
    for (int i = 0; i < n; i++) {
        int32_t s24 = audio_dsp_inmp441_word32_to_s24(raw_i2s_32bit[i]);
        float x = (float)s24 * (1.0f / 8388608.0f);
        float y = biquad_run(&s_hp90, x);
        y = biquad_run(&s_notch50, y);

        // Chuyen sang Q15 co bao hoa an toan de dua vao AEC & Wiener fixed-point
        int32_t q = (int32_t)(y * 32767.0f);
        if (q > 32767) q = 32767;
        if (q < -32767) q = -32767;
        s_stage_pcm[i] = (int16_t)q;
    }

    // BUOC 2: Khu vong thich nghi NLMS AEC (tu dong bo qua voi 0% CPU khi loa im lang)
    aec_process_frame_int16(s_stage_pcm, n);

    // BUOC 3: Loc nhieu quang pho Wiener 256-pt (50% Overlap-Add)
    if (s_wiener_en) {
        for (int i = 0; i < n; i++) {
            s_w_pending_in[s_w_pending_cnt++] = s_stage_pcm[i];
            if (s_w_pending_cnt >= FFT_HALF) {
                wiener_process_hop128(s_w_pending_in, s_hop_out, vad_is_speaking_hint);
                for (int k = 0; k < FFT_HALF; k++) {
                    s_w_out_fifo[s_w_out_tail & 511U] = s_hop_out[k];
                    s_w_out_tail++;
                }
                s_w_pending_cnt = 0;
            }
        }
        uint32_t avail = s_w_out_tail - s_w_out_head;
        for (int i = 0; i < n; i++) {
            int16_t sample;
            if (avail > 0U) {
                sample = s_w_out_fifo[s_w_out_head & 511U];
                s_w_out_head++;
                avail--;
            } else {
                sample = 0; // 8 ms khoi dong hop dau tien
            }
            out_clean[i] = (float)sample * (1.0f / 32768.0f);
        }
    } else {
        for (int i = 0; i < n; i++) {
            out_clean[i] = (float)s_stage_pcm[i] * (1.0f / 32768.0f);
        }
    }
}

void audio_dsp_get_stats(audio_dsp_stats_t *out_stats)
{
    if (!out_stats) {
        return;
    }
    out_stats->hpf_enabled = true;
    out_stats->wiener_enabled = s_wiener_en;
    out_stats->aec_enabled = s_aec_en;
    out_stats->wiener_nr_db = s_wiener_nr_db;
    out_stats->aec_erle_db = s_aec_erle_db;
    out_stats->aec_delay_samples = s_aec_est_delay;
    out_stats->clip_guard_hits = s_clip_guard_hits;
}
