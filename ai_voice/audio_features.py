"""
Xử lý âm thanh (.mp3 / .wav / .webm / .ogg / PCM16 từ ESP32-C3 INMP441),
lọc nhiễu đa tầng (HPF 85Hz + Notch 50Hz + Adaptive Spectral Wiener Denoise + Soft Limiter)
và trích xuất đặc trưng Log-Mel 64-bin + Delta + Delta2 tối ưu cho micro thu đa hướng
& câu lệnh tiếng Việt 3 miền Bắc – Trung – Nam.
"""

import io
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

try:
    from scipy.signal import butter as _scipy_butter
    from scipy.signal import iirnotch as _scipy_iirnotch
    from scipy.signal import sosfilt as _scipy_sosfilt
    from scipy.signal import tf2sos as _scipy_tf2sos

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

SAMPLE_RATE = 16000
DURATION_SEC = 3.6
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)  # 57600 samples (~3.6s đủ cho câu ngữ cảnh dài)

N_FFT = 512
WIN_LENGTH = 400   # 25 ms @ 16 kHz
HOP_LENGTH = 200   # 12.5 ms @ 16 kHz (~289 frames / 3.6s)
N_MELS = 64        # 64 dải Mel giữ rõ thanh điệu tiếng Việt Bắc – Trung – Nam
FMIN = 60.0
FMAX = 7600.0

SILENCE_RMS_THRESHOLD = 0.0022
MIN_SPEECH_SNR_DB = 2.8

SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".webm", ".ogg", ".m4a", ".flac", ".aac"}

_CACHED_FFMPEG: Optional[str] = None
_FILTER_CACHE: Dict[int, np.ndarray] = {}
_HANN_512 = np.hanning(512).astype(np.float32)
_HANN_512_SQ = (_HANN_512 * _HANN_512).astype(np.float32)


def get_ffmpeg_exe() -> str:
    """Tìm FFmpeg đi kèm imageio-ffmpeg (hoạt động xuyên suốt Python 3.9 / 3.10 / 3.12)."""
    global _CACHED_FFMPEG
    if _CACHED_FFMPEG and os.path.exists(_CACHED_FFMPEG):
        return _CACHED_FFMPEG

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            _CACHED_FFMPEG = exe
            return exe
    except Exception:
        pass

    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        _CACHED_FFMPEG = sys_ffmpeg
        return sys_ffmpeg

    # Fallback tìm binary imageio_ffmpeg trong site-packages người dùng (khi chạy Python 3.10 CUDA)
    user_home = Path.home()
    for pat in [
        "AppData/Roaming/Python/Python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*.exe",
        "AppData/Local/Programs/Python/Python*/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg*.exe",
    ]:
        matches = sorted(user_home.glob(pat))
        if matches:
            _CACHED_FFMPEG = str(matches[-1])
            return _CACHED_FFMPEG

    raise RuntimeError("Khong tim thay ffmpeg! Hay cai imageio-ffmpeg hoac them ffmpeg vao PATH.")


# =============================================================================
# BỘ LỌC BĂNG THÔNG GIỌNG NÓI & KHỬ NHIỄU QUANG PHỔ (WIENER SPECTRAL DENOISER)
# =============================================================================
def _get_voice_filter_sos(sample_rate: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """
    Ghép tầng lọc Biquad SOS tối ưu cho mic đa hướng gần nguồn điện AC 220V:
      1. High-pass Butterworth bậc 2 @ 85 Hz: cắt DC offset, gió quạt, rung bàn, tiếng ù trầm
      2. Notch hẹp @ 50 Hz (Q=12): triệt nhiễu điện lưới 220V 50Hz tại Việt Nam
      3. Low-pass Butterworth bậc 2 @ 7400 Hz: cắt nhiễu rít tần số cao ngoài vùng thanh điệu
    """
    if not _HAS_SCIPY:
        return None
    if sample_rate in _FILTER_CACHE:
        return _FILTER_CACHE[sample_rate]

    nyq = 0.5 * float(sample_rate)
    sections = []
    if 85.0 < nyq:
        sections.append(_scipy_butter(2, 85.0 / nyq, btype="highpass", output="sos"))
    if 50.0 < nyq:
        b_n, a_n = _scipy_iirnotch(50.0 / nyq, Q=12.0)
        sections.append(_scipy_tf2sos(b_n, a_n))
    if 7400.0 < nyq * 0.98:
        sections.append(_scipy_butter(2, 7400.0 / nyq, btype="lowpass", output="sos"))

    sos = np.vstack(sections).astype(np.float64) if sections else None
    if sos is not None:
        _FILTER_CACHE[sample_rate] = sos
    return sos


def _biquad_fallback_hpf85(wav: np.ndarray) -> np.ndarray:
    """Lọc thông cao bậc 1 fallback khi không có scipy."""
    if wav.size < 4:
        return wav
    out = np.empty_like(wav, dtype=np.float32)
    alpha = 0.967
    out[0] = wav[0]
    prev_y = float(out[0])
    prev_x = float(wav[0])
    for i in range(1, wav.size):
        xi = float(wav[i])
        yi = alpha * (prev_y + xi - prev_x)
        out[i] = yi
        prev_y = yi
        prev_x = xi
    return out


def apply_voice_band_filters(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Loại DC offset, nhiễu lưới 50Hz và băng tần ngoài vùng giọng nói (85Hz - 7400Hz)."""
    if wav.size < 16:
        return wav.astype(np.float32)

    x = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x = x - float(np.mean(x))

    sos = _get_voice_filter_sos(sample_rate)
    if sos is not None:
        return _scipy_sosfilt(sos, x.astype(np.float64)).astype(np.float32)
    return _biquad_fallback_hpf85(x)


def spectral_wiener_denoise(
    wav: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    oversubtract: float = 1.50,
    spectral_floor: float = 0.11,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Khử nhiễu nền dừng (quạt máy, điều hòa, tiếng ồn phòng, tiếng rít mic đa hướng INMP441)
    bằng STFT Adaptive Wiener Spectral Subtraction:
      - Tự ước lượng phổ nhiễu N(f) từ 15% khung năng lượng thấp nhất.
      - Có cơ chế Noise-Confidence Guard: tự động bỏ qua nếu âm thanh đã rất sạch (studio/TTS)
        hoặc làm dịu khi không có khoảng lặng, đảm bảo không méo thanh điệu tiếng Việt.
      - Làm mượt gain theo cả thời gian (3 khung) và tần số (3 bin) để triệt "musical noise".
    """
    n = wav.size
    stats: Dict[str, float] = {
        "noise_floor_rms": 0.0,
        "peak_rms": 0.0,
        "snr_db": 40.0,
        "speech_band_ratio": 1.0,
        "denoised": 0.0,
    }
    if n < 640:
        return wav.astype(np.float32), stats

    n_fft = 512
    hop = 160  # 10 ms @ 16 kHz
    pad = n_fft // 2
    yp = np.pad(wav.astype(np.float32), (pad, pad), mode="reflect")
    n_frames = 1 + (yp.size - n_fft) // hop
    if n_frames < 8:
        return wav.astype(np.float32), stats

    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = yp[idx] * _HANN_512[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    # Tính tỷ lệ năng lượng trong dải formant giọng nói tiếng Việt (150 Hz - 3800 Hz)
    bin_hz = float(sample_rate) / float(n_fft)
    sp_lo = max(1, int(round(150.0 / bin_hz)))
    sp_hi = min(mag2.shape[1] - 1, int(round(3800.0 / bin_hz)))
    total_e = np.sum(mag2[:, 1:], axis=1) + 1e-12
    speech_e = np.sum(mag2[:, sp_lo : sp_hi + 1], axis=1)

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_rms = float(np.percentile(frame_rms, 15))
    peak_rms = float(np.percentile(frame_rms, 95))
    snr_db = float(20.0 * np.log10((peak_rms + 1e-7) / (noise_rms + 1e-7)))

    # Đo speech_band_ratio trên top 35% khung to nhất (vùng nghi có giọng nói)
    top_k = max(2, int(0.35 * n_frames))
    top_idx = np.argpartition(frame_rms, -top_k)[-top_k:]
    speech_band_ratio = float(np.mean(speech_e[top_idx] / total_e[top_idx]))

    stats["noise_floor_rms"] = noise_rms
    stats["peak_rms"] = peak_rms
    stats["snr_db"] = snr_db
    stats["speech_band_ratio"] = speech_band_ratio

    # Noise-Confidence Guard thích nghi theo SNR:
    # 1) Âm thanh studio siêu sạch (SNR >= 32 dB hoặc noise_rms < 0.0012): giữ nguyên
    if noise_rms < 0.0012 or snr_db >= 32.0 or peak_rms < 1e-4:
        return wav.astype(np.float32), stats

    # 2) Điều chỉnh cường độ trừ nhiễu mượt theo độ ồn thực tế:
    #    - Phòng khá yên tĩnh (SNR >= 20 dB): lọc êm (0.90) sạch nền mà vẫn giữ rõ phụ âm cao
    #    - Ồn vừa (SNR 12-20 dB): lọc tiêu chuẩn (1.25)
    #    - Ồn nặng (SNR < 12 dB): lọc mạnh (1.50)
    if snr_db >= 20.0:
        eff_oversub = min(oversubtract, 0.90)
        eff_floor = max(spectral_floor, 0.18)
    elif snr_db >= 12.0:
        eff_oversub = min(oversubtract, 1.25)
        eff_floor = max(spectral_floor, 0.13)
    else:
        eff_oversub = oversubtract
        eff_floor = spectral_floor

    # 3) Nếu khung thấp nhất quá gần đỉnh (clip toàn lời nói không lề lặng, hoặc nhiễu đều)
    #    thì giảm mạnh độ trừ để tránh ăn vào nguyên âm tiếng Việt
    floor_ratio = noise_rms / (peak_rms + 1e-7)
    if floor_ratio > 0.45:
        eff_oversub = min(eff_oversub, 0.75)
        eff_floor = max(eff_floor, 0.28)

    k_noise = max(3, int(0.16 * n_frames))
    noise_idx = np.argpartition(frame_rms, k_noise)[:k_noise]
    noise_psd = np.mean(mag2[noise_idx], axis=0, keepdims=True)

    # Làm mượt công suất tức thời theo trục thời gian (3 khung)
    mag2_sm = mag2.copy()
    if n_frames >= 3:
        mag2_sm[1:-1] = 0.25 * mag2[:-2] + 0.50 * mag2[1:-1] + 0.25 * mag2[2:]

    # Độ lợi Wiener thích nghi (Adaptive Spectral Subtraction)
    snr_post = mag2_sm / (noise_psd + 1e-10)
    gain = np.clip(1.0 - eff_oversub / np.maximum(snr_post, 1e-6), eff_floor, 1.0).astype(np.float32)

    # Làm mượt độ lợi theo trục tần số (3 bin) để loại bỏ "musical noise"
    gain_sm = gain.copy()
    gain_sm[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]

    # Tái tổng hợp Overlap-Add chuẩn cửa sổ Hann^2
    frames_clean = np.fft.irfft(spec * gain_sm, n=n_fft, axis=1).astype(np.float32) * _HANN_512[None, :]
    out = np.zeros(yp.size, dtype=np.float32)
    norm = np.zeros(yp.size, dtype=np.float32)
    for f in range(n_frames):
        s0 = f * hop
        out[s0 : s0 + n_fft] += frames_clean[f]
        norm[s0 : s0 + n_fft] += _HANN_512_SQ

    cleaned = out[pad : pad + n] / np.maximum(norm[pad : pad + n], 1e-6)
    stats["denoised"] = 1.0
    return cleaned.astype(np.float32), stats


def _soft_rms_normalize(wav: np.ndarray, target_active_rms: float = 0.17) -> np.ndarray:
    """
    Chuẩn hóa âm lượng theo RMS vùng giọng nói + Soft Peak Limiter:
      - Tránh lỗi 1 tiếng lách tách (relay / gõ bàn) làm nhỏ toàn bộ giọng nói như peak-norm thuần.
      - Đưa giọng nói xa từ mic đa hướng INMP441 về đúng mức âm lượng chuẩn của tập train!
    """
    if wav.size == 0:
        return wav.astype(np.float32)

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return wav.astype(np.float32)

    # Tính RMS của top 40% mẫu có biên độ lớn nhất (đại diện vùng đang phát âm)
    abs_w = np.abs(wav)
    p60 = float(np.percentile(abs_w, 60))
    active = wav[abs_w >= p60]
    active_rms = float(np.sqrt(np.mean(active * active) + 1e-12)) if active.size >= 32 else float(
        np.sqrt(np.mean(wav * wav) + 1e-12)
    )

    if active_rms > 1e-4:
        gain = min(18.0, max(0.35, target_active_rms / active_rms))
        out = wav * gain
    else:
        out = (wav / peak) * 0.90

    # Soft Limiter: giữ nguyên tuyến tính dưới 0.85, nén mềm các xung đột biến > 0.85 về <= 0.96
    new_peak = float(np.max(np.abs(out)))
    if new_peak > 0.95:
        out = np.tanh(out * 1.15) * 0.95
    return out.astype(np.float32)


def condition_waveform(
    wav: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    enable_denoise: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Chuỗi tiền xử lý đầy đủ cho mọi nguồn âm thanh (ESP32-C3 INMP441, Micro Web, file .mp3/.wav):
      1. Lọc DC + HPF 85Hz + Notch 50Hz + LPF 7400Hz
      2. Đo năng lượng & khử nhiễu quang phổ Adaptive Wiener (trước khi cắt khoảng lặng)
      3. Cắt khoảng lặng thích nghi theo nền nhiễu (adaptive noise-floor trimming)
      4. Chuẩn hóa âm lượng theo RMS giọng nói + Soft Peak Limiter
    """
    if wav.size == 0:
        return np.zeros(TARGET_SAMPLES, dtype=np.float32), {
            "raw_rms": 0.0,
            "clean_rms": 0.0,
            "rms_db": -120.0,
            "noise_floor_db": -120.0,
            "snr_db": 0.0,
            "speech_band_ratio": 0.0,
            "denoised": 0.0,
            "is_background_noise": 1.0,
        }

    filtered = apply_voice_band_filters(wav, sample_rate=sample_rate)
    raw_rms = float(np.sqrt(np.mean(filtered * filtered) + 1e-12))

    if enable_denoise:
        cleaned, q = spectral_wiener_denoise(filtered, sample_rate=sample_rate)
    else:
        cleaned = filtered
        q = {
            "noise_floor_rms": 0.0,
            "peak_rms": float(np.max(np.abs(filtered))),
            "snr_db": 35.0,
            "speech_band_ratio": 1.0,
            "denoised": 0.0,
        }

    clean_rms = float(np.sqrt(np.mean(cleaned * cleaned) + 1e-12))
    noise_rms = float(q.get("noise_floor_rms", 0.0))
    snr_db = float(q.get("snr_db", 35.0))
    sp_ratio = float(q.get("speech_band_ratio", 1.0))

    # Phát hiện nhiễu nền thuần (quạt / máy lạnh chạy đều không có biến điệu âm tiết lời nói)
    is_bg_noise = (
        raw_rms < SILENCE_RMS_THRESHOLD
        or (snr_db < MIN_SPEECH_SNR_DB and raw_rms < 0.065)
        or (snr_db < 4.2 and raw_rms < 0.045 and sp_ratio < 0.45)
        or (clean_rms < SILENCE_RMS_THRESHOLD * 0.75)
    )

    trimmed = trim_silence(cleaned, sample_rate=sample_rate)
    normalized = _soft_rms_normalize(trimmed)

    meta: Dict[str, float] = {
        "raw_rms": raw_rms,
        "clean_rms": clean_rms,
        "rms_db": float(20.0 * np.log10(max(raw_rms, 1e-7))),
        "noise_floor_db": float(20.0 * np.log10(max(noise_rms, 1e-7))),
        "snr_db": round(snr_db, 1),
        "speech_band_ratio": round(sp_ratio, 3),
        "denoised": float(q.get("denoised", 0.0)),
        "is_background_noise": 1.0 if is_bg_noise else 0.0,
    }
    return normalized, meta


def _normalize_waveform(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, float]:
    """Hàm tương thích ngược trả về (waveform đã lọc nhiễu & chuẩn hóa, raw_rms)."""
    out, meta = condition_waveform(wav, sample_rate=sample_rate, enable_denoise=True)
    return out, float(meta["raw_rms"])


def decode_audio_file_with_quality(
    file_path: Path, sample_rate: int = SAMPLE_RATE
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Giải mã file âm thanh kèm thông số chất lượng tín hiệu (SNR, nền nhiễu, trạng thái lọc)."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(file_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=30)
    if res.returncode != 0:
        err_msg = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg khong giai ma duoc file '{file_path.name}': {err_msg}")

    raw = res.stdout
    if len(raw) < 4:
        return condition_waveform(np.zeros(0, dtype=np.float32), sample_rate=sample_rate)

    valid_bytes = len(raw) - (len(raw) % 4)
    wav = np.frombuffer(raw[:valid_bytes], dtype=np.float32).copy()
    return condition_waveform(wav, sample_rate=sample_rate, enable_denoise=True)


def decode_audio_file(file_path: Path, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, float]:
    """
    Giải mã mọi file âm thanh (.mp3, .wav, .webm, .ogg, .m4a...) về mảng float32 mono 16kHz.
    Trả về: (waveform đã lọc nhiễu, cắt khoảng lặng & chuẩn hóa biên độ, raw_rms).
    """
    wav, meta = decode_audio_file_with_quality(file_path, sample_rate=sample_rate)
    return wav, float(meta["raw_rms"])


def decode_pcm16_bytes_with_quality(
    raw_pcm16: bytes, sample_rate: int = SAMPLE_RATE
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Giải mã siêu tốc (<3ms, không gọi FFmpeg) cho luồng PCM16 LE mono 16kHz trực tiếp từ ESP32-C3 INMP441."""
    valid_bytes = len(raw_pcm16) - (len(raw_pcm16) % 2)
    if valid_bytes < 64:
        return condition_waveform(np.zeros(0, dtype=np.float32), sample_rate=sample_rate)
    wav = np.frombuffer(raw_pcm16[:valid_bytes], dtype="<i2").astype(np.float32) / 32768.0
    return condition_waveform(wav, sample_rate=sample_rate, enable_denoise=True)


def _try_fast_decode_pcm16_wav_with_quality(
    raw_bytes: bytes, sample_rate: int = SAMPLE_RATE
) -> Optional[Tuple[np.ndarray, Dict[str, float]]]:
    """Giải mã siêu tốc (<3ms, không gọi FFmpeg) cho chunk .wav 16kHz mono 16-bit từ luồng thu âm liên tục."""
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == sample_rate:
                pcm = wf.readframes(wf.getnframes())
                if len(pcm) < 2:
                    return condition_waveform(np.zeros(0, dtype=np.float32), sample_rate=sample_rate)
                wav = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                return condition_waveform(wav, sample_rate=sample_rate, enable_denoise=True)
    except Exception:
        return None
    return None


def decode_audio_bytes_with_quality(
    raw_bytes: bytes, suffix: str = ".webm"
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Giải mã âm thanh từ buffer bytes kèm chỉ số chất lượng SNR / lọc nhiễu."""
    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    if clean_suffix in (".pcm", ".raw"):
        return decode_pcm16_bytes_with_quality(raw_bytes, sample_rate=SAMPLE_RATE)
    if clean_suffix == ".wav":
        fast = _try_fast_decode_pcm16_wav_with_quality(raw_bytes, sample_rate=SAMPLE_RATE)
        if fast is not None:
            return fast

    if len(clean_suffix) > 8 or not clean_suffix[1:].isalnum():
        clean_suffix = ".webm"
    with tempfile.NamedTemporaryFile(suffix=clean_suffix, delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = Path(tf.name)
    try:
        return decode_audio_file_with_quality(tmp_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def decode_audio_bytes(raw_bytes: bytes, suffix: str = ".webm") -> Tuple[np.ndarray, float]:
    """Giải mã âm thanh từ buffer bytes (upload HTTP / luồng ghi âm Micro trình duyệt)."""
    wav, meta = decode_audio_bytes_with_quality(raw_bytes, suffix=suffix)
    return wav, float(meta["raw_rms"])


def convert_bytes_to_mp3(raw_bytes: bytes, suffix: str, out_mp3_path: Path) -> None:
    """Chuyển đổi file âm thanh bất kỳ (vd: WebM từ Micro trình duyệt) sang file .mp3 chuẩn 16kHz."""
    ffmpeg = get_ffmpeg_exe()
    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    if len(clean_suffix) > 8 or not clean_suffix[1:].isalnum():
        clean_suffix = ".webm"

    out_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=clean_suffix, delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = Path(tf.name)
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(tmp_path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-b:a",
            "64k",
            str(out_mp3_path),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        if res.returncode != 0:
            err_msg = res.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"FFmpeg loi chuyen doi sang MP3: {err_msg}")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def trim_silence(
    wav: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = 20,
    hop_ms: int = 10,
    pad_ms: int = 110,
) -> np.ndarray:
    """
    Cắt bỏ khoảng lặng / nhiễu nền đầu-cuối thích nghi theo noise floor thực tế,
    giữ lề 110ms để bảo toàn phụ âm bật hơi đầu/cuối câu tiếng Việt.
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    hop_len = int(sample_rate * hop_ms / 1000)
    if wav.size <= frame_len * 2:
        return wav

    n_frames = 1 + (wav.size - frame_len) // hop_len
    if n_frames <= 1:
        return wav

    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = wav[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    max_rms = float(np.max(rms))
    if max_rms < 1e-4:
        return wav

    noise_floor = float(np.percentile(rms, 15))
    thresh = max(0.009, noise_floor * 2.1, 0.085 * max_rms)
    # Bảo vệ: nếu ngưỡng quá cao hơn 0.45 * max_rms thì hạ xuống
    thresh = min(thresh, 0.40 * max_rms)

    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return wav

    pad_samples = int(sample_rate * pad_ms / 1000)
    start = max(0, int(active[0]) * hop_len - pad_samples)
    end = min(wav.size, int(active[-1]) * hop_len + frame_len + pad_samples)
    if end - start < int(sample_rate * 0.22):
        return wav
    return wav[start:end]


def pad_or_crop_waveform(
    wav: np.ndarray,
    target_len: int = TARGET_SAMPLES,
    jitter: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Đưa waveform về đúng độ dài cố định TARGET_SAMPLES (3.6 giây)."""
    n = wav.size
    if n == target_len:
        return wav.astype(np.float32)

    if n > target_len:
        win = target_len
        energy = np.convolve(wav * wav, np.ones(1600, dtype=np.float32), mode="same")
        center = int(np.argmax(energy))
        start = max(0, min(n - win, center - win // 2))
        if jitter and rng is not None:
            shift = int(rng.integers(-int(0.08 * win), int(0.08 * win) + 1))
            start = max(0, min(n - win, start + shift))
        return wav[start : start + win].astype(np.float32)

    pad_total = target_len - n
    if jitter and rng is not None:
        left = int(rng.integers(0, pad_total + 1))
    else:
        left = pad_total // 2
    right = pad_total - left
    return np.pad(wav, (left, right), mode="constant").astype(np.float32)


def _generate_colored_noise(length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Sinh nhiễu môi trường thực tế cho mic đa hướng: quạt/máy lạnh (pink/brown), ù điện 50Hz, nhiễu trắng."""
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    if kind == "white":
        return white
    if kind == "hum50":
        t = np.arange(length, dtype=np.float32) / float(SAMPLE_RATE)
        ph1 = float(rng.uniform(0, 2.0 * np.pi))
        ph2 = float(rng.uniform(0, 2.0 * np.pi))
        hum = (
            0.70 * np.sin(2.0 * np.pi * 50.0 * t + ph1)
            + 0.35 * np.sin(2.0 * np.pi * 100.0 * t + ph2)
            + 0.15 * np.sin(2.0 * np.pi * 150.0 * t)
        ).astype(np.float32)
        return hum + 0.25 * white
    # Pink / Brown fan & air-conditioner noise qua lọc tần số FFT siêu nhanh
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
    slope = 0.65 if kind == "pink" else 1.05
    weights = 1.0 / np.maximum(freqs, 25.0) ** slope
    weights[0] = 0.0
    colored = np.fft.irfft(spec * weights, n=length).astype(np.float32)
    std = float(np.std(colored)) + 1e-7
    return (colored / std).astype(np.float32)


def _apply_farfield_room_reverb(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Giả lập độ vang phòng (Room Impulse Response) khi nói cách mic đa hướng INMP441 từ 0.5m - 3m:
    gồm phản xạ sớm (early reflections) + đuôi vang suy giảm hàm mũ (RT60 ~ 0.12s - 0.38s).
    """
    n = wav.size
    if n < 1600:
        return wav
    rt60 = float(rng.uniform(0.10, 0.36))
    rir_len = min(int(SAMPLE_RATE * rt60 * 0.75), 4200)
    if rir_len < 256:
        return wav

    t = np.arange(rir_len, dtype=np.float32) / float(SAMPLE_RATE)
    decay = np.exp(-6.9 * t / max(rt60, 0.08)).astype(np.float32)
    rir = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32) * decay * float(rng.uniform(0.06, 0.20))
    rir[0] = 1.0
    # Phản xạ tường sớm (10ms - 45ms)
    for d_ms, amp in ((12, 0.26), (24, 0.17), (39, 0.11)):
        d = int(SAMPLE_RATE * d_ms / 1000) + int(rng.integers(-45, 46))
        if 32 < d < rir_len:
            rir[d] += float(amp * rng.uniform(0.6, 1.25))

    # Tích chập nhanh bằng FFT (C-speed)
    n_fft = 1 << int(np.ceil(np.log2(n + rir_len)))
    conv = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[:n]
    return conv.astype(np.float32)


def augment_waveform(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Tăng cường dữ liệu âm thanh chuyên biệt cho MICRO THU ĐA HƯỚNG (INMP441) & phòng thực tế:
      - Biến đổi tốc độ & cao độ giọng nói 3 miền (0.84x - 1.18x)
      - Giả lập độ vang phòng xa (far-field room impulse response 0.5m - 3m)
      - Giả lập đáp tuyến tần số mic MEMS INMP441 / mic điện thoại / laptop
      - Phối trộn nhiễu quạt (pink/brown), ù điện lưới 50Hz/100Hz, xung click nhẹ (SNR 6 - 26 dB)
      - Áp dụng lại lọc băng thông 85Hz-7400Hz & chuẩn hóa biên độ để khớp pipeline suy luận!
    """
    x = wav.copy()

    # 1. Biến đổi tốc độ & cao độ (0.84x -> 1.18x)
    if rng.random() < 0.78:
        rate = float(rng.uniform(0.84, 1.18))
        new_len = max(1600, int(round(x.size / rate)))
        old_idx = np.linspace(0.0, x.size - 1, num=new_len, dtype=np.float32)
        x = np.interp(old_idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)

    # 2. Giả lập màu âm Micro (MEMS INMP441 sáng-rõ hoặc thu xa hơi đục)
    if rng.random() < 0.62 and x.size > 32:
        if rng.random() < 0.55:
            # Đáp tuyến MEMS sáng / nhấn trung-cao
            a = float(rng.uniform(0.15, 0.58))
            hp = np.empty_like(x)
            hp[0] = x[0]
            hp[1:] = x[1:] - a * x[:-1]
            x = hp
        else:
            # Thu xa suy hao dải cao
            w_len = int(rng.choice([3, 5]))
            k_lp = np.ones(w_len, dtype=np.float32) / float(w_len)
            blend = float(rng.uniform(0.30, 0.80))
            x = (1.0 - blend) * x + blend * np.convolve(x, k_lp, mode="same").astype(np.float32)

    # 3. Giả lập độ vang phòng khi nói xa mic đa hướng
    if rng.random() < 0.55 and x.size > 1600:
        x = _apply_farfield_room_reverb(x, rng)

    # Chuẩn hóa nhẹ sau EQ / reverb
    pk = float(np.max(np.abs(x)))
    if pk > 1e-4:
        x = (x / pk) * 0.90

    # 4. Đưa về đúng độ dài 3.6s với vị trí lệch thời gian ngẫu nhiên
    x = pad_or_crop_waveform(x, target_len=TARGET_SAMPLES, jitter=True, rng=rng)

    # 5. Thay đổi âm lượng (gần mic / xa mic 2-3m)
    if rng.random() < 0.80:
        gain = float(rng.uniform(0.40, 1.30))
        x = x * gain

    # 6. Phối trộn nhiễu nền thực tế đa dạng (quạt, điều hòa, ù 50Hz, tiếng ồn phòng) theo tỷ lệ SNR mục tiêu
    added_noise = False
    if rng.random() < 0.82:
        added_noise = True
        noise_kind = str(rng.choice(["pink", "brown", "white", "hum50"], p=[0.40, 0.28, 0.17, 0.15]))
        noise = _generate_colored_noise(x.size, noise_kind, rng)
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if sig_rms > 1e-3:
            target_snr_db = float(rng.uniform(7.0, 26.0))
            target_noise_rms = sig_rms / (10.0 ** (target_snr_db / 20.0))
            noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
            x = x + noise * (target_noise_rms / (noise_rms + 1e-7))
        else:
            x = x + float(rng.uniform(0.002, 0.020)) * noise

    # 7. Thi thoảng chèn 1 xung ngắn (tiếng gõ nhẹ / đóng công tắc) để model miễn nhiễm xung đột biến
    if rng.random() < 0.18:
        pos = int(rng.integers(200, x.size - 200))
        click_len = int(rng.integers(12, 65))
        click = rng.normal(0.0, 1.0, size=click_len).astype(np.float32) * np.exp(
            -np.linspace(0.0, 5.0, click_len, dtype=np.float32)
        )
        x[pos : pos + click_len] += click * float(rng.uniform(0.08, 0.35))

    # 8. Cho đi qua đúng bộ lọc băng thông + khử nhiễu (trên một phần mẫu nhiễu) để phân phối train khớp inference!
    if added_noise:
        x = apply_voice_band_filters(x, sample_rate=SAMPLE_RATE)
        if rng.random() < 0.35:
            x, _ = spectral_wiener_denoise(x, sample_rate=SAMPLE_RATE)
        x = _soft_rms_normalize(x)

    # 9. Đảo cực tín hiệu
    if rng.random() < 0.5:
        x = -x

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    mel_min = _hz_to_mel(np.array([fmin]))[0]
    mel_max = _hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - f_left) / max(1e-9, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-9, f_right - f_center)
        tri = np.maximum(0.0, np.minimum(up, down))
        enorm = 2.0 / max(1e-9, f_right - f_left)
        fb[m] = (tri * enorm).astype(np.float32)
    return fb


class NumpyLogMelDeltaExtractor:
    """
    Trích xuất đặc trưng 3 kênh (Log-Mel 64-bin, Delta, Delta-Delta) 100% NumPy thuần
    khớp từng bit với LogMelDeltaExtractor (PyTorch) để chạy siêu nhẹ trên Cloud (Render 512MB) cùng ONNX Runtime.
    Input : (B, TARGET_SAMPLES) float32
    Output: (B, 3, 64, 289) float32
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        fmin: float = FMIN,
        fmax: float = FMAX,
    ) -> None:
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.mel_fb = build_mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)

        # Khớp chính xác torch.hann_window(win_length, periodic=True) căn giữa trong khung n_fft
        idx = np.arange(win_length, dtype=np.float64)
        hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(win_length)))).astype(np.float32)
        win_centered = np.zeros(n_fft, dtype=np.float32)
        left_pad = (n_fft - win_length) // 2
        win_centered[left_pad : left_pad + win_length] = hann
        self.window_fft = win_centered
        self.delta_kernel = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32) / 10.0

    def _compute_delta(self, spec: np.ndarray) -> np.ndarray:
        # spec: (B, M, T)
        padded = np.pad(spec, ((0, 0), (0, 0), (2, 2)), mode="edge")
        k = self.delta_kernel
        return (
            k[0] * padded[:, :, 0:-4]
            + k[1] * padded[:, :, 1:-3]
            + k[2] * padded[:, :, 2:-2]
            + k[3] * padded[:, :, 3:-1]
            + k[4] * padded[:, :, 4:]
        ).astype(np.float32)

    def __call__(self, waveforms: np.ndarray) -> np.ndarray:
        w = np.asarray(waveforms, dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        # 1. Pre-emphasis 0.97
        x = np.concatenate([w[:, :1], w[:, 1:] - 0.97 * w[:, :-1]], axis=1)

        # 2. Reflect pad giống torch.stft(..., center=True)
        pad = self.n_fft // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
        n_frames = 1 + (x_pad.shape[1] - self.n_fft) // self.hop_length

        # 3. Framing vector hóa không copy dư thừa -> rfft -> power spectrum
        s0, s1 = x_pad.strides
        frames = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(x_pad.shape[0], n_frames, self.n_fft),
            strides=(s0, self.hop_length * s1, s1),
        )
        windowed = frames * self.window_fft[None, None, :]
        stft = np.fft.rfft(windowed, n=self.n_fft, axis=-1)  # (B, T, n_freqs)
        power = (stft.real * stft.real + stft.imag * stft.imag).astype(np.float32)
        power = np.transpose(power, (0, 2, 1))  # (B, n_freqs, T)

        # 4. Log-Mel + Delta + Delta-Delta
        mel = np.matmul(self.mel_fb[None, :, :], power)
        log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)
        delta1 = self._compute_delta(log_mel)
        delta2 = self._compute_delta(delta1)

        feat = np.stack([log_mel, delta1, delta2], axis=1).astype(np.float32)  # (B, 3, M, T)

        # 5. Chuẩn hóa theo từng kênh (ddof=1 khớp chính xác torch.Tensor.std)
        mean = feat.mean(axis=(2, 3), keepdims=True)
        std = np.maximum(feat.std(axis=(2, 3), ddof=1, keepdims=True), 1e-5)
        return ((feat - mean) / std).astype(np.float32)


if _HAS_TORCH:
    class LogMelDeltaExtractor(nn.Module):
        """
        Trích xuất tensor đặc trưng 3 kênh (Log-Mel 64-bin, Delta, Delta-Delta) bằng PyTorch thuần.
        Input : (B, TARGET_SAMPLES)
        Output: (B, 3, 64, T_frames)
        """

        def __init__(
            self,
            sample_rate: int = SAMPLE_RATE,
            n_fft: int = N_FFT,
            win_length: int = WIN_LENGTH,
            hop_length: int = HOP_LENGTH,
            n_mels: int = N_MELS,
            fmin: float = FMIN,
            fmax: float = FMAX,
        ) -> None:
            super().__init__()
            self.n_fft = n_fft
            self.win_length = win_length
            self.hop_length = hop_length
            self.n_mels = n_mels

            mel_fb = build_mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
            self.register_buffer("mel_fb", torch.from_numpy(mel_fb))
            self.register_buffer("window", torch.hann_window(win_length))

            delta_k = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32) / 10.0
            self.register_buffer("delta_kernel", delta_k.view(1, 1, 5))

        def _compute_delta(self, spec: torch.Tensor) -> torch.Tensor:
            b, m, t = spec.shape
            x = spec.reshape(b * m, 1, t)
            x_pad = F.pad(x, (2, 2), mode="replicate")
            d = F.conv1d(x_pad, self.delta_kernel)
            return d.reshape(b, m, t)

        def _spec_augment(self, feat: torch.Tensor) -> torch.Tensor:
            b, _, m, t = feat.shape
            out = feat.clone()
            for i in range(b):
                for _ in range(2):
                    if float(torch.rand(1).item()) < 0.55:
                        f_w = int(torch.randint(1, 7, (1,)).item())
                        f0 = int(torch.randint(0, max(1, m - f_w), (1,)).item())
                        out[i, :, f0 : f0 + f_w, :] = 0.0
                for _ in range(2):
                    if float(torch.rand(1).item()) < 0.55:
                        t_w = int(torch.randint(1, 18, (1,)).item())
                        t0 = int(torch.randint(0, max(1, t - t_w), (1,)).item())
                        out[i, :, :, t0 : t0 + t_w] = 0.0
            return out

        def forward(self, waveforms: torch.Tensor, apply_spec_augment: bool = False) -> torch.Tensor:
            x = torch.cat([waveforms[:, :1], waveforms[:, 1:] - 0.97 * waveforms[:, :-1]], dim=1)

            stft = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                return_complex=True,
            )
            power = stft.abs().pow(2.0)
            mel = torch.matmul(self.mel_fb.unsqueeze(0), power)
            log_mel = torch.log(mel.clamp_min(1e-6))

            delta1 = self._compute_delta(log_mel)
            delta2 = self._compute_delta(delta1)

            feat = torch.stack([log_mel, delta1, delta2], dim=1)

            mean = feat.mean(dim=(2, 3), keepdim=True)
            std = feat.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
            feat = (feat - mean) / std

            if apply_spec_augment:
                feat = self._spec_augment(feat)

            return feat
else:
    LogMelDeltaExtractor = NumpyLogMelDeltaExtractor  # type: ignore
