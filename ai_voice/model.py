"""
Kiến trúc mạng Deep Learning chạy local: VietnameseVoiceCommandCRNN
(2D-CNN + BiGRU 2 tầng + Attentive Statistics Pooling trên ảnh phổ Log-Mel 64-bin + Δ + ΔΔ).

Ưu điểm vượt trội cho bài toán 3 miền Bắc – Trung – Nam & đa dạng ngữ cảnh:
  - 2D-CNN trích xuất đặc trưng âm vị & thanh điệu cục bộ (6 thanh điệu & biến thể vùng miền).
  - 2-layer BiGRU đọc toàn bộ câu nói dài (tối đa 3.6 giây) theo hai chiều thời gian.
  - Attentive Statistics Pooling tự động tập trung vào cụm từ khóa/ngữ cảnh chính
    ("tối quá bật đèn", "mở giùm tui", "ngủ thôi dập đèn", "tắt dùm em nha") bất kể đứng đầu, giữa hay cuối câu!
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from audio_features import (
    LogMelDeltaExtractor,
    NumpyLogMelDeltaExtractor,
    SILENCE_RMS_THRESHOLD,
    TARGET_SAMPLES,
    decode_audio_bytes_with_quality,
    decode_audio_file_with_quality,
    decode_pcm16_bytes_with_quality,
    pad_or_crop_waveform,
)
from synonyms import ASSISTANT_INTENTS, CLASSES, CLASS_DISPLAY

DEFAULT_ONNX_MODEL_PATH = Path(__file__).resolve().parent.parent / "web" / "ai_model" / "voice_cmd_crnn.onnx"
DEFAULT_ONNX_META_PATH = Path(__file__).resolve().parent.parent / "web" / "ai_model" / "model_meta.json"


if _HAS_TORCH:
    class ConvBlock(nn.Module):
        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            stride: Tuple[int, int] = (1, 1),
            pool: Optional[Tuple[int, int]] = (2, 2),
            drop: float = 0.0,
        ) -> None:
            super().__init__()
            layers: List[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            ]
            if pool is not None:
                layers.append(nn.MaxPool2d(kernel_size=pool))
            if drop > 0.0:
                layers.append(nn.Dropout2d(drop))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class AttentiveStatsPooling(nn.Module):
        """Tập trung có trọng số (Self-Attention) vào các khung âm thanh mang ý nghĩa lệnh điều khiển."""

        def __init__(self, in_dim: int, attn_dim: int = 96) -> None:
            super().__init__()
            self.attn = nn.Sequential(
                nn.Linear(in_dim, attn_dim),
                nn.Tanh(),
                nn.Linear(attn_dim, 1),
            )

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            scores = self.attn(seq)               # (B, T, 1)
            weights = F.softmax(scores, dim=1)    # (B, T, 1)
            mean = torch.sum(weights * seq, dim=1)
            var = torch.sum(weights * (seq - mean.unsqueeze(1)).pow(2), dim=1).clamp_min(1e-6)
            std = torch.sqrt(var)
            return torch.cat([mean, std], dim=1)  # (B, 2*D)


    class VietnameseVoiceCommandCRNN(nn.Module):
        """
        CRNN + Attention gọn nhẹ (~490K tham số, ~2 MB):
          - Input : (B, 3, 64, ~289) Log-Mel + Δ + ΔΔ
          - CNN   : giảm chiều tần số 64 -> 32 -> 16 -> 8 -> 4, chiều thời gian 289 -> 145 -> 72 -> 36
          - BiGRU : 2 tầng ẩn 96x2 = 192 chiều trên chuỗi thời gian 36 khung (~100ms/khung)
          - ASP   : Attentive Statistics Pooling -> 384 chiều -> MLP Classifier -> 19 lớp ngữ cảnh
        """

        def __init__(self, num_classes: int = len(CLASSES)) -> None:
            super().__init__()
            self.num_classes = num_classes
            self.cnn = nn.Sequential(
                ConvBlock(3, 32, stride=(2, 2), pool=None, drop=0.0),
                ConvBlock(32, 64, stride=(1, 1), pool=(2, 2), drop=0.05),
                ConvBlock(64, 96, stride=(1, 1), pool=(2, 2), drop=0.10),
                ConvBlock(96, 128, stride=(1, 1), pool=(2, 1), drop=0.15),
            )
            self.freq_proj = nn.Sequential(
                nn.Linear(128 * 2, 128),
                nn.LayerNorm(128),
                nn.SiLU(inplace=True),
            )
            self.rnn = nn.GRU(
                input_size=128,
                hidden_size=96,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.20,
            )
            self.pool = AttentiveStatsPooling(in_dim=192, attn_dim=96)
            self.classifier = nn.Sequential(
                nn.Linear(192 * 2, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(inplace=True),
                nn.Dropout(0.35),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.cnn(x)  # (B, C=128, F=4, T=36)
            f_avg = h.mean(dim=2)          # (B, 128, T)
            f_max = h.max(dim=2).values    # (B, 128, T)
            seq = torch.cat([f_avg, f_max], dim=1).transpose(1, 2)  # (B, T, 256)
            seq = self.freq_proj(seq)      # (B, T, 128)
            rnn_out, _ = self.rnn(seq)     # (B, T, 192)
            emb = self.pool(rnn_out)       # (B, 384)
            return self.classifier(emb)

    # Alias tương thích ngược
    VietnameseVoiceCommandCNN = VietnameseVoiceCommandCRNN
else:
    ConvBlock = None  # type: ignore
    AttentiveStatsPooling = None  # type: ignore
    VietnameseVoiceCommandCRNN = None  # type: ignore
    VietnameseVoiceCommandCNN = None  # type: ignore


class LocalVoicePredictor:
    """
    Trình suy luận (Inference Engine) hỗ trợ kép:
      - Local PC (PyTorch .pt, tự dùng CUDA nếu có)
      - Cloud Render 512MB (ONNX Runtime CPU + NumPy thuần, KHÔNG cần PyTorch, ăn ~150MB RAM!)
    """

    def __init__(
        self,
        model_path: Path,
        device: Optional[str] = None,
        onnx_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_ONNX_MODEL_PATH
        self.meta_path = Path(meta_path) if meta_path else DEFAULT_ONNX_META_PATH
        self.prefer_onnx = os.environ.get("EX01_USE_ONNX", "0").strip().lower() in ("1", "true", "yes")
        self.engine: str = "none"
        self.device: Any = "cpu"
        self.extractor: Any = None
        self.np_extractor = NumpyLogMelDeltaExtractor()
        self.model: Any = None
        self.ort_session: Any = None
        self.classes: List[str] = list(CLASSES)
        self.metadata: Dict[str, Any] = {}
        self.loaded: bool = False
        self.load()

    def _load_onnx(self) -> bool:
        if not self.onnx_path.exists():
            return False
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            classes = list(CLASSES)
            metadata: Dict[str, Any] = {}
            if self.meta_path.exists():
                try:
                    meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta.get("classes"), list) and meta["classes"]:
                        classes = list(meta["classes"])
                    if isinstance(meta.get("metadata"), dict):
                        metadata = dict(meta["metadata"])
                except Exception:
                    pass

            self.ort_session = sess
            self.model = None
            self.classes = classes
            self.metadata = metadata
            self.device = "onnx-cpu"
            self.engine = "onnx"
            self.loaded = True
            return True
        except Exception as exc:
            print(f"[ONNX Load WARN] {exc}", flush=True)
            return False

    def _load_pytorch(self) -> bool:
        if not _HAS_TORCH or not self.model_path.exists():
            return False
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.extractor is None:
            self.extractor = LogMelDeltaExtractor().to(dev)
            self.extractor.eval()
        ckpt = torch.load(str(self.model_path), map_location=dev)
        classes = ckpt.get("classes", list(CLASSES))
        model = VietnameseVoiceCommandCRNN(num_classes=len(classes)).to(dev)
        try:
            model.load_state_dict(ckpt["state_dict"])
        except Exception:
            return False
        model.eval()

        self.device = dev
        self.classes = classes
        self.model = model
        self.ort_session = None
        self.metadata = ckpt.get("metadata", {})
        self.engine = "pytorch"
        self.loaded = True
        return True

    def load(self) -> bool:
        self.loaded = False
        self.model = None
        self.ort_session = None
        self.engine = "none"

        if self.prefer_onnx or not _HAS_TORCH or not self.model_path.exists():
            if self._load_onnx():
                return True
            if self._load_pytorch():
                return True
            return False

        if self._load_pytorch():
            return True
        return self._load_onnx()

    def _infer_tta_probs(self, batch_np: np.ndarray) -> np.ndarray:
        if self.engine == "onnx" and self.ort_session is not None:
            feats_np = self.np_extractor(batch_np)
            logits = self.ort_session.run(["logits"], {"features": feats_np})[0]
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_x = np.exp(shifted)
            probs_batch = exp_x / np.sum(exp_x, axis=1, keepdims=True)
            return probs_batch.mean(axis=0)

        with torch.no_grad():
            wav_tensor = torch.from_numpy(batch_np).to(self.device)
            feats = self.extractor(wav_tensor, apply_spec_augment=False)
            logits = self.model(feats)
            return F.softmax(logits, dim=1).mean(dim=0).cpu().numpy()

    def _predict_waveform(
        self,
        wav: np.ndarray,
        raw_rms: float,
        threshold: float = 0.60,
        margin: float = 0.0,
        quality: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = quality or {}
        rms_db = float(q.get("rms_db", 20.0 * np.log10(max(raw_rms, 1e-7))))
        snr_db = float(q.get("snr_db", 35.0))
        noise_floor_db = float(q.get("noise_floor_db", -80.0))
        speech_band_ratio = float(q.get("speech_band_ratio", 1.0))
        denoised = bool(q.get("denoised", 0.0) >= 0.5)
        is_bg_noise = bool(q.get("is_background_noise", 0.0) >= 0.5)

        if not self.loaded or (self.model is None and self.ort_session is None):
            raise RuntimeError("Model chua duoc nạp! Kiem tra voice_cmd_crnn.onnx hoac voice_cmd_cnn.pt.")

        if raw_rms < SILENCE_RMS_THRESHOLD or is_bg_noise:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            probs_map = {c: (1.0 if c == "unknown" else 0.0) for c in self.classes}
            return {
                "label": "unknown",
                "intent": "silence",
                "display_title": CLASS_DISPLAY["unknown"]["title"],
                "emoji": "🤫",
                "mqtt_command": None,
                "confidence": 1.0,
                "prob_margin": 1.0,
                "probabilities": probs_map,
                "threshold": threshold,
                "threshold_met": False,
                "is_relevant": False,
                "is_silence": True,
                "rms_db": round(rms_db, 1),
                "snr_db": round(snr_db, 1),
                "noise_floor_db": round(noise_floor_db, 1),
                "speech_band_ratio": round(speech_band_ratio, 3),
                "denoised": denoised,
                "latency_ms": latency_ms,
                "reply_text": "Dy bé bỏng hỏng nghe rõ, nói lại đi mà!",
                "reply_audio": "./ai_model/replies/reply_unclear.mp3",
                "message": "Lọc bỏ tiếng ồn nền / im lặng (không phát hiện giọng nói rõ).",
            }

        # Test-Time Augmentation 3 phiên bản dịch thời gian để ổn định trên câu dài & Micro đa hướng thật
        base_wav = pad_or_crop_waveform(wav, target_len=TARGET_SAMPLES, jitter=False)
        shift_px = int(0.05 * TARGET_SAMPLES)
        wav_left = np.roll(base_wav, -shift_px)
        wav_right = np.roll(base_wav, shift_px)

        batch_np = np.stack([base_wav, wav_left, wav_right], axis=0).astype(np.float32)
        probs = self._infer_tta_probs(batch_np)

        probs_map = {self.classes[i]: round(float(probs[i]), 4) for i in range(len(self.classes))}
        sorted_probs = np.sort(probs)[::-1]
        best_idx = int(np.argmax(probs))
        best_label = self.classes[best_idx]
        best_conf = float(probs[best_idx])
        second_conf = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        prob_margin = best_conf - second_conf

        disp = CLASS_DISPLAY.get(best_label, CLASS_DISPLAY["unknown"])
        unknown_prob = float(probs_map.get("unknown", 0.0))
        assistant_prob_sum = round(max(0.0, 1.0 - unknown_prob), 4)

        cmd_thresh = threshold
        social_thresh = max(0.52, threshold - 0.05)
        is_command = best_label in ("on", "off") and best_conf >= cmd_thresh and prob_margin >= margin
        is_assistant_other = (
            best_label in ASSISTANT_INTENTS
            and best_label not in ("on", "off")
            and best_conf >= social_thresh
            and prob_margin >= margin
        )
        is_relevant = is_command or is_assistant_other
        threshold_met = is_relevant
        mqtt_cmd = disp["mqtt_cmd"] if is_command else None

        if is_relevant:
            intent = best_label
            reply_text = disp.get("reply", "Dy bé bỏng nghe rồi nè!")
            reply_audio = disp.get("reply_audio", "")
            if is_command:
                msg = f"Đã nhận diện lệnh {disp['title']} ({best_conf*100:.1f}%) → lệnh MQTT: {mqtt_cmd}"
            else:
                msg = f"Ngữ cảnh hướng tới trợ lý: {disp['title']} ({best_conf*100:.1f}%)"
        else:
            intent = "unknown" if best_label == "unknown" else "unclear"
            reply_text = "Dy bé bỏng hỏng nghe rõ, nói lại đi mà!"
            reply_audio = "./ai_model/replies/reply_unclear.mp3"
            if best_label == "unknown":
                msg = f"Hội thoại ngoài lề / không nói với trợ lý ({best_conf*100:.1f}%) — bỏ qua."
            else:
                msg = (
                    f"Nghe lấp lửng {disp['title']} ({best_conf*100:.1f}%, chênh lệch {prob_margin*100:.0f}%) "
                    f"— chưa đủ rõ."
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "label": best_label,
            "intent": intent,
            "display_title": disp["title"],
            "emoji": disp["emoji"],
            "mqtt_command": mqtt_cmd,
            "confidence": round(best_conf, 4),
            "prob_margin": round(prob_margin, 4),
            "assistant_prob_sum": assistant_prob_sum,
            "is_addressed_to_assistant": is_relevant,
            "probabilities": probs_map,
            "threshold": threshold,
            "threshold_met": threshold_met,
            "is_relevant": is_relevant,
            "is_silence": False,
            "rms_db": round(rms_db, 1),
            "snr_db": round(snr_db, 1),
            "noise_floor_db": round(noise_floor_db, 1),
            "speech_band_ratio": round(speech_band_ratio, 3),
            "denoised": denoised,
            "latency_ms": latency_ms,
            "reply_text": reply_text,
            "reply_audio": reply_audio,
            "message": msg,
        }

    def predict_file(self, file_path: Path, threshold: float = 0.60, margin: float = 0.0) -> Dict[str, Any]:
        wav, quality = decode_audio_file_with_quality(file_path)
        return self._predict_waveform(
            wav, float(quality["raw_rms"]), threshold=threshold, margin=margin, quality=quality
        )

    def predict_bytes(
        self,
        raw_bytes: bytes,
        suffix: str = ".webm",
        threshold: float = 0.60,
        margin: float = 0.0,
    ) -> Dict[str, Any]:
        wav, quality = decode_audio_bytes_with_quality(raw_bytes, suffix=suffix)
        return self._predict_waveform(
            wav, float(quality["raw_rms"]), threshold=threshold, margin=margin, quality=quality
        )

    def predict_pcm16_bytes(
        self,
        raw_pcm16: bytes,
        threshold: float = 0.60,
        margin: float = 0.0,
    ) -> Dict[str, Any]:
        wav, quality = decode_pcm16_bytes_with_quality(raw_pcm16)
        return self._predict_waveform(
            wav, float(quality["raw_rms"]), threshold=threshold, margin=margin, quality=quality
        )
