"""
Export model PyTorch VietnameseVoiceCommandCRNN (voice_cmd_cnn.pt) sang định dạng ONNX
để chạy suy luận trực tiếp trên trình duyệt điện thoại (Firebase Hosting + ONNX Runtime Web)
mà không cần server Python.

Sử dụng:
    python export_onnx.py
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

CURRENT_DIR = Path(__file__).resolve().parent
EX01_DIR = CURRENT_DIR.parent
WEB_DIR = EX01_DIR / "web"
OUT_DIR = WEB_DIR / "ai_model"
SAMPLES_DIR = OUT_DIR / "samples"
ONNX_PATH = OUT_DIR / "voice_cmd_crnn.onnx"
META_PATH = OUT_DIR / "model_meta.json"

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from audio_features import (
    DURATION_SEC,
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    TARGET_SAMPLES,
    WIN_LENGTH,
    build_mel_filterbank,
)
from generate_dataset import DATASET_DIR, MANIFEST_PATH
from model import VietnameseVoiceCommandCRNN
from synonyms import CLASSES, CLASS_DISPLAY, CONTEXT_PHRASES, REGION_DISPLAY, SYNONYM_PHRASES
from train import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, infer_region_from_name


def _collect_quick_samples() -> List[Dict[str, str]]:
    """Copy các file .mp3 tiêu biểu đủ 19 lớp 3 miền vào web/ai_model/samples/ để test 1 chạm trên Firebase."""
    preferred = [
        ("on", "bac", "toi_roi_mo_den", "💡 Bật đèn: Tối rồi mở đèn lên nha", ""),
        ("off", "nam", "buon_ngu_qua_tat_den", "🌑 Tắt đèn: Buồn ngủ quá tắt đèn đi nha", ""),
        ("timer_on", "nam", "hen_gio_bat_den_sau_nam_phut", "⏰ Hẹn bật: Hẹn giờ bật đèn sau 5 phút", "hẹn giờ bật đèn sau năm phút"),
        ("timer_off", "bac", "hen_gio_tat_den_sau_muoi_giay", "⏲️ Hẹn tắt: Hẹn giờ tắt đèn sau 10 giây", "hẹn giờ tắt đèn sau mười giây"),
        ("timer_off", "nam", "hen_gio_tat_den_luc_muoi_gio_toi", "⏲️ Hẹn tắt: Hẹn tắt đèn lúc 10 giờ tối", "hẹn giờ tắt đèn lúc mười giờ tối"),
        ("timer_cancel", "nam", "huy_hen_gio_den", "🗑️ Hủy hẹn: Hủy hẹn giờ đèn", "hủy hẹn giờ đèn"),
        ("ask_lamp", "nam", "den_dang_bat_hay_tat", "🔎 Trạng thái: Đèn đang bật hay tắt", ""),
        ("ask_time", "nam", "may_gio_roi_ta", "🕒 Hỏi giờ: Mấy giờ rồi ta", ""),
        ("ask_date", "bac", "hom_nay_ngay_may", "📅 Hỏi ngày: Hôm nay ngày mấy", ""),
        ("ask_weather", "nam", "thoi_tiet_hom_nay_sao", "🌤️ Thời tiết: Thời tiết hôm nay sao", ""),
        ("ask_food", "nam", "hom_nay_an_gi", "🍜 Ăn gì: Hôm nay ăn gì bây giờ", ""),
        ("ask_joke", "bac", "ke_chuyen_cuoi_di", "😄 Chuyện cười: Kể chuyện cười đi", ""),
        ("mood", "nam", "hom_nay_minh_met_qua", "🫂 Tâm sự: Hôm nay mình mệt quá", ""),
        ("goodnight", "nam", "chuc_ban_ngu_ngon", "🌙 Ngủ ngon: Chúc bạn ngủ ngon nhé", ""),
        ("greet", "bac", "chao_buoi_sang", "👋 Chào hỏi: Chào buổi sáng nha", ""),
        ("wake", "bac", "di_be_bong_oi", "✨ Gọi tên: Dy bé bỏng ơi", ""),
        ("scold", "bac", "do_ngu", "😤 Nghe chửi: Đồ ngu", ""),
        ("praise", "nam", "de_thuong_qua_di", "🥰 Khen: Dễ thương quá đi", ""),
        ("thanks", "nam", "cam_on_be_bong_nha", "💖 Cảm ơn: Cảm ơn bé bỏng nha", ""),
        ("unknown", "bac", "anh_oi_lay_gium", "💬 Ngoài lề: Anh ơi lấy giùm cái điện thoại", ""),
        ("unknown", "nam", "bong_den_nay_bao_nhieu", "💬 Ngoài lề: Bóng đèn này bao nhiêu tiền", ""),
    ]

    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    samples: List[Dict[str, str]] = []
    for label, region, slug, title, sample_text in preferred:
        folder = DATASET_DIR / label
        if not folder.exists():
            continue
        match = None
        for p in sorted(folder.iterdir()):
            low = p.name.lower()
            if p.is_file() and p.suffix.lower() == ".mp3" and f"_{region}_" in low and slug in low:
                match = p
                break
        if match:
            dest_name = f"{label}__{match.name}"
            shutil.copy2(match, SAMPLES_DIR / dest_name)
            item = {
                "label": label,
                "region": region,
                "title": title,
                "filename": match.name,
                "url": f"./ai_model/samples/{dest_name}",
            }
            if sample_text:
                item["text"] = sample_text
            samples.append(item)
    return samples


def _compute_dataset_stats() -> Dict[str, Any]:
    manifest: Dict[str, Dict[str, Any]] = {}
    if MANIFEST_PATH.exists():
        try:
            entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            manifest = {f"{e.get('label')}/{e.get('filename')}": e for e in entries if isinstance(e, dict)}
        except Exception:
            manifest = {}

    counts: Dict[str, int] = {c: 0 for c in CLASSES}
    region_counts: Dict[str, int] = {"bac": 0, "trung": 0, "nam": 0, "other": 0}
    for label in CLASSES:
        folder = DATASET_DIR / label
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".webm", ".ogg", ".m4a", ".flac", ".aac"} and p.stat().st_size > 256:
                counts[label] += 1
                reg = infer_region_from_name(p.name, manifest.get(f"{label}/{p.name}"))
                region_counts[reg] = region_counts.get(reg, 0) + 1
    return {
        "counts": counts,
        "region_counts": region_counts,
        "total": sum(counts.values()),
    }


def export_model_to_onnx(
    model_path: Path = DEFAULT_MODEL_PATH,
    onnx_path: Path = ONNX_PATH,
    meta_path: Path = META_PATH,
    include_samples: bool = True,
) -> Dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file model PyTorch: {model_path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Xóa file .onnx.data cũ nếu có để đảm bảo luôn 1 file duy nhất
    data_sidecar = Path(str(onnx_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    ckpt = torch.load(str(model_path), map_location="cpu")
    classes: List[str] = ckpt.get("classes", list(CLASSES))
    metadata: Dict[str, Any] = ckpt.get("metadata", {})

    model = VietnameseVoiceCommandCRNN(num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    class _OnnxExportWrapper(torch.nn.Module):
        def __init__(self, core: VietnameseVoiceCommandCRNN) -> None:
            super().__init__()
            self.core = core

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.core.cnn(x)
            f_avg = h.mean(dim=2)
            f_max = h.max(dim=2).values
            seq = torch.cat([f_avg, f_max], dim=1).transpose(1, 2)
            seq = self.core.freq_proj(seq)
            h0 = torch.zeros((4, seq.size(0), 96), dtype=seq.dtype, device=seq.device)
            rnn_out, _ = self.core.rnn(seq, h0)
            emb = self.core.pool(rnn_out)
            return self.core.classifier(emb)

    export_mod = _OnnxExportWrapper(model).eval()

    # T_frames = 1 + TARGET_SAMPLES // HOP_LENGTH = 1 + 57600 // 200 = 289
    n_frames = 1 + TARGET_SAMPLES // HOP_LENGTH
    dummy_input = torch.randn(1, 3, N_MELS, n_frames, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": 14,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }
    # PyTorch >= 2.5 hỗ trợ dynamo=False để dùng exporter cổ điển ra 1 file ONNX gọn chuẩn
    try:
        torch.onnx.export(export_mod, dummy_input, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_mod, dummy_input, str(onnx_path), **export_kwargs)

    # Kiểm chứng độ khớp giữa PyTorch và ONNX Runtime với cả batch=1 và batch=3 (TTA)
    max_abs_diff = None
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        diffs = []
        for bs in (1, 3):
            test_in = torch.randn(bs, 3, N_MELS, n_frames, dtype=torch.float32)
            with torch.no_grad():
                pt_out = F.softmax(model(test_in), dim=1).numpy()
            ort_logits = sess.run(["logits"], {"features": test_in.numpy()})[0]
            exp_x = np.exp(ort_logits - np.max(ort_logits, axis=1, keepdims=True))
            ort_out = exp_x / np.sum(exp_x, axis=1, keepdims=True)
            diffs.append(float(np.max(np.abs(pt_out - ort_out))))
        max_abs_diff = max(diffs)
    except Exception as exc:
        print(f"[WARN] Bỏ qua bước kiểm chứng onnxruntime: {exc}")

    stats = _compute_dataset_stats()
    quick_samples = _collect_quick_samples() if include_samples else []

    report_data = None
    if DEFAULT_REPORT_PATH.exists():
        try:
            report_data = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report_data = None

    # Lưu sẵn mel_filterbank dưới dạng compact để JS khớp tuyệt đối từng bit nếu cần, kèm toàn bộ config DSP
    mel_fb = build_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, FMIN, FMAX)

    meta_payload: Dict[str, Any] = {
        "version": 1,
        "model_url": "./ai_model/voice_cmd_crnn.onnx",
        "model_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "classes": classes,
        "class_display": CLASS_DISPLAY,
        "region_display": REGION_DISPLAY,
        "synonyms": SYNONYM_PHRASES,
        "context_phrases": CONTEXT_PHRASES,
        "metadata": metadata,
        "dataset_counts": stats["counts"],
        "region_counts": stats["region_counts"],
        "total_files": stats["total"],
        "quick_samples": quick_samples,
        "history": (report_data or {}).get("history", [])[-30:],
        "audio_config": {
            "sample_rate": SAMPLE_RATE,
            "duration_sec": DURATION_SEC,
            "target_samples": TARGET_SAMPLES,
            "n_fft": N_FFT,
            "win_length": WIN_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "n_frames": n_frames,
            "fmin": FMIN,
            "fmax": FMAX,
            "silence_rms_threshold": SILENCE_RMS_THRESHOLD,
            "tta_shift_ratio": 0.05,
        },
        "mel_fb_checksum": round(float(np.sum(mel_fb)), 6),
        "max_onnx_prob_diff": max_abs_diff,
    }

    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_payload


def main() -> None:
    info = export_model_to_onnx()
    print("========================================================================")
    print("  EXPORT ONNX THANH CONG (SAN SANG DEPLOY FIREBASE HOSTING)")
    print("========================================================================")
    print(f"  ONNX Model   : {ONNX_PATH} ({info['model_size_kb']} KB)")
    print(f"  Metadata     : {META_PATH}")
    print(f"  Quick Samples: {len(info['quick_samples'])} file .mp3 trong {SAMPLES_DIR}")
    if info.get("max_onnx_prob_diff") is not None:
        print(f"  PyTorch vs ONNX max prob diff: {info['max_onnx_prob_diff']:.2e}")
    print("========================================================================")


if __name__ == "__main__":
    main()
