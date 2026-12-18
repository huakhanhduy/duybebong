"""
Local AI Voice + Web Dashboard Server cho Ex01 (Chạy hoàn toàn trên máy tính, cổng 8186).
  - Phục vụ giao diện Web Ex01 (Ex01_Relay_MQTT/web/index.html)
  - Suy luận local bằng model PyTorch CRNN + Attention (VietnameseVoiceCommandCRNN) hỗ trợ 3 miền Bắc – Trung – Nam & đa ngữ cảnh
  - Quản lý bộ dữ liệu .mp3 (upload .mp3, ghi âm Micro -> .mp3, sinh giọng 3 miền offline bằng Piper ONNX)
  - Tự động dùng GPU NVIDIA CUDA (Python 3.10) nếu có để Train lại siêu nhanh, tự nạp nóng model ngay khi xong!
"""

import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.serving import WSGIRequestHandler

CURRENT_DIR = Path(__file__).resolve().parent
EX01_DIR = CURRENT_DIR.parent
WEB_DIR = EX01_DIR / "web"

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from audio_features import SUPPORTED_AUDIO_EXTS, convert_bytes_to_mp3, get_ffmpeg_exe
from model import DEFAULT_ONNX_META_PATH, DEFAULT_ONNX_MODEL_PATH, LocalVoicePredictor
from synonyms import CLASSES, CLASS_DISPLAY, CONTEXT_PHRASES, REGION_DISPLAY, SYNONYM_PHRASES

try:
    from generate_dataset import DATASET_DIR, MANIFEST_PATH, slugify_vi, synthesize_single_phrase_mp3s
except Exception:
    DATASET_DIR = CURRENT_DIR / "dataset"
    MANIFEST_PATH = DATASET_DIR / "manifest.json"
    slugify_vi = lambda s: re.sub(r"[^a-z0-9_]+", "_", str(s).lower()).strip("_")  # type: ignore
    synthesize_single_phrase_mp3s = None  # type: ignore

try:
    from train import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, infer_region_from_name, train_voice_model
    _HAS_TRAIN = True
except Exception:
    DEFAULT_MODEL_PATH = CURRENT_DIR / "models" / "voice_cmd_cnn.pt"
    DEFAULT_REPORT_PATH = CURRENT_DIR / "models" / "training_report.json"

    def infer_region_from_name(name: str, meta: Optional[Dict[str, Any]] = None) -> str:  # type: ignore
        low = str(name).lower()
        for r in ("bac", "trung", "nam"):
            if f"_{r}_" in low or low.startswith(f"{r}_"):
                return r
        return "other"

    train_voice_model = None  # type: ignore
    _HAS_TRAIN = False

PUBLIC_URL: str = (
    os.environ.get("PUBLIC_URL")
    or os.environ.get("RENDER_EXTERNAL_URL")
    or ""
).strip().rstrip("/")
CLOUD_MODE: bool = (
    os.environ.get("EX01_CLOUD_MODE", "0").strip().lower() in ("1", "true", "yes")
    or bool(PUBLIC_URL)
    or not _HAS_TRAIN
)

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB

predictor_lock = threading.Lock()
predictor = LocalVoicePredictor(DEFAULT_MODEL_PATH)

train_lock = threading.Lock()
train_state: Dict[str, Any] = {
    "running": False,
    "stage": "idle",
    "percent": 0.0,
    "message": "Sẵn sàng huấn luyện lại model local 3 miền.",
    "logs": [],
    "error": None,
    "report": None,
}


def _detect_cuda_trainer_python() -> Optional[List[str]]:
    """Kiểm tra xem trên máy có Python hỗ trợ PyTorch CUDA GPU (vd: py -3.10 với RTX 3050) để train siêu nhanh không."""
    if CLOUD_MODE or os.name != "nt":
        return None
    for cmd in [["py", "-3.10"], ["py", "-3.12"]]:
        try:
            res = subprocess.run(
                cmd + ["-c", "import torch, sklearn; print('CUDA_OK' if torch.cuda.is_available() else 'NO')"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if res.returncode == 0 and "CUDA_OK" in res.stdout:
                return cmd
        except Exception:
            continue
    return None


CUDA_PYTHON_CMD = _detect_cuda_trainer_python()


def _load_manifest_map() -> Dict[str, Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return {f"{e.get('label')}/{e.get('filename')}": e for e in entries if isinstance(e, dict)}
    except Exception:
        return {}


def _get_dataset_stats() -> Dict[str, Any]:
    manifest = _load_manifest_map()
    counts: Dict[str, int] = {c: 0 for c in CLASSES}
    region_counts: Dict[str, int] = {"bac": 0, "trung": 0, "nam": 0, "other": 0}
    for label in CLASSES:
        folder = DATASET_DIR / label
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS and p.stat().st_size > 256:
                counts[label] += 1
                reg = infer_region_from_name(p.name, manifest.get(f"{label}/{p.name}"))
                region_counts[reg] = region_counts.get(reg, 0) + 1
    return {
        "counts": counts,
        "region_counts": region_counts,
        "total": sum(counts.values()),
    }


def _get_quick_samples() -> List[Dict[str, str]]:
    """Chọn sẵn các file .mp3 tiêu biểu đủ 19 lớp ngữ cảnh 3 miền Bắc – Trung – Nam để bấm test 1 chạm."""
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
            item = {
                "label": label,
                "region": region,
                "title": title,
                "filename": match.name,
                "url": f"/api/dataset/audio/{label}/{match.name}",
            }
            if sample_text:
                item["text"] = sample_text
            samples.append(item)
    if not samples and DEFAULT_ONNX_META_PATH.exists():
        try:
            meta = json.loads(DEFAULT_ONNX_META_PATH.read_text(encoding="utf-8"))
            if isinstance(meta.get("quick_samples"), list):
                return meta["quick_samples"]
        except Exception:
            pass
    return samples


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    return resp


@app.route("/")
def serve_index():
    return send_from_directory(str(WEB_DIR), "index.html")


@app.route("/train")
@app.route("/train.html")
def serve_train_studio():
    return send_from_directory(str(WEB_DIR), "train.html")


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "ok": True,
            "model_loaded": predictor.loaded,
            "engine": predictor.engine,
            "cloud_mode": CLOUD_MODE,
            "public_url": PUBLIC_URL,
        }
    )


@app.route("/api/model/status")
def api_model_status():
    stats = _get_dataset_stats()
    report_data = None
    if DEFAULT_REPORT_PATH.exists():
        try:
            report_data = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report_data = None

    with predictor_lock:
        loaded = predictor.loaded
        metadata = dict(predictor.metadata)
        device_str = str(predictor.device)

    with train_lock:
        t_state = {
            "running": train_state["running"],
            "stage": train_state["stage"],
            "percent": train_state["percent"],
            "message": train_state["message"],
        }

    return jsonify(
        {
            "loaded": loaded,
            "engine": predictor.engine,
            "cloud_mode": CLOUD_MODE,
            "public_url": PUBLIC_URL,
            "device": device_str,
            "cuda_train_available": CUDA_PYTHON_CMD is not None,
            "model_path": str(DEFAULT_ONNX_MODEL_PATH if predictor.engine == "onnx" else DEFAULT_MODEL_PATH),
            "model_size_kb": round(
                (DEFAULT_ONNX_MODEL_PATH if predictor.engine == "onnx" else DEFAULT_MODEL_PATH).stat().st_size / 1024.0,
                1,
            )
            if (DEFAULT_ONNX_MODEL_PATH if predictor.engine == "onnx" else DEFAULT_MODEL_PATH).exists()
            else 0,
            "metadata": metadata,
            "dataset_counts": stats["counts"],
            "region_counts": stats["region_counts"],
            "total_files": stats["total"],
            "classes": CLASSES,
            "class_display": CLASS_DISPLAY,
            "region_display": REGION_DISPLAY,
            "synonyms": SYNONYM_PHRASES,
            "context_phrases": CONTEXT_PHRASES,
            "quick_samples": _get_quick_samples(),
            "training": t_state,
            "history": (report_data or {}).get("history", [])[-50:],
        }
    )


@app.route("/api/voice/predict", methods=["POST"])
@app.route("/api/voice/stream", methods=["POST"])
def api_voice_predict():
    try:
        if request.is_json:
            body = request.get_json(silent=True) or {}
            label = str(body.get("label", "")).strip()
            filename = Path(str(body.get("filename", ""))).name
            threshold = float(body.get("threshold", 0.60))
            margin = float(body.get("margin", 0.0))
            if label not in CLASSES or not filename:
                return jsonify({"ok": False, "error": "Thiếu label hoặc filename hợp lệ."}), 400
            target = DATASET_DIR / label / filename
            if not target.exists():
                return jsonify({"ok": False, "error": f"Không tìm thấy file {label}/{filename}"}), 404
            with predictor_lock:
                res = predictor.predict_file(target, threshold=threshold, margin=margin)
            res["ok"] = True
            res["source"] = f"{label}/{filename}"
            return jsonify(res)

        audio_file = request.files.get("audio") or request.files.get("file")
        if audio_file is None:
            return jsonify({"ok": False, "error": "Không nhận được dữ liệu âm thanh (field 'audio' hoặc 'file')."}), 400

        raw_bytes = audio_file.read()
        if not raw_bytes or len(raw_bytes) < 64:
            return jsonify({"ok": False, "error": "File âm thanh quá ngắn hoặc rỗng."}), 400

        fname = audio_file.filename or "recording.webm"
        suffix = Path(fname).suffix.lower() or ".webm"
        threshold = float(request.form.get("threshold", 0.60))
        margin = float(request.form.get("margin", 0.0))

        with predictor_lock:
            res = predictor.predict_bytes(raw_bytes, suffix=suffix, threshold=threshold, margin=margin)
        res["ok"] = True
        res["source"] = fname
        return jsonify(res)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/dataset", methods=["GET"])
def api_dataset_list():
    manifest_map = _load_manifest_map()
    result: Dict[str, List[Dict[str, Any]]] = {}
    counts: Dict[str, int] = {}
    region_counts: Dict[str, int] = {"bac": 0, "trung": 0, "nam": 0, "other": 0}

    for label in CLASSES:
        folder = DATASET_DIR / label
        folder.mkdir(parents=True, exist_ok=True)
        items: List[Dict[str, Any]] = []
        for p in sorted(folder.iterdir(), key=lambda x: (not x.name.startswith(("rec_", "user_", "custom_")), x.name)):
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS and p.stat().st_size > 256:
                meta = manifest_map.get(f"{label}/{p.name}", {})
                region = infer_region_from_name(p.name, meta)
                region_counts[region] = region_counts.get(region, 0) + 1
                items.append(
                    {
                        "filename": p.name,
                        "label": label,
                        "region": region,
                        "context": meta.get("context", ""),
                        "size_kb": round(p.stat().st_size / 1024.0, 1),
                        "text": meta.get("text", ""),
                        "speaker": meta.get("speaker_display") or meta.get("speaker") or "file",
                        "is_user": p.name.startswith(("rec_", "user_", "custom_")),
                        "url": f"/api/dataset/audio/{label}/{p.name}",
                    }
                )
        result[label] = items
        counts[label] = len(items)

    return jsonify(
        {
            "ok": True,
            "counts": counts,
            "region_counts": region_counts,
            "total": sum(counts.values()),
            "files": result,
        }
    )


@app.route("/api/dataset/audio/<label>/<filename>")
def api_dataset_audio(label: str, filename: str):
    if label not in CLASSES:
        return jsonify({"ok": False, "error": "Nhãn không hợp lệ"}), 400
    safe_name = Path(filename).name
    target = DATASET_DIR / label / safe_name
    if not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "Không tìm thấy file âm thanh"}), 404
    return send_file(str(target))


@app.route("/api/dataset/upload", methods=["POST"])
def api_dataset_upload():
    label = str(request.form.get("label", "")).strip()
    if label not in CLASSES:
        return jsonify({"ok": False, "error": f"Nhãn không hợp lệ (chọn 1 trong {len(CLASSES)} lớp)."}), 400

    prefix = re.sub(r"[^a-zA-Z0-9_-]", "", str(request.form.get("prefix", "user"))) or "user"
    region = str(request.form.get("region", "")).strip().lower()
    if region not in ("bac", "trung", "nam"):
        region = ""
    note = slugify_vi(str(request.form.get("note", "")))[:28]

    files = request.files.getlist("files")
    if not files:
        single = request.files.get("file") or request.files.get("audio")
        if single:
            files = [single]

    if not files:
        return jsonify({"ok": False, "error": "Chưa chọn file .mp3 hoặc bản ghi âm nào."}), 400

    target_dir = DATASET_DIR / label
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Dict[str, Any]] = []

    for f in files:
        raw = f.read()
        if not raw or len(raw) < 128:
            continue
        orig_name = f.filename or "audio.webm"
        ext = Path(orig_name).suffix.lower() or ".webm"
        ts = int(time.time() * 1000) % 1000000
        stem = note if note else slugify_vi(Path(orig_name).stem)[:32]
        reg_tag = f"{region}_" if region else ""
        out_name = f"{prefix}_{reg_tag}{stem}_{ts}.mp3"
        out_path = target_dir / out_name

        try:
            if ext == ".mp3":
                out_path.write_bytes(raw)
            else:
                convert_bytes_to_mp3(raw, suffix=ext, out_mp3_path=out_path)
            saved.append(
                {
                    "filename": out_name,
                    "label": label,
                    "region": region or "other",
                    "size_kb": round(out_path.stat().st_size / 1024.0, 1),
                    "url": f"/api/dataset/audio/{label}/{out_name}",
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Lỗi lưu file {orig_name}: {exc}"}), 500

    return jsonify({"ok": True, "saved": saved, "stats": _get_dataset_stats()})


@app.route("/api/dataset/generate_tts", methods=["POST"])
def api_dataset_generate_tts():
    """Sinh nhanh file .mp3 tiếng Việt 3 miền (Bắc / Trung / Nam) hoàn toàn local bằng Piper ONNX."""
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    label = str(body.get("label", "")).strip()
    voice_mode = str(body.get("voice_mode", "all")).strip()

    if not text:
        return jsonify({"ok": False, "error": "Vui lòng nhập câu lệnh tiếng Việt."}), 400
    if label not in CLASSES:
        return jsonify({"ok": False, "error": f"Nhãn không hợp lệ (chọn 1 trong {len(CLASSES)} lớp)."}), 400

    try:
        created = synthesize_single_phrase_mp3s(text=text, label=label, voice_mode=voice_mode, prefix="custom")
        if not created:
            return jsonify({"ok": False, "error": "Không tạo được file .mp3."}), 500
        return jsonify({"ok": True, "created": created, "stats": _get_dataset_stats()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/dataset/<label>/<filename>", methods=["DELETE"])
def api_dataset_delete(label: str, filename: str):
    if label not in CLASSES:
        return jsonify({"ok": False, "error": "Nhãn không hợp lệ"}), 400
    safe_name = Path(filename).name
    target = DATASET_DIR / label / safe_name
    if not target.exists():
        return jsonify({"ok": False, "error": "File không tồn tại"}), 404
    target.unlink()
    return jsonify({"ok": True, "deleted": safe_name, "stats": _get_dataset_stats()})


# =============================================================================
# BACKGROUND MODEL RETRAINING (TỰ DÙNG GPU CUDA NẾU CÓ, FALLBACK CPU)
# =============================================================================
def _update_train_progress(info: Dict[str, Any]) -> None:
    with train_lock:
        train_state["stage"] = info.get("stage", "training")
        train_state["percent"] = info.get("percent", train_state["percent"])
        msg = info.get("message", "")
        train_state["message"] = msg
        if msg:
            ts = time.strftime("%H:%M:%S")
            train_state["logs"].append(f"[{ts}] {msg}")
            if len(train_state["logs"]) > 140:
                train_state["logs"] = train_state["logs"][-140:]


def _training_worker(mode: str, epochs: int) -> None:
    try:
        report: Optional[Dict[str, Any]] = None
        if CUDA_PYTHON_CMD is not None:
            cmd = CUDA_PYTHON_CMD + [
                "-u",
                str(CURRENT_DIR / "train.py"),
                "--mode",
                mode,
                "--epochs",
                str(epochs),
                "--batch-size",
                "48",
                "--json-progress",
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("PROGRESS_JSON:"):
                    try:
                        info = json.loads(line[len("PROGRESS_JSON:") :])
                        _update_train_progress(info)
                        if "report" in info:
                            report = info["report"]
                    except Exception:
                        pass
            ret = proc.wait()
            if ret != 0:
                err_out = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"GPU train thất bại (exit {ret}): {err_out[-400:]}")
        else:
            report = train_voice_model(
                dataset_dir=DATASET_DIR,
                model_path=DEFAULT_MODEL_PATH,
                report_path=DEFAULT_REPORT_PATH,
                epochs=epochs,
                mode=mode,
                progress_cb=_update_train_progress,
            )

        with predictor_lock:
            predictor.load()
        try:
            _update_train_progress({"stage": "exporting", "percent": 98.0, "message": "Đang xuất model ONNX cho trình duyệt / Firebase..."})
            from export_onnx import export_model_to_onnx
            onnx_info = export_model_to_onnx(include_samples=True)
            _update_train_progress({
                "stage": "done",
                "percent": 100.0,
                "message": f"✅ Đã xong & xuất ONNX ({onnx_info.get('model_size_kb', 0)} KB)! Chạy deploy_firebase.bat để đẩy lên điện thoại.",
            })
        except Exception as exp_exc:
            _update_train_progress({"stage": "done", "percent": 100.0, "message": f"⚠️ Đã train xong nhưng lỗi xuất ONNX: {exp_exc}"})
        with train_lock:
            train_state["running"] = False
            train_state["stage"] = "done"
            train_state["percent"] = 100.0
            train_state["report"] = report
            train_state["error"] = None
    except Exception as exc:
        with train_lock:
            train_state["running"] = False
            train_state["stage"] = "error"
            train_state["error"] = str(exc)
            train_state["message"] = f"Lỗi huấn luyện: {exc}"
            train_state["logs"].append(f"[ERR] {exc}")


@app.route("/api/model/train", methods=["POST"])
def api_model_train():
    body = request.get_json(silent=True) or {}
    mode = str(body.get("mode", "finetune")).strip().lower()
    if mode not in ("finetune", "scratch"):
        mode = "finetune"
    default_ep = 20 if mode == "finetune" else 55
    epochs = int(body.get("epochs", default_ep))
    epochs = max(5, min(epochs, 120))

    with train_lock:
        if train_state["running"]:
            return jsonify({"ok": False, "error": "Model đang trong quá trình huấn luyện, vui lòng đợi xong!"}), 409
        train_state["running"] = True
        train_state["stage"] = "starting"
        train_state["percent"] = 1.0
        accel = "NVIDIA GPU CUDA" if CUDA_PYTHON_CMD else "CPU"
        train_state["message"] = f"Khởi động huấn luyện CRNN 3 miền ({mode}, {epochs} epochs trên {accel})..."
        train_state["logs"] = [f"[{time.strftime('%H:%M:%S')}] Bắt đầu train CRNN 3 miền ({mode}, {epochs} epochs, {accel})..."]
        train_state["error"] = None
        train_state["report"] = None

    t = threading.Thread(target=_training_worker, args=(mode, epochs), daemon=True)
    t.start()
    return jsonify({"ok": True, "mode": mode, "epochs": epochs, "gpu": CUDA_PYTHON_CMD is not None})


@app.route("/api/model/train/status", methods=["GET"])
def api_model_train_status():
    with train_lock:
        return jsonify(dict(train_state))


# =============================================================================
# LOCAL TIMER SCHEDULER (HẸN GIỜ BẬT / TẮT ĐÈN CHẠY NGẦM QUA MQTT TCP 1883)
# =============================================================================
TIMERS_FILE = CURRENT_DIR / "timers.json"
timers_lock = threading.Lock()


def _mqtt_encode_rem_len(length: int) -> bytes:
    out = bytearray()
    while True:
        byte = length % 128
        length //= 128
        if length > 0:
            byte |= 0x80
        out.append(byte)
        if length == 0:
            break
    return bytes(out)


def _mqtt_publish_once(
    topic: str,
    payload: str,
    host: str = "broker.emqx.io",
    port: int = 1883,
    retain: bool = False,
) -> bool:
    """Publish MQTT 3.1.1 QoS 0 thuần Python stdlib (không cần cài thêm thư viện ngoài)."""
    try:
        cid = f"dy-srv-{uuid.uuid4().hex[:8]}".encode("utf-8")
        var_header = b"\x00\x04MQTT\x04\x02\x00\x1e"
        conn_payload = struct.pack("!H", len(cid)) + cid
        connect_pkt = b"\x10" + _mqtt_encode_rem_len(len(var_header) + len(conn_payload)) + var_header + conn_payload

        t_bytes = topic.encode("utf-8")
        p_bytes = payload.encode("utf-8")
        pub_body = struct.pack("!H", len(t_bytes)) + t_bytes + p_bytes
        pub_hdr = b"\x31" if retain else b"\x30"
        pub_pkt = pub_hdr + _mqtt_encode_rem_len(len(pub_body)) + pub_body

        with socket.create_connection((host, port), timeout=6) as sock:
            sock.sendall(connect_pkt)
            ack = sock.recv(4)
            if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0x00:
                return False
            sock.sendall(pub_pkt)
            sock.sendall(b"\xe0\x00")
        return True
    except Exception as exc:
        print(f"[MQTT ERR] {exc}", flush=True)
        return False


def _load_timers() -> List[Dict[str, Any]]:
    if not TIMERS_FILE.exists():
        return []
    try:
        data = json.loads(TIMERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_timers(items: List[Dict[str, Any]]) -> None:
    TIMERS_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def _timer_scheduler_loop() -> None:
    while True:
        time.sleep(1.0)
        now = datetime.now()
        now_ts = time.time()
        hhmm = now.strftime("%H:%M")
        today_str = now.strftime("%Y-%m-%d")
        changed = False
        to_fire: List[Dict[str, Any]] = []

        with timers_lock:
            timers = _load_timers()
            for item in timers:
                if not item.get("enabled", True):
                    continue
                kind = item.get("kind", "clock")
                if kind == "countdown":
                    fire_at = float(item.get("fire_at_ts", 0))
                    if fire_at > 0 and now_ts >= fire_at:
                        to_fire.append(dict(item))
                        item["enabled"] = False
                        item["last_fired"] = now.strftime("%Y-%m-%d %H:%M:%S")
                        changed = True
                elif kind == "clock":
                    if item.get("time_hm") == hhmm and item.get("last_fired_date") != today_str:
                        to_fire.append(dict(item))
                        item["last_fired_date"] = today_str
                        item["last_fired"] = now.strftime("%Y-%m-%d %H:%M:%S")
                        if not item.get("repeat_daily", False):
                            item["enabled"] = False
                        changed = True
            if changed:
                _save_timers(timers)

        for job in to_fire:
            action = str(job.get("action", "ON")).upper()
            topic = str(job.get("topic", "/huakhanhduy/ex01/relay/cmd")).strip() or "/huakhanhduy/ex01/relay/cmd"
            ok = _mqtt_publish_once(topic, action)
            print(f"[Timer Local] Đã tới giờ ({job.get('label', '')}) -> MQTT {topic} = {action} (ok={ok})", flush=True)
            spk_clip = "reply_timer_on" if action == "ON" else "reply_timer_off"
            threading.Thread(
                target=_mqtt_publish_once,
                args=(ESP32_TOPIC_SPEAKER_CMD, f"PLAY:/api/esp32/speaker_pcm/{spk_clip}"),
                daemon=True,
            ).start()


def _format_countdown_label(total_sec: int, fire_at_hm: str) -> str:
    total_sec = max(1, int(total_sec))
    if total_sec < 60:
        return f"Sau {total_sec} giây ({fire_at_hm})"
    if total_sec % 60 == 0:
        mins = total_sec // 60
        if mins >= 60 and mins % 60 == 0:
            return f"Sau {mins // 60} tiếng ({fire_at_hm})"
        if mins >= 60:
            return f"Sau {mins // 60} tiếng {mins % 60} phút ({fire_at_hm})"
        return f"Sau {mins} phút ({fire_at_hm})"
    mins, secs = divmod(total_sec, 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"Sau {hrs}g {rem_m}p {secs}s ({fire_at_hm})"
    return f"Sau {mins} phút {secs} giây ({fire_at_hm})"


@app.route("/api/timers", methods=["GET"])
def api_timers_list():
    with timers_lock:
        return jsonify({"ok": True, "server_managed": True, "timers": _load_timers()})


@app.route("/api/timers", methods=["POST"])
def api_timers_create():
    body = request.get_json(silent=True) or {}
    action = str(body.get("action", "ON")).upper()
    if action not in ("ON", "OFF"):
        return jsonify({"ok": False, "error": "Hành động phải là ON hoặc OFF"}), 400
    kind = str(body.get("kind", "clock")).lower()
    topic = str(body.get("topic", "/huakhanhduy/ex01/relay/cmd")).strip() or "/huakhanhduy/ex01/relay/cmd"

    item: Dict[str, Any] = {
        "id": uuid.uuid4().hex[:10],
        "kind": kind,
        "action": action,
        "topic": topic,
        "enabled": True,
        "source": str(body.get("source", "ui")),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if kind == "countdown":
        raw_sec = body.get("duration_sec")
        if raw_sec is None:
            raw_sec = body.get("seconds")
        if raw_sec is not None:
            total_sec = max(3, min(int(round(float(raw_sec))), 86400))
        else:
            minutes = max(1, min(int(round(float(body.get("minutes", 15)))), 1440))
            total_sec = minutes * 60
        fire_ts = time.time() + total_sec
        item["duration_sec"] = total_sec
        item["minutes"] = round(total_sec / 60.0, 2) if total_sec < 60 else (total_sec // 60)
        item["fire_at_ts"] = fire_ts
        item["fire_at_hm"] = datetime.fromtimestamp(fire_ts).strftime("%H:%M:%S" if total_sec < 60 else "%H:%M")
        item["repeat_daily"] = False
        item["label"] = _format_countdown_label(total_sec, item["fire_at_hm"])
    else:
        time_hm = str(body.get("time_hm", "")).strip()
        if not re.match(r"^\d{2}:\d{2}$", time_hm):
            return jsonify({"ok": False, "error": "Giờ hẹn không hợp lệ (định dạng HH:MM)"}), 400
        item["time_hm"] = time_hm
        item["repeat_daily"] = bool(body.get("repeat_daily", False))
        item["label"] = f"{time_hm} ({'Hằng ngày' if item['repeat_daily'] else '1 lần'})"

    with timers_lock:
        timers = _load_timers()
        timers.append(item)
        _save_timers(timers)
    return jsonify({"ok": True, "timer": item, "timers": timers})


@app.route("/api/timers/<timer_id>/toggle", methods=["POST"])
def api_timers_toggle(timer_id: str):
    with timers_lock:
        timers = _load_timers()
        for t in timers:
            if t.get("id") == timer_id:
                t["enabled"] = not bool(t.get("enabled", True))
                if t["enabled"] and t.get("kind") == "countdown":
                    total_sec = int(t.get("duration_sec") or round(float(t.get("minutes", 15)) * 60))
                    total_sec = max(3, min(total_sec, 86400))
                    t["duration_sec"] = total_sec
                    t["fire_at_ts"] = time.time() + total_sec
                    t["fire_at_hm"] = datetime.fromtimestamp(t["fire_at_ts"]).strftime(
                        "%H:%M:%S" if total_sec < 60 else "%H:%M"
                    )
                    t["label"] = _format_countdown_label(total_sec, t["fire_at_hm"])
                _save_timers(timers)
                return jsonify({"ok": True, "timers": timers})
    return jsonify({"ok": False, "error": "Không tìm thấy lịch hẹn"}), 404


@app.route("/api/timers/<timer_id>", methods=["DELETE"])
def api_timers_delete(timer_id: str):
    with timers_lock:
        timers = [t for t in _load_timers() if t.get("id") != timer_id]
        _save_timers(timers)
    return jsonify({"ok": True, "timers": timers})


@app.route("/api/timers/clear", methods=["POST"])
def api_timers_clear():
    body = request.get_json(silent=True) or {}
    action_filter = str(body.get("action", "ALL")).upper()
    if action_filter not in ("ON", "OFF", "ALL"):
        action_filter = "ALL"
    delete_disabled = bool(body.get("include_disabled", False))
    removed_count = 0
    with timers_lock:
        timers = _load_timers()
        kept: List[Dict[str, Any]] = []
        for t in timers:
            matches_action = action_filter == "ALL" or str(t.get("action", "")).upper() == action_filter
            is_target = matches_action and (delete_disabled or bool(t.get("enabled", True)))
            if is_target:
                removed_count += 1
                continue
            kept.append(t)
        _save_timers(kept)
    return jsonify({"ok": True, "removed": removed_count, "timers": kept})


# =============================================================================
# COMFORT SONG (NHẠC AN ỦI KHI THAN BUỒN — NGƯỜI DÙNG TỰ NẠP FILE .MP3 CÁ NHÂN)
# =============================================================================
COMFORT_SONG_PATH = CURRENT_DIR / "comfort_song.mp3"


@app.route("/api/music/comfort/status", methods=["GET"])
def api_comfort_song_status():
    exists = COMFORT_SONG_PATH.exists() and COMFORT_SONG_PATH.stat().st_size > 1024
    return jsonify(
        {
            "ok": True,
            "has_song": exists,
            "size_kb": round(COMFORT_SONG_PATH.stat().st_size / 1024.0, 1) if exists else 0,
            "url": "/api/music/comfort" if exists else "",
        }
    )


@app.route("/api/music/comfort", methods=["GET"])
def api_comfort_song_get():
    if not COMFORT_SONG_PATH.exists():
        return jsonify({"ok": False, "error": "Chưa lưu file nhạc an ủi."}), 404
    return send_file(str(COMFORT_SONG_PATH), mimetype="audio/mpeg")


@app.route("/api/music/comfort", methods=["POST"])
def api_comfort_song_upload():
    f = request.files.get("file") or request.files.get("audio")
    if f is None:
        return jsonify({"ok": False, "error": "Chưa chọn file nhạc."}), 400
    raw = f.read()
    if len(raw) < 1024:
        return jsonify({"ok": False, "error": "File nhạc không hợp lệ."}), 400
    COMFORT_SONG_PATH.write_bytes(raw)
    return jsonify({"ok": True, "size_kb": round(len(raw) / 1024.0, 1), "url": "/api/music/comfort"})


# =============================================================================
# ESP32-C3 INMP441 MIC + MAX98357A SPEAKER STREAMING & AUTO-DISCOVERY
# =============================================================================
ESP32_UDP_DISCOVERY_PORT = 8187
ESP32_TOPIC_RELAY_CMD = "/huakhanhduy/ex01/relay/cmd"
ESP32_TOPIC_VOICE_SERVER = "/huakhanhduy/ex01/voice/server"
ESP32_TOPIC_VOICE_EVENT = "/huakhanhduy/ex01/voice/event"
ESP32_TOPIC_MIC_CMD = "/huakhanhduy/ex01/mic/cmd"
ESP32_TOPIC_SPEAKER_CMD = "/huakhanhduy/ex01/speaker/cmd"
ESP32_TOPIC_DISPLAY_CMD = "/huakhanhduy/ex01/display/cmd"

REPLIES_DIR = WEB_DIR / "ai_model" / "replies"
TTS_TOKENS_DIR = WEB_DIR / "ai_model" / "tts_tokens"
CHIBI_WEB_DIR = WEB_DIR / "chibi"
CUSTOM_DISPLAY_DIR = CURRENT_DIR / "custom_display"
CUSTOM_DISPLAY_DIR.mkdir(parents=True, exist_ok=True)
ESP32_SPEAKER_SR = 16000

CHIBI_EMOTIONS: List[Dict[str, Any]] = [
    {"id": "happy", "label": "Vui vẻ / Chào", "emoji": "😊", "intents": ["greet", "idle"], "url": "./chibi/happy.jpg"},
    {"id": "listening", "label": "Đang lắng nghe", "emoji": "👂", "intents": ["wake", "listening"], "url": "./chibi/listening.jpg"},
    {"id": "lamp_on", "label": "Bật đèn sáng", "emoji": "💡", "intents": ["on"], "url": "./chibi/lamp_on.jpg"},
    {"id": "lamp_off", "label": "Tắt đèn êm dịu", "emoji": "🌑", "intents": ["off"], "url": "./chibi/lamp_off.jpg"},
    {"id": "comfort", "label": "An ủi / Thương", "emoji": "🫂", "intents": ["mood"], "url": "./chibi/comfort.jpg"},
    {"id": "sad", "label": "Buồn / Dỗi", "emoji": "😢", "intents": ["scold"], "url": "./chibi/sad.jpg"},
    {"id": "love", "label": "Ngại / Yêu thương", "emoji": "🥰", "intents": ["praise", "thanks"], "url": "./chibi/love.jpg"},
    {"id": "laugh", "label": "Cười tít mắt", "emoji": "😄", "intents": ["ask_joke"], "url": "./chibi/laugh.jpg"},
    {"id": "sleepy", "label": "Ngủ ngon", "emoji": "🌙", "intents": ["goodnight"], "url": "./chibi/sleepy.jpg"},
    {"id": "hungry", "label": "Thèm ăn", "emoji": "🍜", "intents": ["ask_food"], "url": "./chibi/hungry.jpg"},
    {"id": "thinking", "label": "Suy nghĩ / Tra cứu", "emoji": "🤔", "intents": ["ask_time", "ask_date", "ask_weather", "ask_lamp", "timer_on", "timer_off", "timer_cancel"], "url": "./chibi/thinking.jpg"},
    {"id": "confused", "label": "Ngơ ngác", "emoji": "❓", "intents": ["unclear"], "url": "./chibi/confused.jpg"},
]

INTENT_TO_CHIBI_EMOTION: Dict[str, str] = {
    "on": "lamp_on",
    "off": "lamp_off",
    "ask_lamp": "thinking",
    "timer_on": "thinking",
    "timer_off": "thinking",
    "timer_cancel": "thinking",
    "ask_time": "thinking",
    "ask_date": "thinking",
    "ask_weather": "thinking",
    "ask_food": "hungry",
    "ask_joke": "laugh",
    "wake": "listening",
    "greet": "happy",
    "mood": "comfort",
    "goodnight": "sleepy",
    "scold": "sad",
    "praise": "love",
    "thanks": "love",
    "unclear": "confused",
}


def _intent_to_chibi_emotion(intent: str, relay_is_on: Optional[bool] = None) -> str:
    key = str(intent or "").strip().lower()
    if key in INTENT_TO_CHIBI_EMOTION:
        return INTENT_TO_CHIBI_EMOTION[key]
    if any(e["id"] == key for e in CHIBI_EMOTIONS):
        return key
    return "lamp_on" if relay_is_on else "happy"

esp32_lock = threading.Lock()
esp32_events: List[Dict[str, Any]] = []
esp32_event_seq: int = 0
esp32_last_wav_bytes: Optional[bytes] = None
esp32_last_audio_meta: Dict[str, Any] = {}
esp32_server_port: int = int(os.environ.get("EX01_PORT", "8186"))
esp32_server_lan_ip: str = ""
# Danh sách khoảng thời gian loa Web / ESP32 đang phát (start_ts, end_ts) để chặn 100% vọng loa vào INMP441
esp32_echo_windows: List[List[float]] = []
esp32_active_playback_idx: Optional[int] = None

# Cache & Registry luồng PCM16 16kHz mono gửi thẳng xuống loa MAX98357A trên ESP32-C3
esp32_speaker_lock = threading.Lock()
_pcm16_file_cache: Dict[str, bytes] = {}
esp32_speaker_clips: Dict[str, Dict[str, Any]] = {}
esp32_speaker_clip_order: List[str] = []
_esp32_food_idx: int = 0
_esp32_joke_idx: int = 0
_esp32_weather_cache: Dict[str, Any] = {"ts": 0.0, "data": None}

# Bộ gộp & chống xử lý lặp khi người dùng nói liên tục nhiều câu cùng 1 mục đích (vd: "bật đèn, bật đèn...")
esp32_dedup_lock = threading.Lock()
esp32_last_intent_state: Dict[str, Any] = {
    "intent": "",
    "exec_ts": 0.0,
    "last_seen_ts": 0.0,
    "repeat_count": 0,
}


def _check_esp32_intent_dedup(
    intent: str, now_ts: float, relay_is_on: Optional[bool]
) -> Tuple[bool, int, float]:
    """
    Kiểm tra xem ý định mới nhận từ Mic ESP32 có TRÙNG MỤC ĐÍCH liên tiếp với lệnh vừa xử lý không.
    - Nếu người dùng nói liên tục cùng 1 mục đích (vd: "bật đèn", 2s sau "mở đèn", 2s sau "bật đèn"):
      trả về (True, repeat_count, delta_sec) để gộp lại, KHÔNG gửi lặp Relay & KHÔNG nói lặp loa.
    - Nếu đổi sang mục đích KHÁC (vd: vừa "bật đèn" xong đổi sang "tắt đèn" hoặc "mấy giờ rồi"):
      xử lý NGAY LẬP TỨC (0ms độ trễ)!
    """
    if not intent or intent in ("unknown", "unclear", "echo_muted"):
        return False, 0, 0.0

    # Ngưỡng cửa sổ gộp theo từng nhóm mục đích
    if intent in ("on", "off"):
        base_window = 6.0
    elif intent in ("ask_food", "ask_joke"):
        base_window = 3.5
    else:
        base_window = 5.0
    burst_slide_window = 3.5  # Nếu người dùng lặp liên hồi mỗi 2-3s thì giữ trạng thái gộp tới khi ngừng hẳn

    with esp32_dedup_lock:
        prev_intent = str(esp32_last_intent_state.get("intent", ""))
        prev_exec_ts = float(esp32_last_intent_state.get("exec_ts", 0.0))
        prev_seen_ts = float(esp32_last_intent_state.get("last_seen_ts", 0.0))
        prev_count = int(esp32_last_intent_state.get("repeat_count", 0))

        delta_exec = now_ts - prev_exec_ts
        delta_seen = now_ts - prev_seen_ts

        same_goal = (intent == prev_intent) and (
            delta_exec <= base_window or delta_seen <= burst_slide_window
        )

        # Trường hợp đặc biệt: nếu lệnh là ON nhưng thực tế đèn vẫn đang OFF (vd vừa tắt bằng tay/nút BOOT) -> vẫn cho bật!
        if same_goal and intent == "on" and relay_is_on is False and delta_exec > 1.5:
            same_goal = False
        if same_goal and intent == "off" and relay_is_on is True and delta_exec > 1.5:
            same_goal = False

        if same_goal:
            new_count = prev_count + 1
            esp32_last_intent_state["last_seen_ts"] = now_ts
            esp32_last_intent_state["repeat_count"] = new_count
            return True, new_count, round(delta_seen, 2)

        # Mục đích mới hoặc đã hết cửa sổ chống lặp -> ghi nhận lần thực thi mới
        esp32_last_intent_state["intent"] = intent
        esp32_last_intent_state["exec_ts"] = now_ts
        esp32_last_intent_state["last_seen_ts"] = now_ts
        esp32_last_intent_state["repeat_count"] = 1
        return False, 1, round(delta_exec, 2)


def _decode_file_to_pcm16(file_path: Path, sample_rate: int = ESP32_SPEAKER_SR) -> bytes:
    """
    Giải mã file .mp3/.wav sang PCM16 LE mono 16kHz + tăng độ lớn giọng nói (RMS Mastering + Soft Limiter)
    để loa MAX98357A phát TO RÕ gấp ~2.5-3x so với mức gốc mà không vỡ/rè tiếng, cache sẵn trong RAM (<1ms lần sau).
    """
    cache_key = f"v2_loud|{file_path.resolve()}|{sample_rate}"
    with esp32_speaker_lock:
        cached = _pcm16_file_cache.get(cache_key)
    if cached is not None:
        return cached

    if not file_path.exists() or not file_path.is_file():
        return b""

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
        "s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=20)
    if res.returncode != 0 or len(res.stdout) < 4:
        return b""

    raw = res.stdout[: len(res.stdout) - (len(res.stdout) % 2)]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size > 0:
        # Khử DC offset & đo RMS trên vùng có tiếng nói thực (bỏ khoảng lặng đầu/cuối)
        samples = samples - float(np.mean(samples))
        abs_s = np.abs(samples)
        active = samples[abs_s > 0.015]
        active_rms = float(np.sqrt(np.mean(active * active))) if active.size >= 64 else float(np.sqrt(np.mean(samples * samples)))
        if active_rms > 1e-4:
            # Nâng RMS giọng nói lên mục tiêu 0.40 (-8 dBFS chuẩn loa thông minh) + nén đỉnh mềm tanh chống méo
            target_rms = 0.40
            gain = min(5.5, max(1.0, target_rms / active_rms))
            boosted = samples * gain
            samples = 0.97 * np.tanh(boosted / 0.97)
    pcm_out = (np.clip(samples, -0.99, 0.99) * 32767.0).astype("<i2").tobytes()

    with esp32_speaker_lock:
        if len(_pcm16_file_cache) > 160:
            _pcm16_file_cache.clear()
        _pcm16_file_cache[cache_key] = pcm_out
    return pcm_out


def _stitch_tokens_to_pcm16(token_names: List[str], gap_ms: int = 45) -> bytes:
    """Ghép mượt các cụm giọng Piper .mp3 trong web/ai_model/tts_tokens/ thành 1 luồng PCM16 LE 16kHz duy nhất."""
    chunks: List[bytes] = []
    gap_bytes = b"\x00" * (int(ESP32_SPEAKER_SR * gap_ms / 1000) * 2)
    for name in token_names:
        safe = Path(name).name
        pcm = _decode_file_to_pcm16(TTS_TOKENS_DIR / safe)
        if pcm:
            if chunks:
                chunks.append(gap_bytes)
            chunks.append(pcm)
    return b"".join(chunks)


def _fetch_server_weather() -> Optional[Dict[str, Any]]:
    """Lấy thời tiết Open-Meteo (mặc định TP.HCM, cache 15 phút, timeout nhanh 2.5s) để loa ESP32 đọc trực tiếp."""
    now = time.time()
    cached = _esp32_weather_cache.get("data")
    if cached is not None and (now - float(_esp32_weather_cache.get("ts", 0.0))) < 900.0:
        return cached
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            "?latitude=10.8231&longitude=106.6297"
            "&current=temperature_2m,relative_humidity_2m,weather_code&timezone=auto"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "DyBeBong-Ex01/1.0"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        cur = data.get("current") or {}
        temp = int(round(float(cur.get("temperature_2m", 30))))
        hum = int(round(float(cur.get("relative_humidity_2m", 70))))
        code = int(cur.get("weather_code", 2))
        if code in (0, 1):
            desc, token = "trời nắng đẹp và quang đãng", "p_w_clear.mp3"
        elif code in (2, 3):
            desc, token = "trời nhiều mây mát mẻ", "p_w_cloudy.mp3"
        elif code in (45, 48):
            desc, token = "trời có sương mù nhẹ", "p_w_fog.mp3"
        elif (51 <= code <= 67) or (80 <= code <= 82):
            desc, token = "trời đang có mưa, nhớ mang áo mưa", "p_w_rain.mp3"
        elif code >= 95:
            desc, token = "trời có mưa dông, ra đường cẩn thận", "p_w_storm.mp3"
        else:
            desc, token = "trời nhiều mây mát mẻ", "p_w_cloudy.mp3"
        info = {"temp": max(0, min(59, temp)), "hum": hum, "desc": desc, "token": token}
        _esp32_weather_cache["ts"] = now
        _esp32_weather_cache["data"] = info
        return info
    except Exception:
        return None


def _register_speaker_clip(pcm_bytes: bytes, label: str = "") -> Tuple[str, int]:
    """Lưu tạm clip PCM16 trong RAM (tối đa 24 clip gần nhất) để ESP32-C3 tải về phát ngay."""
    clip_id = uuid.uuid4().hex[:10]
    dur_ms = max(200, int(round(len(pcm_bytes) / (ESP32_SPEAKER_SR * 2) * 1000.0)))
    with esp32_speaker_lock:
        esp32_speaker_clips[clip_id] = {
            "pcm": pcm_bytes,
            "duration_ms": dur_ms,
            "label": label,
            "ts": time.time(),
        }
        esp32_speaker_clip_order.append(clip_id)
        while len(esp32_speaker_clip_order) > 24:
            old_id = esp32_speaker_clip_order.pop(0)
            esp32_speaker_clips.pop(old_id, None)
    return clip_id, dur_ms


def _build_esp32_voice_reply(
    res: Dict[str, Any], relay_is_on: Optional[bool]
) -> Tuple[Optional[bytes], str]:
    """
    Tổng hợp luồng PCM16 16kHz tiếng Việt (giọng Dy bé bỏng Piper local) cho mọi ngữ cảnh 19 lớp
    để ESP32-C3 phát trực tiếp ra loa MAX98357A mà không cần mở trình duyệt Web!
    """
    global _esp32_food_idx, _esp32_joke_idx
    if not res.get("is_relevant", False):
        return None, ""

    intent = str(res.get("intent", "")).strip()
    now = datetime.now()

    if intent == "on":
        fname = "reply_on_already.mp3" if relay_is_on is True else "reply_on.mp3"
        if relay_is_on is True:
            res["reply_text"] = "Đèn đang sáng sẵn rồi nè, để mình gửi lại lệnh cho chắc nha!"
        else:
            res["reply_text"] = "Đợi mình bật đèn nhé!"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "off":
        fname = "reply_off_already.mp3" if relay_is_on is False else "reply_off.mp3"
        if relay_is_on is False:
            res["reply_text"] = "Đèn đang tắt sẵn rồi nè, để mình gửi lại lệnh cho chắc nha!"
        else:
            res["reply_text"] = "Đợi mình tắt đèn nhé!"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "ask_lamp":
        is_on = bool(relay_is_on)
        fname = "reply_lamp_is_on.mp3" if is_on else "reply_lamp_is_off.mp3"
        res["reply_text"] = (
            "Đèn hiện tại đang bật sáng đó bạn ơi!" if is_on else "Đèn hiện tại đang tắt đó bạn ơi!"
        )
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "ask_time":
        h, m = now.hour, now.minute
        tokens = ["p_now_is.mp3", f"num_{h}.mp3", "p_hour.mp3"]
        if m > 0:
            tokens.extend([f"num_{m}.mp3", "p_min_end.mp3"])
        else:
            tokens.append("p_min_end.mp3")
        res["reply_text"] = f"Bây giờ là {h} giờ {m:02d} phút rồi nha!"
        return _stitch_tokens_to_pcm16(tokens), "ask_time"

    if intent == "ask_date":
        js_wd = (now.weekday() + 1) % 7  # 0=Chủ Nhật .. 6=Thứ Bảy (khớp wd_0..wd_6.mp3)
        wd_names = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"]
        d, mo, y = now.day, now.month, now.year
        tokens = ["p_today_is.mp3", f"wd_{js_wd}.mp3", "p_day.mp3", f"num_{d}.mp3", "p_month.mp3", f"num_{mo}.mp3"]
        if y == 2026:
            tokens.append("p_year_2026.mp3")
        res["reply_text"] = f"Hôm nay là {wd_names[js_wd]}, ngày {d} tháng {mo} năm {y} nè!"
        return _stitch_tokens_to_pcm16(tokens), "ask_date"

    if intent == "ask_weather":
        w = _fetch_server_weather()
        if w:
            tokens = ["p_weather_is.mp3", f"num_{w['temp']}.mp3", "p_deg_c.mp3", w["token"]]
            res["reply_text"] = f"Thời tiết hiện khoảng {w['temp']}°C (độ ẩm {w['hum']}%), {w['desc']} nha!"
            return _stitch_tokens_to_pcm16(tokens), "ask_weather"
        res["reply_text"] = "Hiện tại mình chưa tải được thời tiết do chưa có mạng nha!"
        return _stitch_tokens_to_pcm16(["p_w_offline.mp3"]), "ask_weather_offline"

    if intent == "ask_food":
        idx = (_esp32_food_idx % 3) + 1
        _esp32_food_idx += 1
        fname = f"reply_food_{idx}.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "ask_joke":
        idx = (_esp32_joke_idx % 3) + 1
        _esp32_joke_idx += 1
        fname = f"reply_joke_{idx}.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "goodnight":
        fname = "reply_goodnight_lamp_on.mp3" if relay_is_on is True else "reply_goodnight.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "greet":
        hr = now.hour
        if 5 <= hr < 12:
            fname = "reply_greet_morning.mp3"
        elif 12 <= hr < 18:
            fname = "reply_greet_afternoon.mp3"
        else:
            fname = "reply_greet_evening.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "timer_on":
        fname = "reply_ask_timer_on.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "timer_off":
        fname = "reply_ask_timer_off.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    if intent == "timer_cancel":
        fname = "reply_timer_cancelled.mp3"
        res["reply_audio"] = f"./ai_model/replies/{fname}"
        return _decode_file_to_pcm16(REPLIES_DIR / fname), fname

    # Các ngữ cảnh còn lại (wake, mood, praise, scold, thanks...)
    reply_rel = str(res.get("reply_audio", "")).strip()
    target_path = REPLIES_DIR / Path(reply_rel).name if reply_rel else (REPLIES_DIR / f"reply_{intent}.mp3")
    if not target_path.exists():
        target_path = REPLIES_DIR / f"reply_{intent}.mp3"
    if target_path.exists():
        return _decode_file_to_pcm16(target_path), target_path.name
    return None, ""


def _record_echo_window(start_ts: float, end_ts: float) -> None:
    now = time.time()
    esp32_echo_windows.append([start_ts, end_ts])
    # Chỉ giữ lịch sử 30 giây gần nhất
    esp32_echo_windows[:] = [w for w in esp32_echo_windows if w[1] >= now - 30.0]


def _overlaps_echo_window(utt_start: float, utt_end: float) -> bool:
    """Kiểm tra xem đoạn thu âm của ESP32-C3 có bị trùng lúc loa Web đang phát giọng trợ lý không."""
    for w_start, w_end in esp32_echo_windows:
        if utt_start <= w_end and utt_end >= w_start:
            return True
    return False


class ChunkedWSGIRequestHandler(WSGIRequestHandler):
    """Bật HTTP/1.1 để Flask/Werkzeug giải mã trực tiếp Transfer-Encoding: chunked từ ESP32-C3."""

    protocol_version = "HTTP/1.1"


def _detect_lan_ipv4() -> str:
    """Tìm địa chỉ IPv4 LAN thực của máy tính (ưu tiên Wi-Fi 192.168.x / 10.x)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith(("192.168.", "10.", "172.")):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def _pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _udp_discovery_loop(http_port: int) -> None:
    """Lắng nghe gói UDP broadcast EX01_VOICE_DISCOVER trên LAN (port 8187) và trả lời cho ESP32-C3."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", ESP32_UDP_DISCOVERY_PORT))
        reply = f"EX01_VOICE_SERVER:{http_port}".encode("utf-8")
        print(f"  UDP Discovery   : 0.0.0.0:{ESP32_UDP_DISCOVERY_PORT} (ESP32-C3 tu dong tim IP server)", flush=True)
        while True:
            try:
                data, addr = sock.recvfrom(256)
                if data.strip().startswith(b"EX01_VOICE_DISCOVER"):
                    sock.sendto(reply, addr)
                    print(f"[ESP32 Discovery] Da tra loi {addr[0]} -> port {http_port}", flush=True)
            except Exception:
                time.sleep(0.2)
    except Exception as exc:
        print(f"[ESP32 Discovery WARN] Khong mo duoc UDP {ESP32_UDP_DISCOVERY_PORT}: {exc}", flush=True)


def _get_server_announce_payload() -> Tuple[Optional[str], str, int]:
    """Trả về payload MQTT quảng bá địa chỉ Server cho ESP32-C3 (ưu tiên HTTPS PUBLIC_URL trên Render Cloud)."""
    if PUBLIC_URL:
        return json.dumps({"url": PUBLIC_URL}), PUBLIC_URL, 443
    ip = _detect_lan_ipv4()
    if ip and not ip.startswith("127."):
        return json.dumps({"host": ip, "port": esp32_server_port}), ip, esp32_server_port
    return None, "", esp32_server_port


def _mqtt_announce_server_loop(http_port: int) -> None:
    """Quảng bá URL Cloud (Render) hoặc IP LAN của AI Server lên MQTT retained topic để ESP32-C3 tự kết nối."""
    global esp32_server_lan_ip
    while True:
        payload, target_str, _ = _get_server_announce_payload()
        if not PUBLIC_URL:
            esp32_server_lan_ip = target_str
        if payload:
            ok = _mqtt_publish_once(ESP32_TOPIC_VOICE_SERVER, payload, retain=True)
            if ok:
                print(f"[ESP32 Server Announce] MQTT {ESP32_TOPIC_VOICE_SERVER} -> {target_str}", flush=True)
        time.sleep(120.0 if PUBLIC_URL else 60.0)


@app.route("/api/voice/esp32", methods=["POST"])
def api_voice_esp32():
    """
    Nhận luồng âm thanh PCM16 LE 16kHz mono (HTTP/1.1 chunked hoặc body thường / WAV)
    từ Micro đa hướng INMP441 gắn trên ESP32-C3 -> Chặn vọng loa -> Lọc nhiễu Wiener -> Suy luận CRNN 19 lớp!
    """
    global esp32_event_seq, esp32_last_wav_bytes, esp32_last_audio_meta
    try:
        raw_bytes = request.get_data(cache=False)
        now_ts = time.time()
        if not raw_bytes or len(raw_bytes) < 640:
            return jsonify({"ok": False, "error": "Luồng âm thanh từ ESP32-C3 quá ngắn."}), 400

        device_id = request.headers.get("X-Device", "esp32c3-inmp441")
        esp_seq = request.headers.get("X-Seq", "0")
        relay_hdr = request.headers.get("X-Relay-State", "").strip().upper()
        relay_is_on: Optional[bool] = True if relay_hdr == "ON" else (False if relay_hdr == "OFF" else None)
        speaker_ready = request.headers.get("X-Speaker-Ready", "0").strip() in ("1", "true", "TRUE", "yes")
        # Ngưỡng cân bằng cho mic đa hướng INMP441 (đủ nhạy với giọng thật, vẫn loại tạp âm rời rạc)
        threshold = float(request.args.get("threshold", request.headers.get("X-Threshold", "0.58")))
        margin = float(request.args.get("margin", request.headers.get("X-Margin", "0.18")))

        is_wav = len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF"
        dur_sec = round(max(0.0, (len(raw_bytes) - (44 if is_wav else 0)) / 32000.0), 2)

        # 1. CHẶN VỌNG LOA (ACOUSTIC ECHO GATE):
        #    Nếu khoảng thu [now - dur_sec, now] trùng lúc loa Web hoặc loa ESP32 đang phát giọng Dy bé bỏng -> bỏ qua ngay!
        utt_start = now_ts - dur_sec - 0.10
        with esp32_lock:
            is_echo = _overlaps_echo_window(utt_start, now_ts)
        if is_echo:
            print(
                f"[ESP32 INMP441 #{esp_seq}] {dur_sec:.2f}s -> 🔇 Bỏ qua vọng loa (Echo Gate)",
                flush=True,
            )
            return jsonify(
                {
                    "ok": True,
                    "label": "unknown",
                    "intent": "echo_muted",
                    "is_silence": True,
                    "is_relevant": False,
                    "mqtt_command": None,
                    "confidence": 0.0,
                    "snr_db": 0.0,
                    "reply_pcm_url": "",
                    "reply_duration_ms": 0,
                    "message": "Đã chặn tiếng vọng từ loa trợ lý.",
                }
            )

        with predictor_lock:
            if is_wav:
                res = predictor.predict_bytes(raw_bytes, suffix=".wav", threshold=threshold, margin=margin)
                wav_bytes = raw_bytes
            else:
                res = predictor.predict_pcm16_bytes(raw_bytes, threshold=threshold, margin=margin)
                wav_bytes = _pcm16_to_wav_bytes(raw_bytes, sample_rate=16000)

        res["ok"] = True
        res["source"] = f"{device_id}#{esp_seq}"
        res["from_esp32"] = True
        res["duration_sec"] = dur_sec
        res["received_at"] = datetime.now().strftime("%H:%M:%S")
        res["ts"] = now_ts

        # 2. KIỂM TRA TRÙNG MỤC ĐÍCH LIÊN TIẾP (VD: "bật đèn, bật đèn..." liên tục -> GỘP LẠI, TRÁNH XỬ LÝ LẶP!)
        deduplicated = False
        repeat_count = 1
        dedup_delta = 0.0
        if res.get("is_relevant", False):
            deduplicated, repeat_count, dedup_delta = _check_esp32_intent_dedup(
                str(res.get("intent", "")), now_ts, relay_is_on
            )

        # 3. TỔNG HỢP LUỒNG GIỌNG TRẢ LỜI PCM16 16kHz CHO LOA MAX98357A TRÊN ESP32-C3
        reply_pcm_url = ""
        reply_dur_ms = 0
        reply_tag = ""
        if deduplicated:
            res["mqtt_command"] = None
            res["deduplicated"] = True
            res["repeat_count"] = repeat_count
            res["dedup_delta_sec"] = dedup_delta
            res["message"] = (
                f"Đã gộp lệnh trùng mục đích '{res.get('display_title', res.get('intent'))}' "
                f"(lần {repeat_count}, cách {dedup_delta:.1f}s) → bỏ qua để tránh xử lý lặp."
            )
        elif res.get("is_relevant", False):
            res["deduplicated"] = False
            res["repeat_count"] = 1
            try:
                pcm_bytes, reply_tag = _build_esp32_voice_reply(res, relay_is_on)
                if pcm_bytes:
                    clip_id, reply_dur_ms = _register_speaker_clip(pcm_bytes, label=reply_tag)
                    reply_pcm_url = f"/api/esp32/speaker_pcm/{clip_id}"
            except Exception as spk_exc:
                print(f"[ESP32 Speaker Prep WARN] {spk_exc}", flush=True)

            # Mở cửa sổ chặn vọng loa trên Server phủ trọn thời lượng loa ESP32 / loa Web sắp phát
            echo_span = max(2.4, (reply_dur_ms / 1000.0) + 1.6)
            with esp32_lock:
                _record_echo_window(now_ts, now_ts + echo_span)
        else:
            res["deduplicated"] = False
            res["repeat_count"] = 0

        esp32_spk_handled = bool(speaker_ready and reply_pcm_url)
        res["reply_pcm_url"] = reply_pcm_url
        res["reply_duration_ms"] = reply_dur_ms
        res["esp32_speaker_handled"] = esp32_spk_handled

        # Lưu bản ghi gần nhất để người dùng có thể nghe thử / lưu ngay vào Dataset huấn luyện
        with esp32_lock:
            esp32_event_seq += 1
            res["event_id"] = esp32_event_seq
            esp32_last_wav_bytes = wav_bytes
            esp32_last_audio_meta = {
                "event_id": esp32_event_seq,
                "device": device_id,
                "duration_sec": dur_sec,
                "snr_db": res.get("snr_db", 0.0),
                "intent": res.get("intent", ""),
                "label": res.get("label", ""),
                "confidence": res.get("confidence", 0.0),
                "received_at": res["received_at"],
            }
            if not res.get("is_silence", False):
                esp32_events.append(dict(res))
                if len(esp32_events) > 30:
                    del esp32_events[:-30]

        if deduplicated:
            print(
                f"[ESP32 DEDUP #{esp_seq}] {dur_sec:.2f}s -> 🔁 Trùng mục đích '{res.get('intent')}' "
                f"(lần {repeat_count}, cách {dedup_delta:.1f}s) -> Bỏ qua xử lý lặp!",
                flush=True,
            )
        else:
            print(
                f"[ESP32 INMP441 #{esp_seq}] {dur_sec:.2f}s | SNR={res.get('snr_db', 0)}dB | "
                f"denoise={res.get('denoised')} -> {res.get('intent')} ({res.get('confidence', 0)*100:.1f}%) "
                f"cmd={res.get('mqtt_command')} | spk={reply_tag or '-'} ({reply_dur_ms}ms)",
                flush=True,
            )

        chibi_emo = _intent_to_chibi_emotion(str(res.get("intent", "")), relay_is_on)
        res["chibi_emotion"] = chibi_emo

        # Phát sự kiện giọng nói lên MQTT để CẢ Điện thoại (Firebase) lẫn Laptop cập nhật UI tức thì!
        if not res.get("is_silence", False):
            mqtt_ev_payload = json.dumps(
                {
                    "event_id": res["event_id"],
                    "intent": res.get("intent"),
                    "label": res.get("label"),
                    "display_title": res.get("display_title", ""),
                    "emoji": res.get("emoji", ""),
                    "chibi_emotion": chibi_emo,
                    "confidence": res.get("confidence", 0.0),
                    "prob_margin": res.get("prob_margin", 0.0),
                    "mqtt_command": res.get("mqtt_command"),
                    "is_relevant": bool(res.get("is_relevant", False)),
                    "is_silence": False,
                    "deduplicated": deduplicated,
                    "repeat_count": repeat_count,
                    "dedup_delta_sec": dedup_delta,
                    "snr_db": res.get("snr_db", 0.0),
                    "denoised": bool(res.get("denoised", False)),
                    "latency_ms": res.get("latency_ms", 0.0),
                    "reply_text": res.get("reply_text", ""),
                    "reply_audio": res.get("reply_audio", ""),
                    "reply_pcm_url": reply_pcm_url,
                    "reply_duration_ms": reply_dur_ms,
                    "esp32_speaker_handled": esp32_spk_handled,
                    "duration_sec": dur_sec,
                    "from_esp32": True,
                    "ts": round(now_ts, 3),
                },
                ensure_ascii=False,
            )
            threading.Thread(
                target=_mqtt_publish_once,
                args=(ESP32_TOPIC_VOICE_EVENT, mqtt_ev_payload),
                kwargs={"retain": False},
                daemon=True,
            ).start()

        # Dự phòng: gửi kèm lệnh MQTT chạy nền (CHỈ gửi khi không bị gộp lặp)
        mqtt_cmd = None if deduplicated else res.get("mqtt_command")
        if mqtt_cmd in ("ON", "OFF"):
            threading.Thread(
                target=_mqtt_publish_once,
                args=(ESP32_TOPIC_RELAY_CMD, mqtt_cmd),
                daemon=True,
            ).start()

        # Trả JSON gọn nhẹ (~280 bytes) cho ESP32-C3 để parse siêu nhanh & KHÔNG BAO GIỜ bị cắt cụt buffer!
        return jsonify(
            {
                "ok": True,
                "intent": res.get("intent", "unknown"),
                "label": res.get("label", "unknown"),
                "confidence": res.get("confidence", 0.0),
                "snr_db": res.get("snr_db", 0.0),
                "is_relevant": bool(res.get("is_relevant", False)),
                "deduplicated": deduplicated,
                "repeat_count": repeat_count,
                "mqtt_command": mqtt_cmd,
                "reply_pcm_url": reply_pcm_url,
                "reply_duration_ms": reply_dur_ms,
            }
        )
    except Exception as exc:
        print(f"[ESP32 INMP441 ERR] {exc}", flush=True)
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/esp32/echo_mute", methods=["POST"])
def api_esp32_echo_mute():
    """Web gọi khi loa máy tính bắt đầu / kết thúc phát giọng Dy bé bỏng hoặc nhạc -> chặn 100% vọng loa vào INMP441."""
    global esp32_active_playback_idx
    body = request.get_json(silent=True) or {}
    action = str(body.get("action", "start")).lower()
    now_ts = time.time()

    with esp32_lock:
        if action == "clear":
            esp32_echo_windows.clear()
            esp32_active_playback_idx = None
        elif action == "end":
            tail_sec = max(0.3, min(float(body.get("tail_ms", 850)) / 1000.0, 3.0))
            if esp32_active_playback_idx is not None and 0 <= esp32_active_playback_idx < len(esp32_echo_windows):
                esp32_echo_windows[esp32_active_playback_idx][1] = now_ts + tail_sec
            else:
                _record_echo_window(now_ts - 0.5, now_ts + tail_sec)
            esp32_active_playback_idx = None
        else:
            # Giới hạn tối đa 12s mỗi lượt mute (nhạc dài sẽ tự gia hạn mỗi 8s) -> KHÔNG BAO GIỜ bị treo mute 10 phút!
            dur_ms = max(500, min(int(body.get("duration_ms", 3500)), 12000))
            _record_echo_window(now_ts - 0.15, now_ts + dur_ms / 1000.0 + 0.75)
            esp32_active_playback_idx = len(esp32_echo_windows) - 1

    # Đồng thời gửi lệnh MUTE xuống ESP32-C3 chạy nền để chip không tốn băng thông stream tiếng loa
    if action in ("end", "clear"):
        mqtt_payload = "MUTE:0"
    else:
        dur_ms = max(500, min(int(body.get("duration_ms", 3500)), 12000))
        mqtt_payload = f"MUTE:{dur_ms + 650}"
    threading.Thread(
        target=_mqtt_publish_once,
        args=(ESP32_TOPIC_MIC_CMD, mqtt_payload),
        daemon=True,
    ).start()
    return jsonify({"ok": True, "action": action})


@app.route("/api/esp32/events", methods=["GET"])
def api_esp32_events():
    since = int(request.args.get("since", "0"))
    with esp32_lock:
        new_events = [e for e in esp32_events if int(e.get("event_id", 0)) > since]
        latest_id = esp32_event_seq
        has_audio = esp32_last_wav_bytes is not None
        last_meta = dict(esp32_last_audio_meta)
    return jsonify(
        {
            "ok": True,
            "latest_id": latest_id,
            "events": new_events,
            "has_last_audio": has_audio,
            "last_audio": last_meta,
            "server_ip": esp32_server_lan_ip or _detect_lan_ipv4(),
            "server_port": esp32_server_port,
        }
    )


@app.route("/api/esp32/last_audio", methods=["GET"])
def api_esp32_last_audio():
    with esp32_lock:
        data = esp32_last_wav_bytes
    if not data:
        return jsonify({"ok": False, "error": "Chưa có đoạn âm thanh nào từ ESP32-C3 INMP441."}), 404
    return Response(data, mimetype="audio/wav", headers={"Cache-Control": "no-store"})


@app.route("/api/esp32/save_last_to_dataset", methods=["POST"])
def api_esp32_save_last_to_dataset():
    """Lưu đoạn vừa thu từ mic đa hướng INMP441 trực tiếp thành file .mp3 vào dataset để Fine-tune!"""
    body = request.get_json(silent=True) or {}
    label = str(body.get("label", "")).strip()
    region = str(body.get("region", "")).strip().lower()
    if label not in CLASSES:
        return jsonify({"ok": False, "error": f"Nhãn không hợp lệ ({label})."}), 400
    if region not in ("bac", "trung", "nam"):
        region = ""

    with esp32_lock:
        wav_data = esp32_last_wav_bytes
    if not wav_data:
        return jsonify({"ok": False, "error": "Chưa có đoạn âm thanh nào từ ESP32-C3 để lưu."}), 404

    ts = int(time.time() * 1000) % 1000000
    reg_tag = f"{region}_" if region else ""
    out_name = f"rec_inmp441_{reg_tag}{label}_{ts}.mp3"
    out_path = DATASET_DIR / label / out_name
    convert_bytes_to_mp3(wav_data, suffix=".wav", out_mp3_path=out_path)
    return jsonify(
        {
            "ok": True,
            "filename": out_name,
            "label": label,
            "url": f"/api/dataset/audio/{label}/{out_name}",
            "stats": _get_dataset_stats(),
        }
    )


@app.route("/api/esp32/mic_cmd", methods=["POST"])
def api_esp32_mic_cmd():
    """Gửi lệnh cấu hình mic INMP441 xuống ESP32-C3 qua MQTT (ENABLE/DISABLE/SENS:*/SYNC_SERVER)."""
    body = request.get_json(silent=True) or {}
    cmd = str(body.get("cmd", "")).strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Thiếu tham số cmd."}), 400

    if cmd.upper() == "SYNC_SERVER":
        payload, target_str, target_port = _get_server_announce_payload()
        ok = bool(payload and _mqtt_publish_once(ESP32_TOPIC_VOICE_SERVER, payload, retain=True))
        return jsonify({"ok": ok, "server_url": PUBLIC_URL, "server_ip": target_str, "server_port": target_port})

    if cmd.upper() in ("ENABLE", "ON", "1", "MUTE:0"):
        with esp32_lock:
            esp32_echo_windows.clear()
        _mqtt_publish_once(ESP32_TOPIC_MIC_CMD, "MUTE:0", retain=False)

    ok = _mqtt_publish_once(ESP32_TOPIC_MIC_CMD, cmd, retain=False)
    return jsonify({"ok": ok, "cmd": cmd})


@app.route("/api/esp32/speaker_pcm/<clip_id>", methods=["GET"])
def api_esp32_speaker_pcm(clip_id: str):
    """Stream luồng PCM16 LE 16kHz mono trực tiếp xuống mạch loa MAX98357A trên ESP32-C3."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    pcm_bytes = b""
    dur_ms = 0

    if safe_id == "test":
        target = REPLIES_DIR / "reply_greet.mp3"
        if not target.exists():
            target = REPLIES_DIR / "reply_wake.mp3"
        pcm_bytes = _decode_file_to_pcm16(target)
        dur_ms = max(200, int(round(len(pcm_bytes) / (ESP32_SPEAKER_SR * 2) * 1000.0)))
    elif safe_id.startswith("reply_"):
        target = REPLIES_DIR / f"{safe_id}.mp3"
        pcm_bytes = _decode_file_to_pcm16(target)
        dur_ms = max(200, int(round(len(pcm_bytes) / (ESP32_SPEAKER_SR * 2) * 1000.0)))
    else:
        with esp32_speaker_lock:
            entry = esp32_speaker_clips.get(safe_id)
        if entry:
            pcm_bytes = entry["pcm"]
            dur_ms = int(entry.get("duration_ms", 0))

    if not pcm_bytes:
        return jsonify({"ok": False, "error": f"Không tìm thấy clip âm thanh '{safe_id}'."}), 404

    now_ts = time.time()
    with esp32_lock:
        _record_echo_window(now_ts, now_ts + (dur_ms / 1000.0) + 1.4)

    return Response(
        pcm_bytes,
        mimetype="application/octet-stream",
        headers={
            "Content-Length": str(len(pcm_bytes)),
            "X-Sample-Rate": str(ESP32_SPEAKER_SR),
            "X-Duration-Ms": str(dur_ms),
            "Cache-Control": "no-store",
        },
    )


@app.route("/api/esp32/speaker_cmd", methods=["POST"])
def api_esp32_speaker_cmd():
    """Gửi lệnh điều khiển loa MAX98357A trên ESP32-C3 qua MQTT (ENABLE/DISABLE/VOL:xx/STOP/TEST/PLAY:...)."""
    body = request.get_json(silent=True) or {}
    cmd = str(body.get("cmd", "")).strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Thiếu tham số cmd."}), 400

    upper = cmd.upper()
    if upper == "TEST":
        cmd = "PLAY:/api/esp32/speaker_pcm/test"
        now_ts = time.time()
        with esp32_lock:
            _record_echo_window(now_ts, now_ts + 5.0)
    elif upper.startswith("PLAY:"):
        now_ts = time.time()
        with esp32_lock:
            _record_echo_window(now_ts, now_ts + 5.5)

    ok = _mqtt_publish_once(ESP32_TOPIC_SPEAKER_CMD, cmd, retain=False)
    return jsonify({"ok": ok, "cmd": cmd})


# =============================================================================
# MAN HINH IPS 1.3" 240x240 ST7789 — CHIBI AI & TAI ANH TUY CHINH LEN ESP32-C3
# =============================================================================
def _convert_image_to_st7789_jpeg(raw_bytes: bytes, fit_mode: str = "cover") -> bytes:
    """Chuyen bat ky anh nao (JPG/PNG/WEBP/BMP/GIF) sang 240x240 Baseline DCT 4:2:0 JPEG chuan ROM TJpgDec."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    im = Image.open(io.BytesIO(raw_bytes))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        bg = Image.new("RGB", im.size, (15, 23, 42))
        rgba = im.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")

    if fit_mode == "contain":
        im = ImageOps.pad(im, (240, 240), method=Image.Resampling.LANCZOS, color=(15, 23, 42))
    else:
        im = ImageOps.fit(im, (240, 240), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))

    im = im.filter(ImageFilter.UnsharpMask(radius=0.8, percent=65, threshold=2))
    im = ImageEnhance.Color(im).enhance(1.05)

    out = io.BytesIO()
    im.save(out, format="JPEG", quality=85, subsampling=2, optimize=True, progressive=False)
    return out.getvalue()


def _list_custom_display_images() -> List[Dict[str, Any]]:
    CUSTOM_DISPLAY_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [p for p in CUSTOM_DISPLAY_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: List[Dict[str, Any]] = []
    for p in files[:16]:
        items.append(
            {
                "id": p.stem,
                "filename": p.name,
                "url": f"/api/esp32/display/custom/{p.name}",
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "mtime": int(p.stat().st_mtime),
            }
        )
    return items


@app.route("/api/esp32/display/list", methods=["GET"])
def api_esp32_display_list():
    return jsonify(
        {
            "ok": True,
            "emotions": CHIBI_EMOTIONS,
            "intent_map": INTENT_TO_CHIBI_EMOTION,
            "custom_images": _list_custom_display_images(),
            "server_ip": esp32_server_lan_ip or _detect_lan_ipv4(),
            "server_port": esp32_server_port,
        }
    )


@app.route("/api/esp32/display/upload", methods=["POST"])
def api_esp32_display_upload():
    """Nhan anh tu Web UI -> resize/crop 240x240 Baseline JPEG -> luu & day len man hinh IPS ST7789!"""
    f = request.files.get("file") or request.files.get("image")
    if f is None:
        return jsonify({"ok": False, "error": "Chưa chọn file ảnh để tải lên."}), 400
    raw = f.read()
    if not raw or len(raw) < 64:
        return jsonify({"ok": False, "error": "File ảnh không hợp lệ hoặc rỗng."}), 400

    fit_mode = str(request.form.get("fit", "cover")).strip().lower()
    if fit_mode not in ("cover", "contain"):
        fit_mode = "cover"
    pin_mode = str(request.form.get("pin", "1")).strip().lower() not in ("0", "false", "no")
    auto_push = str(request.form.get("push", "1")).strip().lower() not in ("0", "false", "no")

    try:
        jpg_bytes = _convert_image_to_st7789_jpeg(raw, fit_mode=fit_mode)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Không thể xử lý ảnh: {exc}"}), 400

    CUSTOM_DISPLAY_DIR.mkdir(parents=True, exist_ok=True)
    img_id = f"img_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    fname = f"{img_id}.jpg"
    out_path = CUSTOM_DISPLAY_DIR / fname
    out_path.write_bytes(jpg_bytes)

    # Giu toi da 20 anh tuy chinh gan nhat de o cung luon gon gang
    all_imgs = sorted(
        [p for p in CUSTOM_DISPLAY_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_p in all_imgs[20:]:
        try:
            old_p.unlink()
        except Exception:
            pass

    rel_url = f"/api/esp32/display/custom/{fname}"
    pushed = False
    if auto_push:
        srv_payload, _, _ = _get_server_announce_payload()
        if srv_payload:
            _mqtt_publish_once(ESP32_TOPIC_VOICE_SERVER, srv_payload, retain=True)
        cmd = f"URL:{rel_url}" if pin_mode else f"URL_TEMP:{rel_url}"
        pushed = _mqtt_publish_once(ESP32_TOPIC_DISPLAY_CMD, cmd, retain=False)

    return jsonify(
        {
            "ok": True,
            "id": img_id,
            "filename": fname,
            "url": rel_url,
            "size_kb": round(len(jpg_bytes) / 1024.0, 1),
            "pushed": pushed,
            "custom_images": _list_custom_display_images(),
        }
    )


@app.route("/api/esp32/display/custom/<path:img_name>", methods=["GET"])
def api_esp32_display_custom_get(img_name: str):
    safe = Path(img_name).name
    if not safe.lower().endswith(".jpg"):
        safe = f"{safe}.jpg"
    target = CUSTOM_DISPLAY_DIR / safe
    if not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": f"Không tìm thấy ảnh '{safe}'."}), 404
    data = target.read_bytes()
    return Response(
        data,
        mimetype="image/jpeg",
        headers={
            "Content-Length": str(len(data)),
            "Cache-Control": "no-store",
        },
    )


@app.route("/api/esp32/display/custom/<path:img_name>", methods=["DELETE"])
def api_esp32_display_custom_delete(img_name: str):
    safe = Path(img_name).name
    if not safe.lower().endswith(".jpg"):
        safe = f"{safe}.jpg"
    target = CUSTOM_DISPLAY_DIR / safe
    if target.exists() and target.is_file():
        target.unlink()
    return jsonify({"ok": True, "custom_images": _list_custom_display_images()})


@app.route("/api/esp32/display/cmd", methods=["POST"])
def api_esp32_display_cmd():
    """Gui lenh dieu khien man hinh IPS 240x240 ST7789 qua MQTT (EMOTION/INTENT/URL/AUTO/ROT/INVERT/ON/OFF)."""
    body = request.get_json(silent=True) or {}
    cmd = str(body.get("cmd", "")).strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Thiếu tham số cmd."}), 400
    if cmd.upper().startswith(("URL:", "URL_TEMP:")):
        srv_payload, _, _ = _get_server_announce_payload()
        if srv_payload:
            _mqtt_publish_once(ESP32_TOPIC_VOICE_SERVER, srv_payload, retain=True)
    ok = _mqtt_publish_once(ESP32_TOPIC_DISPLAY_CMD, cmd, retain=False)
    return jsonify({"ok": ok, "cmd": cmd})


_bg_services_started = False
_bg_services_lock = threading.Lock()


def _start_background_services(port: int, enable_udp: bool = True) -> None:
    global _bg_services_started, esp32_server_port, esp32_server_lan_ip
    with _bg_services_lock:
        if _bg_services_started:
            return
        _bg_services_started = True
        esp32_server_port = port
        esp32_server_lan_ip = PUBLIC_URL or _detect_lan_ipv4()
        threading.Thread(target=_timer_scheduler_loop, daemon=True).start()
        if enable_udp and not CLOUD_MODE:
            threading.Thread(target=_udp_discovery_loop, args=(port,), daemon=True).start()
        if (not CLOUD_MODE) or os.environ.get("EX01_ANNOUNCE_CLOUD_MQTT", "1").strip().lower() in ("1", "true", "yes"):
            threading.Thread(target=_mqtt_announce_server_loop, args=(port,), daemon=True).start()
        threading.Thread(target=_prewarm_speaker_cache, daemon=True).start()


def _prewarm_speaker_cache() -> None:
    """Giải mã sẵn các câu trả lời thường dùng nhất sang PCM16 16kHz để loa ESP32 phản hồi tức thì."""
    common = [
        "reply_on.mp3",
        "reply_off.mp3",
        "reply_on_already.mp3",
        "reply_off_already.mp3",
        "reply_wake.mp3",
        "reply_greet.mp3",
        "reply_lamp_is_on.mp3",
        "reply_lamp_is_off.mp3",
    ]
    for name in common:
        p = REPLIES_DIR / name
        if p.exists():
            try:
                _decode_file_to_pcm16(p)
            except Exception:
                pass


# Khi chạy trên Render.com qua Gunicorn (import server:app), tự khởi động scheduler + cache + MQTT announce!
if CLOUD_MODE or os.environ.get("RENDER", "").strip().lower() in ("1", "true", "yes"):
    _start_background_services(int(os.environ.get("PORT", os.environ.get("EX01_PORT", "8186"))), enable_udp=False)


def main() -> None:
    port = int(os.environ.get("PORT", os.environ.get("EX01_PORT", "8186")))
    stats = _get_dataset_stats()
    _start_background_services(port, enable_udp=not CLOUD_MODE)
    print("========================================================================")
    print(f"  DY BE BONG SERVER ({'CLOUD ONNX' if CLOUD_MODE else 'LOCAL'}) — ESP32-C3 MQTT + MIC + LOA + LCD ST7789")
    print("========================================================================")
    print(f"  Tro ly chinh    : {PUBLIC_URL or f'http://localhost:{port}'}")
    print(f"  LAN / Cloud     : {PUBLIC_URL or f'http://{esp32_server_lan_ip}:{port}'}")
    print(f"  ESP32 Mic API   : POST {PUBLIC_URL or f'http://{esp32_server_lan_ip}:{port}'}/api/voice/esp32")
    print(f"  ESP32 Loa API   : GET  {PUBLIC_URL or f'http://{esp32_server_lan_ip}:{port}'}/api/esp32/speaker_pcm/<id>")
    print(f"  ESP32 LCD API   : POST {PUBLIC_URL or f'http://{esp32_server_lan_ip}:{port}'}/api/esp32/display/upload")
    print(f"  Studio Train AI : http://localhost:{port}/train.html")
    print(f"  Model Engine    : {predictor.engine} ({predictor.device}) | Loaded: {predictor.loaded}")
    print(f"  Dataset (.mp3)  : {stats['counts']} | 3 mien: {stats['region_counts']}")
    print("========================================================================")
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        threaded=True,
        request_handler=ChunkedWSGIRequestHandler,
    )


if __name__ == "__main__":
    main()
