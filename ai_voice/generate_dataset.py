"""
Tạo bộ dữ liệu file .mp3 giọng Tiếng Việt ĐỦ 3 MIỀN (BẮC – TRUNG – NAM), đa dạng từ đồng nghĩa
và ngữ cảnh sinh hoạt, chạy 100% LOCAL OFFLINE (KHÔNG dùng bất kỳ API bên ngoài nào!):
  - TTS 100% Local bằng Piper Neural TTS ONNX + bộ phiên âm 3 vùng miền tích hợp:
      * Miền Bắc   (espeak 'vi')             : Ban Mai (Nữ), Minh Quang (Nam)
      * Miền Trung (espeak 'vi-VN-x-central'): Mỹ Tâm (Nữ), Chiếu Thành (Nam)
      * Miền Nam   (espeak 'vi-VN-x-south')  : Phương Trang (Nữ), Trấn Thành (Nam)
  - Mã hóa .mp3 100% Local bằng FFmpeg đi kèm (imageio-ffmpeg).
  - Nhiễu nền 100% Local bằng NumPy + FFmpeg.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from audio_features import get_ffmpeg_exe
from synonyms import CLASSES, CONTEXT_PHRASES

DATASET_DIR = CURRENT_DIR / "dataset"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
PIPER_MODELS_DIR = CURRENT_DIR / "tts_models" / "piper"

# 6 mô hình Piper ONNX chạy hoàn toàn local (Nam + Nữ cho đủ 3 miền Bắc – Trung – Nam)
PIPER_REGIONAL_VOICES: List[Dict[str, Any]] = [
    {
        "id": "bac_banmai",
        "region": "bac",
        "gender": "female",
        "display": "Ban Mai (Nữ Miền Bắc)",
        "onnx": "banmai.onnx",
        "espeak_dialect": "vi",
        "length_scale": 1.00,
    },
    {
        "id": "bac_minhquang",
        "region": "bac",
        "gender": "male",
        "display": "Minh Quang (Nam Miền Bắc)",
        "onnx": "minhquang.onnx",
        "espeak_dialect": "vi",
        "length_scale": 1.02,
    },
    {
        "id": "trung_mytam",
        "region": "trung",
        "gender": "female",
        "display": "Mỹ Tâm (Nữ Miền Trung)",
        "onnx": "mytam2.onnx",
        "espeak_dialect": "vi-VN-x-central",
        "length_scale": 1.00,
    },
    {
        "id": "trung_chieuthanh",
        "region": "trung",
        "gender": "male",
        "display": "Chiếu Thành (Nam Miền Trung)",
        "onnx": "chieuthanh.onnx",
        "espeak_dialect": "vi-VN-x-central",
        "length_scale": 1.04,
    },
    {
        "id": "nam_phuongtrang",
        "region": "nam",
        "gender": "female",
        "display": "Phương Trang (Nữ Miền Nam)",
        "onnx": "phuongtrang.onnx",
        "espeak_dialect": "vi-VN-x-south",
        "length_scale": 0.98,
    },
    {
        "id": "nam_tranthanh",
        "region": "nam",
        "gender": "male",
        "display": "Trấn Thành (Nam Miền Nam)",
        "onnx": "tranthanh3870.onnx",
        "espeak_dialect": "vi-VN-x-south",
        "length_scale": 0.96,
    },
]


def slugify_vi(text: str) -> str:
    """Chuyển chuỗi tiếng Việt thành tên file ASCII sạch sẽ."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    ascii_str = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_str.lower()).strip("_")
    return ascii_str[:46] or "clip"


def detect_piper_python() -> Optional[List[str]]:
    """Tìm Python đã cài piper-tts local (ưu tiên py -3.12)."""
    for cmd in [["py", "-3.12"], ["py", "-3.10"], [sys.executable]]:
        try:
            res = subprocess.run(
                cmd + ["-c", "import piper_tts; print('PIPER_OK')"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res.returncode == 0 and "PIPER_OK" in res.stdout:
                return cmd
        except Exception:
            continue
    return None


def synthesize_piper_batch(
    piper_python_cmd: List[str],
    jobs: List[Dict[str, Any]],
) -> Tuple[int, int]:
    """
    Tổng hợp âm thanh 100% LOCAL OFFLINE bằng Piper Neural ONNX + FFmpeg (không gọi bất kỳ API ngoài nào).
    """
    if not jobs:
        return 0, 0

    ffmpeg_exe = get_ffmpeg_exe()
    payload = {
        "models_dir": str(PIPER_MODELS_DIR),
        "ffmpeg_exe": ffmpeg_exe,
        "jobs": jobs,
    }

    helper_script = r"""
import json, os, subprocess, sys, tempfile, wave
from collections import defaultdict
from pathlib import Path
from piper_tts import PiperVoice, SynthesisConfig

data = json.loads(sys.stdin.read())
models_dir = Path(data["models_dir"])
ffmpeg_exe = data["ffmpeg_exe"]
jobs = data["jobs"]

base_cfg_path = models_dir / "config.json"
base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))

grouped = defaultdict(list)
for j in jobs:
    grouped[(j["onnx"], j["espeak_dialect"])].append(j)

ok = 0
fail = 0

for (onnx_name, dialect), grp in grouped.items():
    onnx_path = models_dir / onnx_name
    if not onnx_path.exists():
        fail += len(grp)
        continue

    cfg = dict(base_cfg)
    cfg["espeak"] = {"voice": dialect}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as cf:
        json.dump(cfg, cf, ensure_ascii=False)
        tmp_cfg_path = Path(cf.name)

    try:
        voice = PiperVoice.load(str(onnx_path), config_path=str(tmp_cfg_path))
        print(f"[Piper Local] Loaded {onnx_name} (dialect={dialect}) -> {len(grp)} clips", file=sys.stderr, flush=True)
        for j in grp:
            out_mp3 = Path(j["out_path"])
            out_mp3.parent.mkdir(parents=True, exist_ok=True)
            syn_cfg = SynthesisConfig(
                length_scale=float(j.get("length_scale", 1.0)),
                noise_scale=0.667,
                noise_w_scale=0.80,
            )
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
                tmp_wav = Path(wf.name)
            try:
                with wave.open(str(tmp_wav), "wb") as wobj:
                    voice.synthesize_wav(j["text"], wobj, syn_config=syn_cfg)
                ff_cmd = [ffmpeg_exe, "-y", "-nostdin", "-v", "error", "-i", str(tmp_wav)]
                if j.get("af"):
                    ff_cmd += ["-af", str(j["af"])]
                ff_cmd += [
                    "-ac", "1",
                    "-ar", str(j.get("out_sr", 16000)),
                    "-b:a", str(j.get("bitrate", "64k")),
                    str(out_mp3),
                ]
                res = subprocess.run(
                    ff_cmd,
                    capture_output=True,
                    timeout=30,
                )
                if res.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 512:
                    ok += 1
                else:
                    fail += 1
            except Exception as exc:
                print(f"[Piper Local ERR] {out_mp3.name}: {exc}", file=sys.stderr, flush=True)
                fail += 1
            finally:
                if tmp_wav.exists():
                    try:
                        tmp_wav.unlink()
                    except OSError:
                        pass
    finally:
        if tmp_cfg_path.exists():
            try:
                tmp_cfg_path.unlink()
            except OSError:
                pass

print(json.dumps({"ok": ok, "fail": fail}))
"""
    res = subprocess.run(
        piper_python_cmd + ["-c", helper_script],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    if res.stderr:
        for line in res.stderr.strip().splitlines():
            print(" ", line, flush=True)
    if res.returncode != 0:
        print(f"[WARN] Piper local batch exited with code {res.returncode}")
        return 0, len(jobs)
    try:
        parsed = json.loads(res.stdout.strip().splitlines()[-1])
        return int(parsed.get("ok", 0)), int(parsed.get("fail", 0))
    except Exception:
        return 0, len(jobs)


def synthesize_single_phrase_mp3s(
    text: str,
    label: str,
    voice_mode: str = "all",
    prefix: str = "custom",
) -> List[Dict[str, str]]:
    """
    Sinh file .mp3 cho câu tiếng Việt mới 100% LOCAL OFFLINE bằng Piper ONNX (không gọi API ngoài).
    voice_mode: 'all' (đủ 3 miền Bắc+Trung+Nam) | 'bac' | 'trung' | 'nam'
    """
    if label not in CLASSES:
        raise ValueError(f"Nhan khong hop le: {label}")

    piper_py = detect_piper_python()
    available_voices = [
        v for v in PIPER_REGIONAL_VOICES if (PIPER_MODELS_DIR / v["onnx"]).exists()
    ]
    if not piper_py or not available_voices:
        raise RuntimeError(
            "Chưa tìm thấy Piper TTS local hoặc file .onnx trong ai_voice/tts_models/piper/."
        )

    target_dir = DATASET_DIR / label
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_vi(text)

    if voice_mode in ("bac", "trung", "nam"):
        chosen = [v for v in available_voices if v["region"] == voice_mode]
    else:
        chosen = available_voices

    jobs: List[Dict[str, Any]] = []
    for v in chosen:
        fname = f"{prefix}_{v['region']}_{slug}_{v['id']}.mp3"
        out_path = target_dir / fname
        jobs.append(
            {
                "text": text,
                "onnx": v["onnx"],
                "espeak_dialect": v["espeak_dialect"],
                "length_scale": v["length_scale"],
                "out_path": str(out_path),
                "filename": fname,
                "region": v["region"],
                "speaker": v["id"],
            }
        )

    synthesize_piper_batch(piper_py, jobs)
    created: List[Dict[str, str]] = []
    for j in jobs:
        p = Path(j["out_path"])
        if p.exists() and p.stat().st_size > 512:
            created.append(
                {
                    "filename": j["filename"],
                    "label": label,
                    "text": text,
                    "region": j["region"],
                    "speaker": j["speaker"],
                }
            )
    return created


def generate_ambient_noise_mp3s(target_dir: Path, count: int = 16) -> List[Dict[str, str]]:
    """Tạo 100% local các file .mp3 tiếng ồn nền (nhiễu trắng, quạt/hồng, ù 50Hz, tạp âm) cho lớp unknown."""
    ffmpeg = get_ffmpeg_exe()
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    sr = 16000
    created: List[Dict[str, str]] = []

    for i in range(count):
        fname = f"ambient_noise_{i+1:02d}.mp3"
        out_path = target_dir / fname
        if out_path.exists() and out_path.stat().st_size > 512:
            created.append(
                {
                    "filename": fname,
                    "label": "unknown",
                    "text": "[nhiễu nền / tạp âm]",
                    "region": "other",
                    "context": "Nhiễu nền",
                    "speaker": "local_noise",
                }
            )
            continue

        dur = float(rng.uniform(1.5, 3.0))
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr

        kind = i % 4
        if kind == 0:
            sig = rng.normal(0.0, 0.04, size=n).astype(np.float32)
        elif kind == 1:
            white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            kernel = np.ones(15, dtype=np.float32) / 15.0
            sig = np.convolve(white, kernel, mode="same") * 0.14
        elif kind == 2:
            sig = (
                0.03 * np.sin(2 * np.pi * 50.0 * t)
                + 0.015 * np.sin(2 * np.pi * 100.0 * t)
                + rng.normal(0.0, 0.02, size=n)
            ).astype(np.float32)
        else:
            sig = rng.normal(0.0, 0.015, size=n).astype(np.float32)
            for _ in range(int(rng.integers(1, 4))):
                pos = int(rng.integers(sr // 5, max(sr // 5 + 1, n - sr // 5)))
                burst_len = min(900, n - pos)
                sig[pos : pos + burst_len] += (
                    rng.normal(0.0, 0.28, size=burst_len) * np.hanning(burst_len)
                ).astype(np.float32)

        sig = np.clip(sig, -0.95, 0.95).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tf:
            tf.write(sig.tobytes())
            tmp_path = tf.name
        try:
            subprocess.run(
                [
                    ffmpeg, "-y", "-nostdin", "-v", "error",
                    "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", tmp_path,
                    "-b:a", "64k", str(out_path),
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
            created.append(
                {
                    "filename": fname,
                    "label": "unknown",
                    "text": "[nhiễu nền / tạp âm]",
                    "region": "other",
                    "context": "Nhiễu nền",
                    "speaker": "local_noise",
                }
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return created


def generate_full_dataset(force: bool = False) -> Dict[str, Any]:
    """
    Sinh toàn bộ bộ dữ liệu .mp3 tiếng Việt 3 MIỀN BẮC – TRUNG – NAM + đa ngữ cảnh
    100% LOCAL OFFLINE (chỉ dùng Piper Neural ONNX + NumPy + FFmpeg cục bộ).
    """
    for label in CLASSES:
        (DATASET_DIR / label).mkdir(parents=True, exist_ok=True)

    piper_py = detect_piper_python()
    available_voices = [
        v for v in PIPER_REGIONAL_VOICES if (PIPER_MODELS_DIR / v["onnx"]).exists()
    ]
    print(f"[Dataset Local] Piper Python : {piper_py}")
    print(f"[Dataset Local] Giong 3 mien : {[v['id'] for v in available_voices]} ({len(available_voices)} giong)")

    if not piper_py or not available_voices:
        raise RuntimeError("Thieu piper-tts hoac file ONNX trong ai_voice/tts_models/piper/!")

    jobs: List[Dict[str, Any]] = []
    manifest_map: Dict[str, Dict[str, Any]] = {}
    expected_v2_by_label: Dict[str, set] = {c: set() for c in CLASSES}

    for label, ctx_groups in CONTEXT_PHRASES.items():
        label_dir = DATASET_DIR / label
        phrase_idx = 0
        for ctx_name, phrases in ctx_groups.items():
            for phrase in phrases:
                phrase_idx += 1
                slug = slugify_vi(phrase)
                for v in available_voices:
                    fname = f"v2_{v['region']}_{phrase_idx:02d}_{slug}_{v['id']}.mp3"
                    expected_v2_by_label[label].add(fname)
                    out_path = label_dir / fname
                    manifest_map[f"{label}/{fname}"] = {
                        "filename": fname,
                        "label": label,
                        "text": phrase,
                        "region": v["region"],
                        "context": ctx_name,
                        "speaker": v["id"],
                        "speaker_display": v["display"],
                    }
                    if force or not (out_path.exists() and out_path.stat().st_size > 512):
                        jobs.append(
                            {
                                "text": phrase,
                                "onnx": v["onnx"],
                                "espeak_dialect": v["espeak_dialect"],
                                "length_scale": v["length_scale"],
                                "out_path": str(out_path),
                            }
                        )

    # Dọn các file v2_* cũ đã chuyển lớp để tránh xung đột nhãn (giữ nguyên 100% rec_*, user_*, custom_*, ambient_noise_*)
    removed_stale = 0
    for label in CLASSES:
        folder = DATASET_DIR / label
        if not folder.exists():
            continue
        expected_set = expected_v2_by_label[label]
        for p in list(folder.iterdir()):
            if p.is_file() and p.name.startswith("v2_") and p.name not in expected_set:
                p.unlink()
                removed_stale += 1
    if removed_stale:
        print(f"[Dataset Local] Da don {removed_stale} file v2_* cu/chuyen lop (giu nguyen 100% file tu thu rec_*).", flush=True)

    if jobs:
        print(f"[Dataset Local] Dang sinh {len(jobs)} file .mp3 3 mien bang Piper ONNX offline...", flush=True)
        ok, fail = synthesize_piper_batch(piper_py, jobs)
        print(f"[Dataset Local] Piper hoan tat: {ok} thanh cong, {fail} loi.", flush=True)
    else:
        print("[Dataset Local] Tat ca 672 file .mp3 3 mien Piper local da co san!", flush=True)

    for entry in generate_ambient_noise_mp3s(DATASET_DIR / "unknown", count=16):
        manifest_map[f"{entry['label']}/{entry['filename']}"] = entry

    valid_manifest: List[Dict[str, Any]] = []
    counts_class = {c: 0 for c in CLASSES}
    counts_region = {"bac": 0, "trung": 0, "nam": 0, "other": 0}

    for label in CLASSES:
        folder = DATASET_DIR / label
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".mp3" or p.stat().st_size <= 256:
                continue
            key = f"{label}/{p.name}"
            meta = manifest_map.get(key)
            if not meta:
                region = "other"
                if "_bac_" in p.name:
                    region = "bac"
                elif "_trung_" in p.name:
                    region = "trung"
                elif "_nam_" in p.name:
                    region = "nam"
                meta = {
                    "filename": p.name,
                    "label": label,
                    "text": "",
                    "region": region,
                    "context": "Tự thu / Bổ sung",
                    "speaker": "user" if p.name.startswith(("rec_", "user_")) else "local",
                }
            valid_manifest.append(meta)
            counts_class[label] += 1
            r_key = meta.get("region", "other")
            counts_region[r_key] = counts_region.get(r_key, 0) + 1

    MANIFEST_PATH.write_text(json.dumps(valid_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "counts_class": counts_class,
        "counts_region": counts_region,
        "total": sum(counts_class.values()),
    }
    print(f"[Dataset Local] TONG KET (100% LOCAL, ZERO API): {summary}", flush=True)
    return summary


def generate_assistant_reply_mp3s(force: bool = False) -> Dict[str, str]:
    """
    Sinh toàn bộ file .mp3 phản hồi giọng nói + cụm ghép giờ/ngày/thời tiết của trợ lý 'Dy bé bỏng'
    100% LOCAL bằng Piper Neural ONNX (giọng Nữ Miền Nam Phương Trang, tăng âm lượng to rõ).
    """
    replies_dir = CURRENT_DIR.parent / "web" / "ai_model" / "replies"
    tokens_dir = CURRENT_DIR.parent / "web" / "ai_model" / "tts_tokens"
    replies_dir.mkdir(parents=True, exist_ok=True)
    tokens_dir.mkdir(parents=True, exist_ok=True)

    piper_py = detect_piper_python()
    if not piper_py:
        raise RuntimeError("Không tìm thấy Piper TTS local để sinh giọng phản hồi Dy bé bỏng.")

    voice = next((v for v in PIPER_REGIONAL_VOICES if v["id"] == "nam_phuongtrang"), PIPER_REGIONAL_VOICES[0])
    loud_af = "highpass=f=80,dynaudnorm=f=120:g=11:p=0.95:m=12,volume=2.2,alimiter=limit=0.96"
    token_af = "silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_duration=0.08:stop_threshold=-40dB,highpass=f=80,dynaudnorm=f=120:g=11:p=0.95:m=12,volume=2.2,alimiter=limit=0.96"

    reply_specs = {
        "wake": ("reply_wake.mp3", "Bạn gọi tui có gì hong dạ?"),
        "on": ("reply_on.mp3", "Đợi mình bật đèn nhé!"),
        "on_already": ("reply_on_already.mp3", "Đèn đang sáng sẵn rồi nè, để mình gửi lại lệnh cho chắc nha!"),
        "off": ("reply_off.mp3", "Đợi mình tắt đèn nhé!"),
        "off_already": ("reply_off_already.mp3", "Đèn đang tắt sẵn rồi nè, để mình gửi lại cho chắc nha!"),
        "lamp_is_on": ("reply_lamp_is_on.mp3", "Đèn hiện tại đang bật sáng đó bạn ơi!"),
        "lamp_is_off": ("reply_lamp_is_off.mp3", "Đèn hiện tại đang tắt đó bạn ơi!"),
        "scold": ("reply_scold.mp3", "Ơ kìa, đừng chửi tui mà, tui buồn á nha!"),
        "praise": ("reply_praise.mp3", "Hihi, khen làm tui ngại quá trời luôn á, cảm ơn bạn nha!"),
        "thanks": ("reply_thanks.mp3", "Hông có chi đâu nè, cần gì cứ nói với Di bé bỏng tiếp nha!"),
        "greet": ("reply_greet.mp3", "Chào bạn nha! Tui là Di bé bỏng nè, bạn cần tui giúp gì hong?"),
        "greet_morning": ("reply_greet_morning.mp3", "Chào buổi sáng tốt lành nha! Tui là Di bé bỏng, chúc bạn một ngày thật vui vẻ nè!"),
        "greet_afternoon": ("reply_greet_afternoon.mp3", "Chào buổi chiều năng lượng nha! Di bé bỏng đang ở đây nghe bạn nè!"),
        "greet_evening": ("reply_greet_evening.mp3", "Chào buổi tối ấm áp nha! Bạn cần Di bé bỏng bật đèn hay trò chuyện gì hong?"),
        "mood": ("reply_mood.mp3", "Thương bạn quá à, nghỉ ngơi xíu uống ngụm nước đi nha, có Di bé bỏng ở đây với bạn nè!"),
        "goodnight": ("reply_goodnight.mp3", "Chúc bạn ngủ ngon mơ thật đẹp nha! Hẹn gặp lại bạn ngày mai nhé!"),
        "goodnight_lamp_on": ("reply_goodnight_lamp_on.mp3", "Chúc bạn ngủ ngon mơ thật đẹp nha! Đèn vẫn đang sáng đó, nhớ kêu mình tắt đèn giùm nha!"),
        "food_1": ("reply_food_1.mp3", "Hôm nay ăn cơm tấm sườn bì chả hay phở bò đi nè, nghĩ tới là thèm luôn á!"),
        "food_2": ("reply_food_2.mp3", "Làm tô bún bò Huế nóng hổi hoặc bún thịt nướng đi bạn ơi, bao ngon luôn!"),
        "food_3": ("reply_food_3.mp3", "Bánh mì giòn rụm kèm ly trà đào, hoặc cơm gà xối mỡ nghe hấp dẫn quá trời nè!"),
        "joke_1": ("reply_joke_1.mp3", "Đố bạn con gì sáng đi bốn chân, trưa hai chân, tối ba chân? Là con người đó, hihi, hơi cổ nhưng vui mà!"),
        "joke_2": ("reply_joke_2.mp3", "Bạn biết vì sao cái đèn luôn vui vẻ không? Vì chỉ cần một câu nói của bạn là nó tỏa sáng liền luôn á!"),
        "joke_3": ("reply_joke_3.mp3", "Đố bạn lịch nào dài nhất? Là lịch sử đó bạn ơi, hihi, cười lên cho đỡ mệt nha!"),
        "unclear": ("reply_unclear.mp3", "Di bé bỏng hỏng nghe rõ, nói lại đi mà!"),
        "sleep_turn": ("reply_sleep_turn.mp3", "Hỏng nghe rõ nữa rồi, Di bé bỏng tạm nghỉ xíu nha, khi nào cần cứ nói tiếp nha!"),
        "timer_on": ("reply_timer_on.mp3", "Đến giờ hẹn rồi, đợi mình bật đèn nhé!"),
        "timer_off": ("reply_timer_off.mp3", "Đến giờ hẹn rồi, đợi mình tắt đèn nhé!"),
        "ask_timer_on": ("reply_ask_timer_on.mp3", "Bạn muốn hẹn bật đèn lúc mấy giờ hay sau bao nhiêu phút nè?"),
        "ask_timer_off": ("reply_ask_timer_off.mp3", "Bạn muốn hẹn tắt đèn lúc mấy giờ hay sau bao nhiêu phút nè?"),
        "timer_cancelled": ("reply_timer_cancelled.mp3", "Ok nè, mình đã hủy lịch hẹn giờ đèn cho bạn rồi nha!"),
        "timer_cancelled_on": ("reply_timer_cancelled_on.mp3", "Ok nè, mình đã hủy lịch hẹn bật đèn cho bạn rồi nha!"),
        "timer_cancelled_off": ("reply_timer_cancelled_off.mp3", "Ok nè, mình đã hủy lịch hẹn tắt đèn cho bạn rồi nha!"),
        "timer_none": ("reply_timer_none.mp3", "Hiện tại chưa có lịch hẹn giờ đèn nào đang bật hết bạn ơi!"),
        "timer_parse_fail": ("reply_timer_parse_fail.mp3", "Mình chưa nghe rõ mấy giờ hay bao nhiêu phút, bạn nói lại như sau năm phút hoặc lúc mười tám giờ ba mươi nha!"),
        "timer_aborted": ("reply_timer_aborted.mp3", "Ok nè, mình hủy thao tác hẹn giờ rồi nha!"),
    }

    jobs: List[Dict[str, Any]] = []
    out_urls: Dict[str, str] = {}
    for key, (fname, tts_text) in reply_specs.items():
        out_path = replies_dir / fname
        out_urls[key] = f"./ai_model/replies/{fname}"
        if force or not (out_path.exists() and out_path.stat().st_size > 512):
            jobs.append(
                {
                    "text": tts_text,
                    "onnx": voice["onnx"],
                    "espeak_dialect": voice["espeak_dialect"],
                    "length_scale": 0.96,
                    "out_path": str(out_path),
                    "af": loud_af,
                    "out_sr": 22050,
                    "bitrate": "128k",
                }
            )

    # Bộ cụm giọng ghép giờ / ngày / thời tiết 100% local bằng Piper
    vi_nums = {
        0: "không", 1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm", 6: "sáu", 7: "bảy", 8: "tám", 9: "chín",
        10: "mười", 11: "mười một", 12: "mười hai", 13: "mười ba", 14: "mười bốn", 15: "mười lăm",
        16: "mười sáu", 17: "mười bảy", 18: "mười tám", 19: "mười chín",
    }
    tens_map = {2: "hai mươi", 3: "ba mươi", 4: "bốn mươi", 5: "năm mươi"}
    for n in range(20, 60):
        t, u = divmod(n, 10)
        if u == 0:
            vi_nums[n] = tens_map[t]
        elif u == 1:
            vi_nums[n] = f"{tens_map[t]} mốt"
        elif u == 4:
            vi_nums[n] = f"{tens_map[t]} tư"
        elif u == 5:
            vi_nums[n] = f"{tens_map[t]} lăm"
        else:
            vi_nums[n] = f"{tens_map[t]} {vi_nums[u]}"

    token_specs: Dict[str, str] = {f"num_{n}.mp3": vi_nums[n] for n in range(60)}
    token_specs.update(
        {
            "wd_0.mp3": "Chủ Nhật",
            "wd_1.mp3": "Thứ Hai",
            "wd_2.mp3": "Thứ Ba",
            "wd_3.mp3": "Thứ Tư",
            "wd_4.mp3": "Thứ Năm",
            "wd_5.mp3": "Thứ Sáu",
            "wd_6.mp3": "Thứ Bảy",
            "p_now_is.mp3": "Bây giờ là",
            "p_hour.mp3": "giờ",
            "p_min_end.mp3": "phút rồi nha",
            "p_today_is.mp3": "Hôm nay là",
            "p_day.mp3": "ngày",
            "p_month.mp3": "tháng",
            "p_year_2026.mp3": "năm hai nghìn không trăm hai mươi sáu nè",
            "p_weather_is.mp3": "Thời tiết hiện tại khoảng",
            "p_deg_c.mp3": "độ xê",
            "p_w_clear.mp3": "trời nắng đẹp và quang đãng nha",
            "p_w_cloudy.mp3": "trời nhiều mây mát mẻ nha",
            "p_w_rain.mp3": "trời đang có mưa, bạn nhớ mang áo mưa nha",
            "p_w_storm.mp3": "trời có mưa dông, bạn ra đường cẩn thận nha",
            "p_w_fog.mp3": "trời có sương mù nhẹ nha",
            "p_w_offline.mp3": "Hiện tại mình chưa tải được thời tiết do chưa có mạng nha",
            "p_set_timer_on_after.mp3": "Ok nè, đã hẹn bật đèn sau",
            "p_set_timer_off_after.mp3": "Ok nè, đã hẹn tắt đèn sau",
            "p_set_timer_on_at.mp3": "Ok nè, đã hẹn bật đèn lúc",
            "p_set_timer_off_at.mp3": "Ok nè, đã hẹn tắt đèn lúc",
            "p_sec_nha.mp3": "giây nha",
            "p_min.mp3": "phút",
            "p_min_nha.mp3": "phút nha",
            "p_hour_nha.mp3": "giờ nha",
            "p_tieng.mp3": "tiếng",
            "p_tieng_nha.mp3": "tiếng nha",
            "p_daily_nha.mp3": "hằng ngày nha",
            "p_nha.mp3": "nha",
        }
    )

    for fname, tts_text in token_specs.items():
        out_path = tokens_dir / fname
        if force or not (out_path.exists() and out_path.stat().st_size > 256):
            jobs.append(
                {
                    "text": tts_text,
                    "onnx": voice["onnx"],
                    "espeak_dialect": voice["espeak_dialect"],
                    "length_scale": 0.94,
                    "out_path": str(out_path),
                    "af": token_af,
                    "out_sr": 22050,
                    "bitrate": "64k",
                }
            )

    if jobs:
        print(f"[Dy Be Bong TTS Local] Dang sinh {len(jobs)} file giong phan hoi & cum ghep local...", flush=True)
        ok, fail = synthesize_piper_batch(piper_py, jobs)
        print(f"[Dy Be Bong TTS Local] Hoan tat: {ok} thanh cong, {fail} loi.", flush=True)
    return out_urls


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    generate_full_dataset(force=force_flag)
    generate_assistant_reply_mp3s(force=force_flag)
