"""
Huấn luyện / Train lại model PyTorch CRNN + Attention (VietnameseVoiceCommandCRNN)
trên bộ dữ liệu .mp3 tiếng Việt ĐỦ 3 MIỀN (Bắc – Trung – Nam), đa dạng từ đồng nghĩa & ngữ cảnh.

Hỗ trợ:
  - Tự động dùng GPU NVIDIA CUDA nếu có (rất nhanh ~20-35s với RTX 3050) hoặc chạy trên CPU.
  - Luôn lưu checkpoint state_dict chuẩn CPU để nạp mượt ở mọi máy / Python runtime.
  - Tính toán độ chính xác tổng thể, Ma trận nhầm lẫn 3x3 và Độ chính xác theo từng vùng miền (Bắc / Trung / Nam)!
  - Chế độ --json-progress để server.py đọc tiến độ trực tiếp khi chạy subprocess GPU.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from audio_features import (
    LogMelDeltaExtractor,
    SAMPLE_RATE,
    SUPPORTED_AUDIO_EXTS,
    TARGET_SAMPLES,
    _apply_farfield_room_reverb,
    _generate_colored_noise,
    augment_waveform,
    condition_waveform,
    decode_audio_file,
    pad_or_crop_waveform,
)
from model import VietnameseVoiceCommandCRNN
from synonyms import CLASSES, CLASS_TO_IDX

DATASET_DIR = CURRENT_DIR / "dataset"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
MODELS_DIR = CURRENT_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "voice_cmd_cnn.pt"
DEFAULT_REPORT_PATH = MODELS_DIR / "training_report.json"


class WaveformDataset(Dataset):
    """Dataset giữ waveform đã giải mã trên RAM để huấn luyện cực nhanh với online augmentation."""

    def __init__(
        self,
        waveforms: List[np.ndarray],
        labels: List[int],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.waveforms = waveforms
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        wav = self.waveforms[idx]
        if self.augment:
            wav_out = augment_waveform(wav, self.rng)
        else:
            wav_out = pad_or_crop_waveform(wav, target_len=TARGET_SAMPLES, jitter=False)
        return torch.from_numpy(wav_out), self.labels[idx]


def infer_region_from_name(filename: str, manifest_entry: Optional[Dict[str, Any]] = None) -> str:
    if manifest_entry and manifest_entry.get("region") in ("bac", "trung", "nam", "other"):
        return str(manifest_entry["region"])
    low = filename.lower()
    if "_trung_" in low or "mytam" in low or "chieuthanh" in low:
        return "trung"
    if "_nam_" in low or "phuongtrang" in low or "tranthanh" in low:
        return "nam"
    if "_bac_" in low or "banmai" in low or "minhquang" in low or "hoaimy" in low or "namminh" in low or "gtts" in low:
        return "bac"
    return "other"


def _load_manifest_lookup() -> Dict[str, Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return {f"{e.get('label')}/{e.get('filename')}": e for e in raw if isinstance(e, dict)}
    except Exception:
        return {}


def scan_dataset_files(dataset_dir: Path = DATASET_DIR) -> List[Tuple[Path, int, str, str]]:
    """Quét tất cả file .mp3/.wav hợp lệ trong dataset/{on,off,unknown} kèm nhãn vùng miền."""
    manifest = _load_manifest_lookup()
    items: List[Tuple[Path, int, str, str]] = []
    for label in CLASSES:
        folder = dataset_dir / label
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS and p.stat().st_size > 256:
                region = infer_region_from_name(p.name, manifest.get(f"{label}/{p.name}"))
                items.append((p, CLASS_TO_IDX[label], label, region))
    return items


def _decode_one(item: Tuple[Path, int, str, str]) -> Optional[Tuple[np.ndarray, int, str, str, str]]:
    path, label_idx, label_name, region = item
    try:
        wav, _ = decode_audio_file(path)
        return wav, label_idx, label_name, path.name, region
    except Exception as exc:
        print(f"[WARN] Bo qua file loi {path.name}: {exc}", file=sys.stderr)
        return None


def train_voice_model(
    dataset_dir: Path = DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    epochs: int = 50,
    batch_size: int = 32,
    mode: str = "scratch",
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    json_progress: bool = False,
) -> Dict[str, Any]:
    """
    Train hoặc fine-tune model CRNN + Attention local trên bộ dữ liệu .mp3 3 miền Bắc – Trung – Nam.
    """
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def emit(stage: str, percent: float, msg: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "stage": stage,
            "percent": round(percent, 1),
            "message": msg,
        }
        if extra:
            payload.update(extra)
        if progress_cb is not None:
            progress_cb(payload)
        elif json_progress:
            print("PROGRESS_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)
        else:
            print(f"[{percent:5.1f}%] {msg}", flush=True)

    emit("scanning", 2.0, "Đang quét danh sách file .mp3 3 miền (Bắc – Trung – Nam) trong dataset...")
    items = scan_dataset_files(dataset_dir)
    if len(items) < 6:
        raise RuntimeError("Dataset quá ít file âm thanh (cần tối thiểu 6 file .mp3 trong on/off/unknown).")

    counts_by_class: Dict[str, int] = {c: 0 for c in CLASSES}
    counts_by_region: Dict[str, int] = {"bac": 0, "trung": 0, "nam": 0, "other": 0}
    for _, _, lbl, reg in items:
        counts_by_class[lbl] += 1
        counts_by_region[reg] = counts_by_region.get(reg, 0) + 1

    if counts_by_class["on"] < 2 or counts_by_class["off"] < 2:
        raise RuntimeError(
            f"Cần tối thiểu 2 file .mp3 cho mỗi lớp 'on' và 'off' (hiện tại: {counts_by_class})."
        )

    emit(
        "decoding",
        5.0,
        f"Đang giải mã {len(items)} file .mp3 (Bắc:{counts_by_region['bac']}, Trung:{counts_by_region['trung']}, Nam:{counts_by_region['nam']}) sang 16kHz mono...",
        {"counts": counts_by_class, "region_counts": counts_by_region},
    )

    decoded: List[Tuple[np.ndarray, int, str, str, str]] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for res in pool.map(_decode_one, items):
            if res is not None:
                decoded.append(res)

    if len(decoded) < 6:
        raise RuntimeError("Không giải mã được đủ file âm thanh hợp lệ để huấn luyện.")

    all_wavs = [d[0] for d in decoded]
    all_labels = np.array([d[1] for d in decoded], dtype=np.int64)
    all_names = [d[3] for d in decoded]
    all_regions = [d[4] for d in decoded]

    # Chia train / validation phân tầng theo cặp (lớp + vùng miền) để tập validation đại diện công bằng cả 3 miền!
    # Riêng các file giọng thật do người dùng tự thu / upload (rec_*, user_*): nếu lớp đó có <= 8 mẫu thật
    # thì giữ toàn bộ vào tập train để model học trọn vẹn giọng thật của người dùng (không bị cắt mất sang val).
    real_user_indices: List[int] = []
    pool_indices: List[int] = []
    real_per_class: Dict[int, int] = {}
    for i, (lbl, fname) in enumerate(zip(all_labels, all_names)):
        if fname.startswith(("rec_", "user_")):
            real_per_class[int(lbl)] = real_per_class.get(int(lbl), 0) + 1

    for i, (lbl, fname) in enumerate(zip(all_labels, all_names)):
        if fname.startswith(("rec_", "user_")) and real_per_class.get(int(lbl), 0) <= 8:
            real_user_indices.append(i)
        else:
            pool_indices.append(i)

    pool_labels = np.array([all_labels[i] for i in pool_indices], dtype=np.int64)
    pool_regions = [all_regions[i] for i in pool_indices]

    strata = np.array([f"{lbl}_{reg}" for lbl, reg in zip(pool_labels, pool_regions)])
    unique_strata, strata_counts = np.unique(strata, return_counts=True)
    if np.all(strata_counts >= 2) and len(pool_indices) >= 24:
        split_keys = strata
    else:
        split_keys = pool_labels

    _, key_counts = np.unique(split_keys, return_counts=True)
    if np.all(key_counts >= 2) and len(pool_indices) >= 12:
        val_ratio = 0.20 if len(pool_indices) >= 30 else 0.25
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
        tr_rel, va_rel = next(splitter.split(np.zeros(len(pool_indices)), split_keys))
        train_idx = [pool_indices[i] for i in tr_rel] + real_user_indices
        val_idx = [pool_indices[i] for i in va_rel]
    else:
        train_idx = list(range(len(decoded)))
        val_idx = list(range(len(decoded)))

    train_wavs = [all_wavs[i] for i in train_idx]
    train_labels = [int(all_labels[i]) for i in train_idx]
    train_names = [all_names[i] for i in train_idx]

    # Ưu tiên CỰC MẠNH các file giọng thật do người dùng tự ghi âm / upload (rec_*, user_*):
    # nhân 12x khi fine-tune hoặc 10x khi scratch để model lập tức thích nghi với giọng & micro thật của bạn!
    real_repeat = 11 if mode == "finetune" else 9
    boosted_user_files = 0
    extra_wavs: List[np.ndarray] = []
    extra_labels: List[int] = []
    for wav, lbl, fname in zip(train_wavs, train_labels, train_names):
        if fname.startswith(("rec_", "user_")):
            boosted_user_files += 1
            for _ in range(real_repeat):
                extra_wavs.append(wav)
                extra_labels.append(lbl)
        elif fname.startswith("custom_"):
            boosted_user_files += 1
            for _ in range(2):
                extra_wavs.append(wav)
                extra_labels.append(lbl)
    if extra_wavs:
        train_wavs.extend(extra_wavs)
        train_labels.extend(extra_labels)

    val_wavs = [all_wavs[i] for i in val_idx]
    val_labels = [int(all_labels[i]) for i in val_idx]
    val_regions = [all_regions[i] for i in val_idx]

    # Tạo tập Validation mô phỏng môi trường mic đa hướng INMP441 ồn & vang phòng (SNR 9-13 dB + ù 50Hz + reverb)
    # để đánh giá và chọn checkpoint tốt nhất cho cả môi trường sạch lẫn phòng ồn thực tế!
    noisy_rng = np.random.default_rng(777)
    val_noisy_wavs: List[np.ndarray] = []
    for w in val_wavs:
        rev = _apply_farfield_room_reverb(w, noisy_rng)
        padded = np.pad(rev, (4000, 4000), mode="constant").astype(np.float32)
        sig_rms = float(np.sqrt(np.mean(rev * rev) + 1e-12))
        n_kind = str(noisy_rng.choice(["pink", "brown", "hum50"]))
        noise = _generate_colored_noise(padded.size, n_kind, noisy_rng)
        hum = _generate_colored_noise(padded.size, "hum50", noisy_rng)
        mix_n = 0.78 * noise + 0.28 * hum
        mix_rms = float(np.sqrt(np.mean(mix_n * mix_n) + 1e-12))
        snr_target = float(noisy_rng.uniform(9.0, 14.0))
        if sig_rms > 1e-3:
            padded = padded + mix_n * ((sig_rms / (10.0 ** (snr_target / 20.0))) / (mix_rms + 1e-7))
        cleaned_v, _ = condition_waveform(padded, sample_rate=SAMPLE_RATE, enable_denoise=True)
        val_noisy_wavs.append(cleaned_v)

    class_counts = np.bincount(train_labels, minlength=len(CLASSES)).astype(np.float32)
    class_weights = np.where(class_counts > 0, len(train_labels) / (len(CLASSES) * np.maximum(class_counts, 1.0)), 1.0)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    torch.manual_seed(42)
    np.random.seed(42)

    extractor = LogMelDeltaExtractor().to(device)
    model = VietnameseVoiceCommandCRNN(num_classes=len(CLASSES)).to(device)

    actual_mode = mode
    if mode == "finetune" and model_path.exists():
        try:
            ckpt = torch.load(str(model_path), map_location=device)
            if ckpt.get("classes") == list(CLASSES):
                model.load_state_dict(ckpt["state_dict"])
                emit("init", 12.0, f"Đã nạp trọng số CRNN cũ → bắt đầu Fine-tune chống ồn đa hướng trên {device_name}!")
            else:
                actual_mode = "scratch"
        except Exception:
            actual_mode = "scratch"
    else:
        actual_mode = "scratch"

    lr = 4e-4 if actual_mode == "finetune" else 1.4e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t.to(device), label_smoothing=0.05)

    eff_batch = max(4, min(batch_size, len(train_wavs)))
    pin_mem = device.type == "cuda"
    train_ds = WaveformDataset(train_wavs, train_labels, augment=True, seed=42)
    val_ds = WaveformDataset(val_wavs, val_labels, augment=False, seed=123)
    val_noisy_ds = WaveformDataset(val_noisy_wavs, val_labels, augment=False, seed=456)

    train_loader = DataLoader(train_ds, batch_size=eff_batch, shuffle=True, drop_last=False, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=max(4, min(batch_size, len(val_wavs))), shuffle=False, pin_memory=pin_mem)
    val_noisy_loader = DataLoader(val_noisy_ds, batch_size=max(4, min(batch_size, len(val_noisy_wavs))), shuffle=False, pin_memory=pin_mem)

    best_score = -1.0
    best_val_acc = -1.0
    best_noisy_val_acc = -1.0
    best_val_loss = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    best_preds: List[int] = []
    best_targets: List[int] = []
    history: List[Dict[str, Any]] = []

    emit(
        "training",
        15.0,
        f"Huấn luyện CRNN+Attention ({actual_mode}, {epochs} epochs, {len(train_wavs)} mẫu train, {len(val_wavs)} mẫu val sạch+ồn trên {device_name})...",
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for wav_b, y_b in train_loader:
            wav_b = wav_b.to(device, non_blocking=pin_mem)
            y_b = y_b.to(device, non_blocking=pin_mem)

            with torch.no_grad():
                feats = extractor(wav_b, apply_spec_augment=True)

            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += float(loss.item()) * y_b.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y_b).sum().item())
            total += int(y_b.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # Đánh giá trên tập Validation sạch & Validation ồn đa hướng (INMP441 far-field)
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        epoch_preds: List[int] = []
        epoch_targets: List[int] = []

        noisy_correct = 0
        noisy_total = 0

        with torch.no_grad():
            for wav_b, y_b in val_loader:
                wav_b = wav_b.to(device, non_blocking=pin_mem)
                y_b = y_b.to(device, non_blocking=pin_mem)
                feats = extractor(wav_b, apply_spec_augment=False)
                logits = model(feats)
                loss = criterion(logits, y_b)

                val_loss_sum += float(loss.item()) * y_b.size(0)
                preds = logits.argmax(dim=1)
                val_correct += int((preds == y_b).sum().item())
                val_total += int(y_b.size(0))
                epoch_preds.extend(preds.cpu().tolist())
                epoch_targets.extend(y_b.cpu().tolist())

            for wav_b, y_b in val_noisy_loader:
                wav_b = wav_b.to(device, non_blocking=pin_mem)
                y_b = y_b.to(device, non_blocking=pin_mem)
                feats = extractor(wav_b, apply_spec_augment=False)
                logits = model(feats)
                preds = logits.argmax(dim=1)
                noisy_correct += int((preds == y_b).sum().item())
                noisy_total += int(y_b.size(0))

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        noisy_val_acc = noisy_correct / max(noisy_total, 1)
        combined_score = 0.60 * val_acc + 0.40 * noisy_val_acc

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "noisy_val_acc": round(noisy_val_acc, 4),
            }
        )

        if (combined_score > best_score) or (combined_score == best_score and val_loss < best_val_loss):
            best_score = combined_score
            best_val_acc = val_acc
            best_noisy_val_acc = noisy_val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_preds = list(epoch_preds)
            best_targets = list(epoch_targets)

        pct = 15.0 + (epoch / epochs) * 80.0
        emit(
            "training",
            pct,
            f"Epoch {epoch:02d}/{epochs} | train={train_acc*100:.1f}% | val_sạch={val_acc*100:.1f}% | val_ồn_mic={noisy_val_acc*100:.1f}% | loss={val_loss:.3f}",
            {
                "epoch": epoch,
                "total_epochs": epochs,
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "noisy_val_acc": round(noisy_val_acc, 4),
                "best_val_acc": round(best_val_acc, 4),
                "best_noisy_val_acc": round(best_noisy_val_acc, 4),
            },
        )

    assert best_state is not None
    cm = confusion_matrix(best_targets, best_preds, labels=list(range(len(CLASSES)))).tolist()

    # Tính độ chính xác riêng cho từng vùng miền (Bắc / Trung / Nam) trên tập Validation
    region_accuracy: Dict[str, Dict[str, Any]] = {}
    for reg in ("bac", "trung", "nam", "other"):
        r_indices = [i for i, r in enumerate(val_regions) if r == reg]
        if r_indices:
            r_correct = sum(1 for i in r_indices if best_preds[i] == best_targets[i])
            region_accuracy[reg] = {
                "correct": r_correct,
                "total": len(r_indices),
                "acc": round(r_correct / len(r_indices), 4),
            }

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    num_params = sum(p.numel() for p in model.parameters())

    metadata = {
        "architecture": "VietnameseVoiceCommandCRNN (2D-CNN + BiGRU + Attentive Pooling)",
        "num_params": int(num_params),
        "classes": list(CLASSES),
        "mode": actual_mode,
        "epochs": epochs,
        "dataset_counts": counts_by_class,
        "region_counts": counts_by_region,
        "region_accuracy": region_accuracy,
        "total_files": len(decoded),
        "user_boosted_files": boosted_user_files,
        "train_samples": len(train_wavs),
        "val_samples": len(val_wavs),
        "best_val_acc": round(best_val_acc, 4),
        "best_noisy_val_acc": round(best_noisy_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "dsp_pipeline": "HPF85 + Notch50 + LPF7400 + AdaptiveWiener + SoftRMS",
        "confusion_matrix": cm,
        "device": device_name,
        "elapsed_sec": elapsed_sec,
        "trained_at": trained_at,
    }

    torch.save(
        {
            "state_dict": best_state,
            "classes": list(CLASSES),
            "metadata": metadata,
        },
        str(model_path),
    )

    report = dict(metadata)
    report["history"] = history
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    reg_summary = ", ".join(
        f"{r.upper()}:{v['acc']*100:.1f}%" for r, v in region_accuracy.items() if r in ("bac", "trung", "nam")
    )
    emit(
        "done",
        100.0,
        f"Hoàn tất trong {elapsed_sec}s trên {device_name}! Val sạch: {best_val_acc*100:.1f}% | Val ồn đa hướng: {best_noisy_val_acc*100:.1f}% ({reg_summary})",
        {"report": metadata},
    )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train local Vietnamese 3-region CRNN on MP3 dataset")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mode", choices=["scratch", "finetune"], default="scratch")
    parser.add_argument("--json-progress", action="store_true")
    args = parser.parse_args()

    res = train_voice_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        mode=args.mode,
        json_progress=args.json_progress,
    )
    if not args.json_progress:
        print("\n=== KET QUA HUAN LUYEN MODEL LOCAL 3 MIEN BAC - TRUNG - NAM ===")
        print(f"  Architecture      : {res['architecture']}")
        print(f"  Device            : {res['device']} ({res['elapsed_sec']}s)")
        print(f"  Best Val Accuracy : {res['best_val_acc']*100:.2f}%")
        print(f"  Region Accuracy   : {res['region_accuracy']}")
        print(f"  Dataset Counts    : {res['dataset_counts']} | Regions: {res['region_counts']}")
        print(f"  Confusion Matrix  : {res['confusion_matrix']} (rows/cols = {CLASSES})")
        print(f"  Model File        : {DEFAULT_MODEL_PATH}")
