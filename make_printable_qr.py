"""
Tao the QR in san (PNG sac net 1400x760) de dan len hop thiet bi Ex01:
  - QR #1 (Ben trai) : Ma BLE Provisioning co dinh theo MAC cua chip ESP32-C3 (quet bang app ESP BLE Prov)
  - QR #2 (Ben phai) : Link Web dieu khien & tai anh len man hinh ST7789 (tu dong gan ?api=<Render_URL>)

Cach dung:
  python make_printable_qr.py
  hoac:
  python make_printable_qr.py --ble PROV_A1B2C3 --cloud https://ex01-dybebong-ai.onrender.com
"""

import argparse
import io
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

EX01_DIR = Path(__file__).resolve().parent
DEFAULT_WEB_URL = "https://huakhanhduy-ex01-voice.web.app"
IDF_PYTHON = Path(r"C:\Espressif\python_env\idf5.1_py3.11_env\Scripts\python.exe")


def detect_ble_name_from_usb(port: str = "") -> Optional[str]:
    """Thu doc dia chi MAC cung cua ESP32-C3 qua USB (esptool read_mac) -> PROV_XXXXXX."""
    py_exe = str(IDF_PYTHON) if IDF_PYTHON.exists() else sys.executable
    cmd = [py_exe, "-m", "esptool", "--chip", "esp32c3"]
    if port:
        cmd.extend(["-p", port])
    cmd.append("read_mac")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"MAC:\s*([0-9a-fA-F]{2}:){5}([0-9a-fA-F]{2})", out)
        if m:
            mac_line = re.search(r"MAC:\s*([0-9a-fA-F:]{17})", out)
            if mac_line:
                parts = mac_line.group(1).upper().split(":")
                if len(parts) == 6:
                    return f"PROV_{parts[3]}{parts[4]}{parts[5]}"
    except Exception:
        pass
    return None


def make_qr_image(data: str, size: int = 440) -> Image.Image:
    """Tao anh QR sac net (uu tien thu vien qrcode offline, fallback API QR Server)."""
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=12,
            border=3,
        )
        qr.add_data(data)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        return img.resize((size, size), Image.Resampling.NEAREST)
    except Exception:
        pass

    encoded = urllib.parse.quote(data, safe="")
    url = f"https://api.qrserver.com/v1/create-qr-code/?size={size}x{size}&margin=12&ecc=M&data={encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "Ex01-QR-Card/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return Image.open(io.BytesIO(resp.read())).convert("RGB").resize((size, size), Image.Resampling.NEAREST)


def load_font(size: int, bold: bool = False) -> Any:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_qr_card(ble_name: str, web_url: str, out_path: Path) -> Path:
    ble_payload = json.dumps(
        {
            "ver": "v1",
            "name": ble_name,
            "username": "wifiprov",
            "pop": "abcd1234",
            "transport": "ble",
        },
        separators=(",", ":"),
    )

    qr_ble = make_qr_image(ble_payload, size=430)
    qr_web = make_qr_image(web_url, size=430)

    W, H = 1400, 780
    card = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(card)

    # Khung vien ngoai de cat dan len hop
    draw.rounded_rectangle([(18, 18), (W - 18, H - 18)], radius=28, fill=(255, 255, 255), outline=(148, 163, 184), width=3)

    # Header bar
    draw.rounded_rectangle([(34, 34), (W - 34, 140)], radius=20, fill=(15, 23, 42))

    chibi_path = EX01_DIR / "web" / "chibi" / "happy.jpg"
    if chibi_path.exists():
        chibi = Image.open(chibi_path).convert("RGB").resize((84, 84), Image.Resampling.LANCZOS)
        mask = Image.new("L", (84, 84), 0)
        ImageDraw.Draw(mask).ellipse([(0, 0), (83, 83)], fill=255)
        card.paste(chibi, (54, 45), mask)

    f_title = load_font(34, bold=True)
    f_sub = load_font(20, bold=False)
    f_h2 = load_font(26, bold=True)
    f_body = load_font(19, bold=False)
    f_mono = load_font(18, bold=True)

    draw.text((156, 48), "EX01 — DY BÉ BỎNG AI (ESP32-C3 + CHIBI IPS)", fill=(248, 250, 252), font=f_title)
    draw.text((156, 94), "Cắm sạc 5V -> Quét Bước 1 cấp Wi-Fi -> Quét Bước 2 mở Web hoặc nói trực tiếp vào Mic!", fill=(148, 163, 184), font=f_sub)

    # 2 o QR ben trai & phai
    left_box = (44, 162, 682, 744)
    right_box = (718, 162, 1356, 744)
    draw.rounded_rectangle(left_box, radius=22, fill=(241, 245, 249), outline=(56, 189, 248), width=3)
    draw.rounded_rectangle(right_box, radius=22, fill=(245, 243, 255), outline=(139, 92, 246), width=3)

    # Left: BLE Provisioning QR
    draw.text((88, 182), "BƯỚC 1: QUÉT CẤP WI-FI (ESP BLE PROV)", fill=(3, 105, 161), font=f_h2)
    card.paste(qr_ble, (148, 228))
    draw.text((100, 672), f"Thiết bị BLE: {ble_name}  |  User: wifiprov  |  PoP: abcd1234", fill=(15, 23, 42), font=f_mono)
    draw.text((135, 704), "Mở app ESP BLE Prov -> Quét mã này -> Chọn Wi-Fi 2.4GHz", fill=(71, 85, 105), font=f_body)

    # Right: Web Controller QR
    draw.text((764, 182), "BƯỚC 2: MỞ WEB ĐIỀU KHIỂN & TẢI ẢNH", fill=(109, 40, 217), font=f_h2)
    card.paste(qr_web, (822, 228))
    short_url = web_url if len(web_url) <= 56 else (web_url[:53] + "...")
    draw.text((756, 672), short_url, fill=(15, 23, 42), font=f_mono)
    draw.text((766, 704), "Quét bằng Camera điện thoại để bật/tắt đèn, đổi Chibi & up ảnh", fill=(71, 85, 105), font=f_body)

    card.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tao the QR in san cho Ex01 (ESP BLE Prov + Web App)")
    parser.add_argument("--ble", default="", help="Ten BLE cua chip, vd: PROV_A1B2C3 (bo trong de tu doc qua USB)")
    parser.add_argument("--port", default="", help="Cong COM neu muon doc MAC qua USB (vd: COM6)")
    parser.add_argument("--cloud", default="", help="URL Backend Render.com (vd: https://ex01-dybebong-ai.onrender.com)")
    parser.add_argument("--web", default=DEFAULT_WEB_URL, help="URL Web App (mac dinh Firebase Hosting)")
    parser.add_argument("--out", default=str(EX01_DIR / "QR_IN_SAN_EX01.png"), help="File anh PNG dau ra")
    args = parser.parse_args()

    ble_name = args.ble.strip().upper()
    if not ble_name:
        print("Dang thu doc dia chi MAC cua ESP32-C3 qua cong USB...", flush=True)
        detected = detect_ble_name_from_usb(args.port)
        if detected:
            ble_name = detected
            print(f"[OK] Tu dong phat hien ten BLE co dinh cua chip: {ble_name}")
        else:
            print("Khong thay ESP32-C3 cam USB (hoac cong COM dang ban).")
            raw = input("Nhap ten BLE hien tren Serial Monitor (vd: PROV_A1B2C3): ").strip().upper()
            if raw and not raw.startswith("PROV_"):
                raw = "PROV_" + raw
            ble_name = raw or "PROV_XXXXXX"

    cloud_url = args.cloud.strip().rstrip("/")
    if not cloud_url and sys.stdin.isatty():
        cloud_url = input("Nhap URL Render Cloud (Enter de dung link Web mac dinh): ").strip().rstrip("/")

    web_url = args.web.strip().rstrip("/")
    if cloud_url:
        if not re.match(r"^https?://", cloud_url, re.I):
            cloud_url = "https://" + cloud_url
        # Co the mo thang link Render hoac Firebase kem ?api=<Render> de dien thoai tu dong noi Cloud!
        web_url = f"{web_url}/?api={urllib.parse.quote(cloud_url, safe='')}"

    out_path = build_qr_card(ble_name, web_url, Path(args.out))
    print(f"\n[THANH CONG] Da tao the QR in san tai:\n  {out_path}")
    print(f"  - QR 1 (Wi-Fi BLE): {ble_name} | wifiprov / abcd1234")
    print(f"  - QR 2 (Web App)  : {web_url}")


if __name__ == "__main__":
    main()
