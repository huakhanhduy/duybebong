# Ex01 (Ex 2.02) — Điều Khiển Đèn AC 220V Bằng ESP32-C3 Qua MQTT + AI Giọng Nói Tiếng Việt 3 Miền (100% Local)

Bài tập theo tài liệu `Ex01.pdf` (trang 81 — **Ex 2.02**), cấu hình sẵn cho mạch **ESP32-C3 SuperMini** (ESP-IDF v5.1), **Module Relay 5V 10A (`SRD-05VDC-SL-C`)**, kết nối Wi-Fi bằng ứng dụng **ESP BLE Prov** và tích hợp hệ thống **AI Giọng Nói Tiếng Việt 3 miền (Bắc – Trung – Nam) chạy 100% Local trên máy — KHÔNG dùng bất kỳ API bên ngoài nào** (cả bước TTS tạo `.mp3`, bước trích xuất đặc trưng, bước huấn luyện lẫn bước suy luận).

---

## 1. Kiến Trúc AI 100% Local (Zero API)

Toàn bộ mã nguồn AI nằm trong **`Ex01_Relay_MQTT\ai_voice\`**:

1. **TTS 100% Local 3 miền Bắc – Trung – Nam (Piper Neural ONNX + eSpeak NG 3 phương ngữ):**
   - **Miền Bắc (`vi`)**: `banmai.onnx` (Nữ), `minhquang.onnx` (Nam)
   - **Miền Trung (`vi-VN-x-central`)**: `mytam2.onnx` (Nữ), `chieuthanh.onnx` (Nam)
   - **Miền Nam (`vi-VN-x-south`)**: `phuongtrang.onnx` (Nữ), `tranthanh3870.onnx` (Nam)
   - Lưu trong `ai_voice\tts_models\piper\`, chạy hoàn toàn offline trên máy không cần mạng.
2. **Bộ dữ liệu `.mp3` 3 miền & đa dạng ngữ cảnh (`ai_voice\dataset\`):**
   - **688 file `.mp3` thuần local**, cân bằng tuyệt đối 3 miền: **Miền Bắc: 224 · Miền Trung: 224 · Miền Nam: 224 · Nhiễu nền: 16**.
   - **Nhóm `on` (252 file → MQTT `ON`):** 42 câu từ đồng nghĩa & ngữ cảnh đa dạng (*mở đèn, bật công tắc, thắp đèn, kích hoạt đèn, tối quá bật đèn lên đi, tối thui à mở đèn lên coi, mở đèn giùm tui với, bật đèn lên hộ anh với, về tới nhà rồi mở đèn lên...*).
   - **Nhóm `off` (252 file → MQTT `OFF`):** 42 câu từ đồng nghĩa & ngữ cảnh đa dạng (*tắt đèn, đóng công tắc, ngắt điện, dập đèn, đi ngủ rồi tắt đèn đi, buồn ngủ quá tắt đèn đi nha, ngủ thôi dập đèn đi nghe, chói mắt quá tắt đèn đi, tắt đèn dùm em nha...*).
   - **Nhóm `unknown` (184 file → Bỏ qua):** 28 câu hội thoại 3 miền & câu gần giống không điều khiển đèn (*bóng đèn này bao nhiêu tiền, cửa sổ mở ra cho thoáng, Hà Nội hôm nay trời lạnh quá, Đà Nẵng hôm nay có mưa không...*) + 16 file nhiễu nền.
3. **Model Deep Learning Local (`VietnameseVoiceCommandCRNN`):**
   - Kiến trúc **PyTorch CRNN (4-stage 2D-CNN + 2-layer BiGRU + Attentive Statistics Pooling)** trên đặc trưng **Log-Mel 64-bin + Δ + ΔΔ** (cửa sổ 3.6 giây).
   - Tự động tăng tốc huấn luyện bằng **GPU NVIDIA CUDA** nếu có (hoặc chạy CPU), suy luận offline chỉ **~20–35 ms/mẫu**.

---

## 2. Sơ Đồ Đấu Dây (Wiring)

### 2.1. ESP32-C3 SuperMini ↔ Module Relay 5V (`GND | IN1 | VCC`)

| Chân trên ESP32-C3 SuperMini | Màu dây gợi ý | Chân trên Module Relay Đen (`GND \| IN1 \| VCC`) |
| :--- | :--- | :--- |
| **`5V`** | Đỏ | **`VCC`** (ngoài cùng bên phải) |
| **`GPIO 4`** | Xanh dương | **`IN1`** (chân ở **GIỮA**) |
| **`GND`** | Đen | **`GND`** (ngoài cùng bên trái) |

### 2.2. ESP32-C3 SuperMini ↔ Mic Thu Đa Hướng I2S **INMP441**

| Chân trên INMP441 | Màu dây gợi ý | Chân trên ESP32-C3 SuperMini | Ghi chú quan trọng |
| :--- | :--- | :--- | :--- |
| **`VDD`** | Đỏ / Cam | **`3V3`** | **BẮT BUỘC 3.3V** (KHÔNG cắm 5V — cháy chip! Chia dây 3V3 chung với ST7789) |
| **`GND`** | Đen | **`GND`** | Nối vào **GND chung** (đã nhường `GPIO 1` cho `SDA` màn hình ST7789) |
| **`L/R`** | Nâu / Xám | **`GND`** | Nối vào **GND chung** chọn kênh **Left (Mono)** (đã nhường `GPIO 0` cho `SCL` ST7789) |
| **`SCK`** | Vàng | **`GPIO 5`** | I2S Bit Clock (`BCLK`) |
| **`WS`** | Xanh lá | **`GPIO 6`** | I2S Word Select (`LRCLK`, 16 kHz) |
| **`SD`** | Tím / Trắng | **`GPIO 7`** | I2S Serial Data Out (`DOUT → DIN`) |

### 2.3. ESP32-C3 SuperMini ↔ Mạch Khuếch Đại Âm Thanh I2S **MAX98357A** + Loa

| Chân trên MAX98357A | Nối tới ESP32-C3 SuperMini | Ghi chú quan trọng |
| :--- | :--- | :--- |
| **`LRC`** | **`GPIO 20`** *(chân `RX`)* | I2S TX Word Select (`16 kHz`, tách kênh TX độc lập trên `I2S0`) |
| **`BCLK`** | **`GPIO 10`** | I2S TX Bit Clock |
| **`DIN`** | **`GPIO 3`** | I2S TX Data Out |
| **`GAIN`** | **Để trống** | Mặc định 9 dB (tiếng rõ, đỡ sụt áp USB) |
| **`SD`** | **Để trống** | Mặc định bật mono trộn `(L+R)/2` |
| **`GND`** | **`GND` thật** *(chung Relay)* | **KHÔNG dùng GPIO làm GND ảo** |
| **`Vin`** | **`5V`** *(chung Relay)* | Cọc domino xanh trên đầu mạch: **`-`** (Đen), **`+`** (Đỏ) nối loa 4Ω/8Ω |

### 2.4. ESP32-C3 SuperMini ↔ Màn Hình Màu IPS 1.3" 240×240 **ST7789** (7 chân, không CS)

| Chân trên ST7789 (từ trên xuống) | Màu dây gợi ý | Chân trên ESP32-C3 SuperMini | Ghi chú quan trọng |
| :--- | :--- | :--- | :--- |
| **`GND`** | Đen | **`GND`** | Nối chung thanh `GND` với ESP32-C3, Relay, INMP441, MAX98357A |
| **`VCC`** | Đỏ | **`3V3`** | **BẮT BUỘC 3.3V** (chia chung `3V3` với INMP441, KHÔNG cắm `5V`) |
| **`SCL`** | Vàng | **`GPIO 0`** | SPI2 Clock (`SCLK`, chạy SPI Mode 3 @ 20 MHz) |
| **`SDA`** | Xanh lá | **`GPIO 1`** | SPI2 Data (`MOSI`) |
| **`RES`** | Trắng | **`GPIO 21`** *(chân `TX`)* | Reset cứng cho màn hình ST7789 (an toàn, không đụng strapping boot) |
| **`DC`** | Xanh dương | **`GPIO 2`** | Chọn Data/Command (ngõ vào CMOS trở kháng cao, an toàn boot) |
| **`BLK`** | Cam | **`3V3`** *(hoặc để trống)* | Đèn nền sáng 100%; có thể tắt/bật hiển thị qua nút trên Web / MQTT |

> 🔇 **Chuỗi xử lý âm thanh & chống ồn 2 tầng cho Mic đa hướng INMP441:**
> 1. **Trên ESP32-C3 (`main/mic_inmp441.c`):** Lọc thông cao Butterworth bậc 2 (`90 Hz`) + Notch hẹp (`50 Hz`, Q=12 triệt ù điện AC 220V) + Digital AGC có khóa nền nhiễu + Smart VAD (RMS + ZCR + pre-roll 300ms + chặn tiếng *"tạch"* relay 380ms) → stream HTTP/1.1 chunked PCM16 LE 16 kHz thời gian thực.
> 2. **Trên AI Server & Trình duyệt (`audio_features.py` / `browser_ai.js`):** Lọc băng thông giọng nói (`85 Hz – 7400 Hz` + Notch `50 Hz`) + Khử nhiễu quang phổ **Adaptive Spectral Wiener** (làm mượt thời gian-tần số triệt musical noise) + Cắt khoảng lặng thích nghi theo noise floor + Chuẩn hóa Soft-RMS Limiter + CRNN 19 lớp 3 miền đã fine-tune trên dữ liệu vang phòng & nhiễu quạt/điện 50Hz.

```text
Phích cắm 220V AC
 ├── Dây 1 (Dây nóng L - Đỏ)   ──────────► Cọc [NO]  (Thường mở) trên Relay
 │                                          Cọc [COM] (Giữa)      ──────────► Chân 1 Đui Đèn AC
 │                                          Cọc [NC]  (Thường đóng) -> ĐỂ TRỐNG
 └── Dây 2 (Dây nguội N - Đen) ─────────────────────────────────────────────► Chân 2 Đui Đèn AC
```

> ⚠️ **CẢNH BÁO AN TOÀN ĐIỆN 220V AC:** Luôn test không tải trước (nghe relay đóng ngắt *"tạch – tạch"*). Tuyệt đối không đấu cả 2 dây L và N vào `COM`/`NO`.

---

## 3. Quy Trình Chạy Nhanh (ESP BLE Prov trước → Điều khiển MQTT & AI Giọng Nói)

Nhấn đúp vào **`C:\HuaKhanhDuy\IoT\run_ex01.bat`** (hoặc chạy riêng Web & AI Local qua **`Ex01_Relay_MQTT\open_web.bat`**).

1. **Bước 1 — Quét QR bằng app ESP BLE Prov:**
   - Mở app **ESP BLE Prov** trên điện thoại → quét mã QR hiện trên cửa sổ Serial Monitor (`PROV_xxxxxx`, Username: `wifiprov`, PoP: `abcd1234`) → chọn **Wi-Fi 2.4GHz** và nhập mật khẩu.
2. **Bước 2 — Điều khiển đèn AC bằng Nút bấm hoặc Giọng nói 3 miền Local:**
   - Truy cập `http://localhost:8186` (tự động mở sẵn).
   - Khi thấy **🟢 ESP32: Online**, bạn có thể bấm nút trực tiếp hoặc nói câu tiếng Việt bất kỳ (3 miền Bắc – Trung – Nam) / test file `.mp3` để bật/tắt đèn AC qua MQTT.
3. **Bước 3 — Tự thu lại giọng của bạn & Train lại Model Local:**
   - Chuyển sang tab **`🧠 Dataset .MP3 & Train lại`** → bấm **🔴 Ghi âm 3.5s → Lưu `.mp3`**, **⬆️ Upload `.mp3`** hoặc **✨ Tạo `.mp3` Local (Bắc / Trung / Nam)** → bấm **🚀 Train lại Model**.

---

## 4. Thông Số MQTT

- **MQTT Broker:** `broker.emqx.io` (TCP `1883`, WebSocket TLS `8084`)
- **Topic lệnh (Publish):** `/huakhanhduy/ex01/relay/cmd` (`ON`, `OFF`, `TOGGLE`, `STATUS`)
- **Topic trạng thái (Subscribe):** `/huakhanhduy/ex01/relay/state` (`ON` / `OFF`, retained)
- **Topic Online (Subscribe):** `/huakhanhduy/ex01/relay/online` (`online` / `offline`, LWT)
- **Topic tự động đồng bộ IP AI Server:** `/huakhanhduy/ex01/voice/server` (`{"host":"<LAN_IP>","port":8186}`, retained) + UDP Discovery LAN port `8187`
- **Topic điều khiển / trạng thái Mic INMP441:** `/huakhanhduy/ex01/mic/cmd` (`ENABLE`, `DISABLE`, `SENS:LOW|BALANCED|HIGH`) & `/huakhanhduy/ex01/mic/state`
- **Topic điều khiển / trạng thái Loa MAX98357A:** `/huakhanhduy/ex01/speaker/cmd` (`ENABLE`, `DISABLE`, `VOL:20..100`, `TEST`, `CHIME`, `STOP`, `PLAY:<path>`) & `/huakhanhduy/ex01/speaker/state`
- **Topic điều khiển / trạng thái Màn hình IPS ST7789 (Chibi AI & Ảnh tải lên):** `/huakhanhduy/ex01/display/cmd` (`EMOTION:<name>`, `INTENT:<intent>`, `URL:<path>`, `AUTO:1|0`, `ON`, `OFF`, `ROT:0|90|180|270`, `INVERT:1|0`, `STATUS`) & `/huakhanhduy/ex01/display/state`
