/**
 * Vietnamese Natural-Language Voice Timer Parser & Piper TTS Token Builder
 * cho trợ lý ảo Dy bé bỏng (Ex01 ESP32-C3 MQTT Relay).
 *
 * Lưu ý kỹ thuật: Không dùng `\b` của RegExp JS với chữ có dấu tiếng Việt
 * (vì JS `\b` chỉ nhận diện ASCII [A-Za-z0-9_], sẽ trượt trên `đèn`, `mở`, `đóng`, `giờ`, `nữa`...).
 * Toàn bộ phép khớp từ sử dụng chuỗi đệm khoảng trắng `pad(s) = " " + s + " "` -> chuẩn 100% Unicode!
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.VoiceTimerParser = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const UNIT_WORDS = {
    "không": 0, "linh": 0, "lẻ": 0,
    "một": 1, "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4, "tư": 4,
    "năm": 5, "lăm": 5, "nhăm": 5,
    "sáu": 6,
    "bảy": 7, "bẩy": 7,
    "tám": 8,
    "chín": 9,
  };

  const TENS_WORDS = {
    "hai": 20, "ba": 30, "bốn": 40, "tư": 40, "năm": 50,
    "sáu": 60, "bảy": 70, "bẩy": 70, "tám": 80, "chín": 90,
  };

  function pad(s) {
    return " " + s + " ";
  }

  function hasAnyPhrase(paddedStr, phrases) {
    for (let i = 0; i < phrases.length; i++) {
      if (paddedStr.indexOf(" " + phrases[i] + " ") !== -1) return true;
    }
    return false;
  }

  function normalizeText(raw) {
    let s = String(raw || "").normalize("NFC").toLowerCase().trim();
    // Chuẩn hóa dấu phẩy thập phân trước đơn vị: "1,5 tiếng" -> "1.5 tiếng" (trước khi xóa dấu phẩy)
    s = s.replace(/(\d+),(\d+)\s*(tiếng|giờ|phút)/g, "$1.$2 $3");
    s = s.replace(/[?!,;()[\]{}"""'']/g, " ");
    // Chuẩn hóa biến thể dấu & chính tả thường gặp từ nhận dạng giọng nói
    s = s.replace(/(^|\s)huỷ(?=\s|$)/g, "$1hủy").replace(/(^|\s)xoá(?=\s|$)/g, "$1xóa");
    s = s.replace(/(^|\s)hàng ngày(?=\s|$)/g, "$1hằng ngày");
    s = s.replace(/(^|\s)bẩy(?=\s|$)/g, "$1bảy");
    // Chuẩn hóa dạng viết tắt: 18h30, 6h, 18g30, 5p, 10s
    s = s.replace(/(\d{1,2})\s*[hg]\s*(\d{1,2})(?=\s|$)/g, "$1 giờ $2");
    s = s.replace(/(\d{1,2})\s*[hg](?=\s|$)/g, "$1 giờ");
    s = s.replace(/(\d+)\s*p(?=\s|$)/g, "$1 phút");
    s = s.replace(/(\d+)\s*s(?=\s|$)/g, "$1 giây");
    s = s.replace(/\s+/g, " ").trim();
    return s;
  }

  /**
   * Chuyển cụm số đọc tiếng Việt (0..180) thành chữ số, giữ nguyên từ ngữ không phải số.
   */
  function replaceVietnameseNumbers(text) {
    const tokens = text.split(" ").filter(Boolean);
    const out = [];
    const TIME_CONTEXT_AFTER = new Set([
      "giờ", "tiếng", "phút", "giây", "rưỡi", "kém", "sáng", "trưa", "chiều", "tối", "đêm", "khuya",
    ]);
    const TIME_CONTEXT_BEFORE = new Set([
      "sau", "lúc", "giờ", "tiếng", "phút", "kém", "hẹn", "linh", "lẻ", "khoảng", "tầm", "trong", "thêm",
    ]);
    const NON_NUM_AFTER_NAM = new Set(["nay", "ngoái", "sau", "tới", "kia", "2025", "2026", "2027", "mới", "học"]);

    let i = 0;
    while (i < tokens.length) {
      const t0 = tokens[i];
      const t1 = tokens[i + 1] || "";
      const t2 = tokens[i + 2] || "";
      const prev = out.length ? out[out.length - 1] : "";

      if (t0 === "năm" && NON_NUM_AFTER_NAM.has(t1)) {
        out.push(t0);
        i += 1;
        continue;
      }
      if (t0 === "một" && ["chút", "xíu", "cái", "lát", "lần", "đèn", "bóng"].includes(t1)) {
        out.push(t0);
        i += 1;
        continue;
      }

      // 1. "một trăm [hai mươi]"
      if (t0 === "một" && t1 === "trăm") {
        let val = 100;
        let adv = 2;
        const r1 = tokens[i + 2] || "";
        const r2 = tokens[i + 3] || "";
        const r3 = tokens[i + 4] || "";
        if (r1 === "mười") {
          val += 10;
          adv += 1;
          if (r2 in UNIT_WORDS && r2 !== "không") {
            val += UNIT_WORDS[r2];
            adv += 1;
          }
        } else if (r1 in TENS_WORDS && r2 === "mươi") {
          val += TENS_WORDS[r1];
          adv += 2;
          if (r3 in UNIT_WORDS && r3 !== "không") {
            val += UNIT_WORDS[r3];
            adv += 1;
          }
        } else if ((r1 === "linh" || r1 === "lẻ") && r2 in UNIT_WORDS) {
          val += UNIT_WORDS[r2];
          adv += 2;
        }
        out.push(String(val));
        i += adv;
        continue;
      }

      // 2. "hai/ba/bốn/năm/... mươi [mốt/hai/.../lăm]"
      if (t0 in TENS_WORDS && t1 === "mươi") {
        let val = TENS_WORDS[t0];
        let adv = 2;
        if (t2 in UNIT_WORDS && t2 !== "không" && t2 !== "linh" && t2 !== "lẻ") {
          if (!(t2 === "năm" && NON_NUM_AFTER_NAM.has(tokens[i + 3] || ""))) {
            val += UNIT_WORDS[t2];
            adv = 3;
          }
        }
        out.push(String(val));
        i += adv;
        continue;
      }

      // 3. "mười [một/hai/.../lăm]"
      if (t0 === "mười") {
        let val = 10;
        let adv = 1;
        if (t1 in UNIT_WORDS && t1 !== "không" && t1 !== "linh" && t1 !== "lẻ") {
          if (!(t1 === "năm" && NON_NUM_AFTER_NAM.has(t2))) {
            val += UNIT_WORDS[t1];
            adv = 2;
          }
        }
        out.push(String(val));
        i += adv;
        continue;
      }

      // 4. Dạng rút gọn tự nhiên: "hai hai giờ", "hai ba giờ", "hai lăm phút", "bốn lăm phút"
      if (
        t0 in TENS_WORDS &&
        t1 in UNIT_WORDS &&
        t1 !== "không" &&
        t1 !== "linh" &&
        t1 !== "lẻ" &&
        (TIME_CONTEXT_AFTER.has(t2) || TIME_CONTEXT_BEFORE.has(prev) || /^\d+$/.test(prev) || t2 === "")
      ) {
        const val = TENS_WORDS[t0] + UNIT_WORDS[t1];
        if (val <= 59) {
          out.push(String(val));
          i += 2;
          continue;
        }
      }

      // 5. "linh năm" / "lẻ năm" / "không năm" sau "giờ"
      if ((t0 === "linh" || t0 === "lẻ" || t0 === "không") && t1 in UNIT_WORDS && t1 !== "không") {
        if (prev === "giờ" || /^\d+$/.test(prev)) {
          out.push(String(UNIT_WORDS[t1]));
          i += 2;
          continue;
        }
      }

      // 6. Số đơn 0..9 trong ngữ cảnh thời gian
      if (t0 in UNIT_WORDS && t0 !== "linh" && t0 !== "lẻ") {
        const hasTimeCtx =
          TIME_CONTEXT_AFTER.has(t1) ||
          TIME_CONTEXT_BEFORE.has(prev) ||
          (t0 === "một" && t1 === "tiếng") ||
          tokens.length <= 3;
        if (hasTimeCtx) {
          out.push(String(UNIT_WORDS[t0]));
          i += 1;
          continue;
        }
      }

      out.push(t0);
      i += 1;
    }

    return out.join(" ");
  }

  function detectAction(s) {
    const cleaned = pad(s)
      .replace(/ tắt (hết |toàn bộ |tất cả )?(lịch )?hẹn( giờ)? /g, " ")
      .replace(/ tắt (hết )?lịch /g, " ");

    const onWords = ["bật", "mở", "thắp", "kích hoạt", "sáng đèn", "cấp điện", "cho sáng"];
    const offWords = ["tắt", "đóng", "ngắt", "dập", "hạ đèn", "cắt điện", "ngừng đèn"];

    let lastOn = -1;
    for (const w of onWords) {
      const idx = cleaned.lastIndexOf(" " + w + " ");
      if (idx > lastOn) lastOn = idx;
    }
    let lastOff = -1;
    for (const w of offWords) {
      const idx = cleaned.lastIndexOf(" " + w + " ");
      if (idx > lastOff) lastOff = idx;
    }

    if (lastOn >= 0 && lastOff < 0) return "ON";
    if (lastOff >= 0 && lastOn < 0) return "OFF";
    if (lastOn >= 0 && lastOff >= 0) return lastOn > lastOff ? "ON" : "OFF";
    return null;
  }

  function detectCancel(s) {
    const p = pad(s);
    const cancelPhrases = [
      "hủy", "xóa", "bỏ", "dừng", "ngừng", "dẹp",
      "không hẹn", "khỏi hẹn", "đừng hẹn",
      "tắt hết hẹn", "tắt lịch hẹn", "tắt hẹn giờ", "tắt hẹn",
      "hủy toàn bộ",
    ];
    if (!hasAnyPhrase(p, cancelPhrases)) return null;
    if (!hasAnyPhrase(p, ["hẹn", "lịch", "hẹn giờ", "lịch hẹn"])) return null;

    const stripped = p
      .replace(/ tắt (hết |toàn bộ |tất cả )?(lịch )?hẹn( giờ)? /g, " ")
      .replace(/ tắt (hết )?lịch /g, " ");

    const mentionsOn = hasAnyPhrase(stripped, ["bật", "mở"]);
    const mentionsOff = hasAnyPhrase(stripped, ["tắt", "đóng", "ngắt"]);

    let targetAction = "ALL";
    if (mentionsOn && !mentionsOff) targetAction = "ON";
    else if (mentionsOff && !mentionsOn) targetAction = "OFF";
    return { type: "cancel", targetAction };
  }

  function detectListTimers(s) {
    const p = pad(s);
    const askVerbs = ["xem", "kiểm tra", "check", "đọc", "báo", "có", "còn", "đang có"];
    const hasTimerNoun = hasAnyPhrase(p, ["lịch hẹn", "hẹn giờ", "lịch bật", "lịch tắt"]);
    const hasSpecificTime = / (sau \d+|lúc \d+|\d+ (phút|giây|tiếng|giờ)) /.test(p);
    if (hasAnyPhrase(p, askVerbs) && hasTimerNoun && !hasSpecificTime) {
      return { type: "list" };
    }
    return null;
  }

  function detectRepeatDaily(s) {
    return hasAnyPhrase(pad(s), ["hằng ngày", "mỗi ngày", "ngày nào cũng", "lặp lại", "định kỳ"]);
  }

  function resolveClockHour(rawHour, rawMin, period, nowDate) {
    let h = rawHour;
    const m = rawMin;
    if (h < 0 || h > 24 || m < 0 || m > 59) return null;
    if (h === 24) h = 0;

    if (period === "sáng" || period === "am") {
      if (h === 12) h = 0;
    } else if (period === "trưa") {
      if (h >= 1 && h <= 3) h += 12;
    } else if (period === "chiều") {
      if (h >= 1 && h <= 7) h += 12;
    } else if (period === "tối") {
      if (h === 12) h = 0;
      else if (h >= 1 && h <= 11) h += 12;
    } else if (period === "đêm" || period === "khuya") {
      if (h === 12) h = 0;
      else if (h >= 6 && h <= 11) h += 12;
    } else if (period === "pm") {
      if (h >= 1 && h <= 11) h += 12;
    } else if (h >= 1 && h <= 11) {
      const now = nowDate instanceof Date ? nowDate : new Date();
      const nowTotalMin = now.getHours() * 60 + now.getMinutes();
      const candAM = h * 60 + m;
      const candPM = (h + 12) * 60 + m;
      const deltaAM = candAM > nowTotalMin ? candAM - nowTotalMin : candAM + 1440 - nowTotalMin;
      const deltaPM = candPM > nowTotalMin ? candPM - nowTotalMin : candPM + 1440 - nowTotalMin;
      if (deltaPM < deltaAM) {
        h += 12;
      }
    }

    if (h < 0 || h > 23) return null;
    return {
      hour: h,
      minute: m,
      time_hm: String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0"),
    };
  }

  function extractTimeSpec(s, nowDate) {
    const p = pad(s);
    const hasCountdownCue = hasAnyPhrase(p, ["sau", "nữa", "thêm", "tiếng", "giây", "nửa tiếng", "nửa phút"]);
    const hasClockCue =
      hasAnyPhrase(p, ["lúc", "vào lúc", "đúng", "sáng", "trưa", "chiều", "tối", "đêm", "khuya", "kém", "am", "pm"]) ||
      / \d{1,2}:\d{2} /.test(p);

    // -----------------------------------------------------------------------
    // A. ĐẾM NGƯỢC RÕ RÀNG (tiếng / nửa tiếng / nửa phút / sau X giờ / X giờ nữa)
    // -----------------------------------------------------------------------
    if (p.indexOf(" nửa tiếng ") !== -1) {
      return { kind: "countdown", duration_sec: 1800, minutes: 30 };
    }
    if (p.indexOf(" nửa phút ") !== -1) {
      return { kind: "countdown", duration_sec: 30, minutes: 0.5 };
    }

    let m = p.match(/ (\d+) tiếng rưỡi /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Number(m[1]) * 3600 + 1800));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
    }

    m = p.match(/ (\d+\.\d+) tiếng /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Math.round(parseFloat(m[1]) * 3600)));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
    }

    m = p.match(/ (\d+) tiếng(?: (\d+)(?: phút)?)? /);
    if (m) {
      const hrs = Number(m[1]);
      const mins = m[2] ? Number(m[2]) : 0;
      const sec = Math.max(3, Math.min(86400, hrs * 3600 + mins * 60));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
    }

    if (hasCountdownCue && !hasClockCue) {
      m = p.match(/ (\d+) giờ rưỡi /);
      if (m) {
        const sec = Math.max(3, Math.min(86400, Number(m[1]) * 3600 + 1800));
        return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
      }
      m = p.match(/ (\d+) giờ (\d+) phút /);
      if (m) {
        const sec = Math.max(3, Math.min(86400, Number(m[1]) * 3600 + Number(m[2]) * 60));
        return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
      }
      m = p.match(/ sau (\d+) giờ /) || p.match(/ (\d+) giờ nữa /);
      if (m) {
        const sec = Math.max(3, Math.min(86400, Number(m[1]) * 3600));
        return { kind: "countdown", duration_sec: sec, minutes: Math.round(sec / 60) };
      }
    }

    // -----------------------------------------------------------------------
    // B. GIỜ CỤ THỂ (CLOCK: HH:MM, X giờ kém Y, X giờ rưỡi, X giờ Y phút)
    // -----------------------------------------------------------------------
    m = p.match(/ (\d{1,2}):(\d{2})(?: (sáng|trưa|chiều|tối|đêm|khuya|am|pm))? /);
    if (m) {
      const resolved = resolveClockHour(Number(m[1]), Number(m[2]), m[3] || "", nowDate);
      if (resolved) return { kind: "clock", ...resolved };
    }

    m = p.match(/ (\d{1,2}) giờ kém (\d{1,2})(?: phút)?(?: (sáng|trưa|chiều|tối|đêm|khuya|am|pm))? /);
    if (m) {
      const baseH = Number(m[1]);
      const minusM = Number(m[2]);
      if (baseH >= 0 && baseH <= 24 && minusM >= 1 && minusM <= 59) {
        const resolvedBase = resolveClockHour(baseH, 0, m[3] || "", nowDate);
        if (resolvedBase) {
          let totalMin = resolvedBase.hour * 60 - minusM;
          if (totalMin < 0) totalMin += 1440;
          const fh = Math.floor(totalMin / 60) % 24;
          const fm = totalMin % 60;
          return {
            kind: "clock",
            hour: fh,
            minute: fm,
            time_hm: String(fh).padStart(2, "0") + ":" + String(fm).padStart(2, "0"),
          };
        }
      }
    }

    m = p.match(/ (\d{1,2}) giờ rưỡi(?: (sáng|trưa|chiều|tối|đêm|khuya|am|pm))? /);
    if (m) {
      const resolved = resolveClockHour(Number(m[1]), 30, m[2] || "", nowDate);
      if (resolved) return { kind: "clock", ...resolved };
    }

    m = p.match(/ (\d{1,2}) giờ(?: (?:linh |lẻ )?(\d{1,2})(?: phút)?)?(?: (sáng|trưa|chiều|tối|đêm|khuya|am|pm))? /);
    if (m) {
      const rawH = Number(m[1]);
      const rawM = m[2] !== undefined ? Number(m[2]) : 0;
      const period = m[3] || "";
      const resolved = resolveClockHour(rawH, rawM, period, nowDate);
      if (resolved) return { kind: "clock", ...resolved };
    }

    // -----------------------------------------------------------------------
    // C. ĐẾM NGƯỢC PHÚT / GIÂY
    // -----------------------------------------------------------------------
    m = p.match(/ (\d+) phút rưỡi /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Number(m[1]) * 60 + 30));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round((sec / 60) * 100) / 100 };
    }

    m = p.match(/ (\d+) phút (\d+) giây /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Number(m[1]) * 60 + Number(m[2])));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round((sec / 60) * 100) / 100 };
    }

    m = p.match(/ (\d+\.\d+) phút /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Math.round(parseFloat(m[1]) * 60)));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round((sec / 60) * 100) / 100 };
    }

    m = p.match(/ (\d+) phút /);
    if (m) {
      const mins = Math.max(1, Math.min(1440, Number(m[1])));
      return { kind: "countdown", duration_sec: mins * 60, minutes: mins };
    }

    m = p.match(/ (\d+) giây /);
    if (m) {
      const sec = Math.max(3, Math.min(86400, Number(m[1])));
      return { kind: "countdown", duration_sec: sec, minutes: Math.round((sec / 60) * 100) / 100 };
    }

    return null;
  }

  /**
   * Kiểm tra nhanh xem đoạn lời nói có mang dấu hiệu hẹn giờ hay không
   * (dùng để chặn CRNN không bật/tắt đèn ngay lập tức khi người dùng đang nói lệnh hẹn giờ).
   */
  function hasTimerSignal(rawText) {
    const s = replaceVietnameseNumbers(normalizeText(rawText));
    if (!s) return false;
    const p = pad(s);
    if (
      hasAnyPhrase(p, [
        "hẹn giờ", "hẹn bật", "hẹn mở", "hẹn tắt", "hẹn đóng",
        "đặt lịch", "lịch hẹn", "hủy hẹn", "xóa hẹn", "tắt hết hẹn",
        "nửa tiếng", "nửa phút",
      ])
    ) {
      return true;
    }
    if (/ (sau \d+|\d+ (giây|phút|tiếng)( nữa| sau)?) /.test(p)) {
      return true;
    }
    if (/ (lúc \d{1,2} giờ|lúc \d{1,2}:\d{2}|\d{1,2} giờ (rưỡi|kém|sáng|trưa|chiều|tối|đêm|khuya|\d{1,2})) /.test(p)) {
      return true;
    }
    return false;
  }

  /**
   * Phân tích câu lệnh hẹn giờ tiếng Việt đầy đủ.
   */
  function parseVietnameseTimerCommand(rawText, opts = {}) {
    const awaitingTime = Boolean(opts.awaitingTime);
    const fallbackAction = opts.fallbackAction === "ON" || opts.fallbackAction === "OFF" ? opts.fallbackAction : null;
    const nowDate = opts.now instanceof Date ? opts.now : new Date();

    const norm = normalizeText(rawText);
    if (!norm) return null;
    const s = replaceVietnameseNumbers(norm);
    const p = pad(s);

    // 1. Khi đang chờ người dùng trả lời thời gian (follow-up)
    if (awaitingTime) {
      const timeCandidate = extractTimeSpec(s, nowDate);
      if (!timeCandidate && hasAnyPhrase(p, ["thôi", "hủy", "bỏ", "không hẹn", "khỏi", "dừng lại", "quên đi"])) {
        return { type: "abort", rawText: norm };
      }
      if (timeCandidate) {
        const action = detectAction(s) || fallbackAction;
        if (action) {
          const repeat_daily = timeCandidate.kind === "clock" ? detectRepeatDaily(s) : false;
          return {
            type: "set",
            action,
            kind: timeCandidate.kind,
            duration_sec: timeCandidate.duration_sec,
            minutes: timeCandidate.minutes,
            time_hm: timeCandidate.time_hm,
            hour: timeCandidate.hour,
            minute: timeCandidate.minute,
            repeat_daily,
            rawText: norm,
          };
        }
      }
      return null;
    }

    // 2. Hủy lịch hẹn giờ
    const cancelRes = detectCancel(s);
    if (cancelRes) {
      return { ...cancelRes, rawText: norm };
    }

    // 3. Xem lịch hẹn giờ
    const listRes = detectListTimers(s);
    if (listRes) {
      return { ...listRes, rawText: norm };
    }

    // 4. Đặt lịch hẹn giờ bật / tắt đèn
    const hasExplicitSchedule = hasAnyPhrase(p, [
      "hẹn giờ", "hẹn bật", "hẹn mở", "hẹn tắt", "hẹn đóng",
      "hẹn đèn", "đặt lịch", "tự động bật", "tự động tắt", "hẹn",
    ]);
    const action = detectAction(s) || fallbackAction;
    const timeSpec = extractTimeSpec(s, nowDate);
    const mentionsLamp = hasAnyPhrase(p, ["đèn", "bóng", "bóng đèn", "điện", "công tắc"]);

    if (timeSpec && action) {
      const validTrigger = hasExplicitSchedule || mentionsLamp || Boolean(fallbackAction);
      if (validTrigger) {
        const repeat_daily = timeSpec.kind === "clock" ? detectRepeatDaily(s) : false;
        return {
          type: "set",
          action,
          kind: timeSpec.kind,
          duration_sec: timeSpec.duration_sec,
          minutes: timeSpec.minutes,
          time_hm: timeSpec.time_hm,
          hour: timeSpec.hour,
          minute: timeSpec.minute,
          repeat_daily,
          rawText: norm,
        };
      }
    }

    // 5. Đã nói hẹn bật/tắt đèn nhưng chưa nói thời gian -> hỏi tiếp!
    if (hasExplicitSchedule && action && !timeSpec) {
      return {
        type: "ask_time",
        action,
        rawText: norm,
      };
    }

    return null;
  }

  function formatCountdownTitle(durationSec) {
    const sec = Math.max(1, Math.round(Number(durationSec || 60)));
    if (sec < 60) return `Sau ${sec} giây`;
    if (sec % 60 === 0) {
      const mins = sec / 60;
      if (mins >= 60 && mins % 60 === 0) return `Sau ${mins / 60} tiếng`;
      if (mins >= 60) return `Sau ${Math.floor(mins / 60)} tiếng ${mins % 60} phút`;
      return `Sau ${mins} phút`;
    }
    const mins = Math.floor(sec / 60);
    const remS = sec % 60;
    if (mins >= 60) {
      const hrs = Math.floor(mins / 60);
      const remM = mins % 60;
      return `Sau ${hrs}g ${remM}p ${remS}s`;
    }
    return `Sau ${mins} phút ${remS} giây`;
  }

  function buildTimerConfirmSpeech(timerSpec) {
    const isOn = timerSpec.action === "ON";
    const actText = isOn ? "bật đèn" : "tắt đèn";

    if (timerSpec.kind === "countdown") {
      const totalSec = Math.max(3, Math.round(Number(timerSpec.duration_sec || (timerSpec.minutes || 1) * 60)));
      const prefixToken = isOn ? "p_set_timer_on_after.mp3" : "p_set_timer_off_after.mp3";
      const tokens = [prefixToken];
      let text = "";

      if (totalSec < 60) {
        text = `Ok nè! Đã hẹn ${actText} sau ${totalSec} giây nha!`;
        tokens.push(`num_${totalSec}.mp3`, "p_sec_nha.mp3");
      } else if (totalSec % 60 === 0) {
        const mins = totalSec / 60;
        const hrs = Math.floor(mins / 60);
        const remM = mins % 60;
        if (hrs > 0 && remM === 0) {
          text = `Ok nè! Đã hẹn ${actText} sau ${hrs} tiếng nha!`;
          tokens.push(`num_${Math.min(59, hrs)}.mp3`, "p_tieng_nha.mp3");
        } else if (hrs > 0) {
          text = `Ok nè! Đã hẹn ${actText} sau ${hrs} tiếng ${remM} phút nha!`;
          tokens.push(`num_${Math.min(59, hrs)}.mp3`, "p_tieng.mp3", `num_${remM}.mp3`, "p_min_nha.mp3");
        } else {
          text = `Ok nè! Đã hẹn ${actText} sau ${mins} phút nha!`;
          tokens.push(`num_${mins}.mp3`, "p_min_nha.mp3");
        }
      } else {
        const mins = Math.floor(totalSec / 60);
        const remS = totalSec % 60;
        if (mins < 60) {
          text = `Ok nè! Đã hẹn ${actText} sau ${mins} phút ${remS} giây nha!`;
          tokens.push(`num_${mins}.mp3`, "p_min.mp3", `num_${remS}.mp3`, "p_sec_nha.mp3");
        } else {
          const hrs = Math.floor(mins / 60);
          const remM = mins % 60;
          text = `Ok nè! Đã hẹn ${actText} sau ${hrs} tiếng ${remM} phút nha!`;
          tokens.push(`num_${Math.min(59, hrs)}.mp3`, "p_tieng.mp3", `num_${remM}.mp3`, "p_min_nha.mp3");
        }
      }
      return { text, tokens };
    }

    const parts = String(timerSpec.time_hm || "18:00").split(":");
    const h = Math.max(0, Math.min(23, Number(parts[0] || 0)));
    const m = Math.max(0, Math.min(59, Number(parts[1] || 0)));
    const daily = Boolean(timerSpec.repeat_daily);
    const hmStr = `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
    const prefixToken = isOn ? "p_set_timer_on_at.mp3" : "p_set_timer_off_at.mp3";
    const tokens = [prefixToken, `num_${h}.mp3`];

    if (m === 0) {
      if (daily) {
        tokens.push("p_hour.mp3", "p_daily_nha.mp3");
      } else {
        tokens.push("p_hour_nha.mp3");
      }
    } else {
      tokens.push("p_hour.mp3", `num_${m}.mp3`);
      if (daily) {
        tokens.push("p_min.mp3", "p_daily_nha.mp3");
      } else {
        tokens.push("p_min_nha.mp3");
      }
    }

    const text = daily
      ? `Ok nè! Đã hẹn ${actText} lúc ${hmStr} hằng ngày nha!`
      : `Ok nè! Đã hẹn ${actText} lúc ${hmStr} nha!`;
    return { text, tokens };
  }

  return {
    normalizeText,
    replaceVietnameseNumbers,
    hasTimerSignal,
    parseVietnameseTimerCommand,
    formatCountdownTitle,
    buildTimerConfirmSpeech,
  };
});
