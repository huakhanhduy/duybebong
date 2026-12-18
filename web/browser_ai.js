/**
 * Ex01 On-Device Browser AI Voice Engine (VietnameseVoiceCommandCRNN + ONNX Runtime Web)
 *
 * Chạy 100% trực tiếp trên trình duyệt điện thoại / máy tính (Android Chrome, iOS Safari, Desktop)
 * KHÔNG cần server Python:
 *   - DSP Log-Mel 64-bin + Delta + Delta-Delta khớp toán học với ai_voice/audio_features.py
 *   - Test-Time Augmentation 3 khung dịch thời gian khớp với ai_voice/model.py
 *   - Suy luận CRNN (2D-CNN + BiGRU + Attentive Pooling) qua ONNX Runtime Web (WASM SIMD)
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BrowserVoiceAI = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DEFAULT_CFG = {
    sample_rate: 16000,
    duration_sec: 3.6,
    target_samples: 57600,
    n_fft: 512,
    win_length: 400,
    hop_length: 200,
    n_mels: 64,
    n_frames: 289,
    fmin: 60.0,
    fmax: 7600.0,
    silence_rms_threshold: 0.0022,
    tta_shift_ratio: 0.05,
  };

  // =========================================================================
  // 1. RADIX-2 FFT (N = 512) & PRECOMPUTED TABLES
  // =========================================================================
  function createFFT(n) {
    const bits = Math.round(Math.log2(n));
    const rev = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
      let x = i;
      let y = 0;
      for (let b = 0; b < bits; b++) {
        y = (y << 1) | (x & 1);
        x >>= 1;
      }
      rev[i] = y;
    }

    const half = n >> 1;
    const cosTable = new Float32Array(half);
    const sinTable = new Float32Array(half);
    for (let i = 0; i < half; i++) {
      const ang = (-2.0 * Math.PI * i) / n;
      cosTable[i] = Math.cos(ang);
      sinTable[i] = Math.sin(ang);
    }

    const re = new Float32Array(n);
    const im = new Float32Array(n);

    return {
      powerSpectrum(frame, outPower) {
        for (let i = 0; i < n; i++) {
          re[i] = frame[rev[i]];
          im[i] = 0.0;
        }
        for (let size = 2; size <= n; size <<= 1) {
          const halfSize = size >> 1;
          const step = n / size;
          for (let i = 0; i < n; i += size) {
            let tableIdx = 0;
            for (let j = i; j < i + halfSize; j++) {
              const k = j + halfSize;
              const wr = cosTable[tableIdx];
              const wi = sinTable[tableIdx];
              const tr = wr * re[k] - wi * im[k];
              const ti = wr * im[k] + wi * re[k];
              re[k] = re[j] - tr;
              im[k] = im[j] - ti;
              re[j] += tr;
              im[j] += ti;
              tableIdx += step;
            }
          }
        }
        const nFreqs = (n >> 1) + 1;
        for (let f = 0; f < nFreqs; f++) {
          outPower[f] = re[f] * re[f] + im[f] * im[f];
        }
      },
      forward(frame, outRe, outIm) {
        for (let i = 0; i < n; i++) {
          re[i] = frame[rev[i]];
          im[i] = 0.0;
        }
        for (let size = 2; size <= n; size <<= 1) {
          const halfSize = size >> 1;
          const step = n / size;
          for (let i = 0; i < n; i += size) {
            let tableIdx = 0;
            for (let j = i; j < i + halfSize; j++) {
              const k = j + halfSize;
              const wr = cosTable[tableIdx];
              const wi = sinTable[tableIdx];
              const tr = wr * re[k] - wi * im[k];
              const ti = wr * im[k] + wi * re[k];
              re[k] = re[j] - tr;
              im[k] = im[j] - ti;
              re[j] += tr;
              im[j] += ti;
              tableIdx += step;
            }
          }
        }
        const nFreqs = (n >> 1) + 1;
        for (let f = 0; f < nFreqs; f++) {
          outRe[f] = re[f];
          outIm[f] = im[f];
        }
      },
      inverseHalf(inRe, inIm, outReal) {
        // Tái tạo đối xứng liên hợp từ nửa phổ (n/2 + 1) -> IFFT trả về miền thời gian thực
        const halfN = n >> 1;
        for (let i = 0; i <= halfN; i++) {
          re[rev[i]] = inRe[i];
          im[rev[i]] = -inIm[i];
        }
        for (let i = 1; i < halfN; i++) {
          const mirror = n - i;
          re[rev[mirror]] = inRe[i];
          im[rev[mirror]] = inIm[i];
        }
        for (let size = 2; size <= n; size <<= 1) {
          const halfSize = size >> 1;
          const step = n / size;
          for (let i = 0; i < n; i += size) {
            let tableIdx = 0;
            for (let j = i; j < i + halfSize; j++) {
              const k = j + halfSize;
              const wr = cosTable[tableIdx];
              const wi = sinTable[tableIdx];
              const tr = wr * re[k] - wi * im[k];
              const ti = wr * im[k] + wi * re[k];
              re[k] = re[j] - tr;
              im[k] = im[j] - ti;
              re[j] += tr;
              im[j] += ti;
              tableIdx += step;
            }
          }
        }
        const invN = 1.0 / n;
        for (let i = 0; i < n; i++) {
          outReal[i] = re[i] * invN;
        }
      },
    };
  }

  function hzToMel(hz) {
    return 2595.0 * Math.log10(1.0 + hz / 700.0);
  }

  function melToHz(mel) {
    return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
  }

  function buildMelFilterbank(sampleRate, nFft, nMels, fmin, fmax) {
    const nFreqs = (nFft >> 1) + 1;
    const fftFreqs = new Float64Array(nFreqs);
    const halfSr = sampleRate / 2.0;
    for (let i = 0; i < nFreqs; i++) {
      fftFreqs[i] = (halfSr * i) / (nFreqs - 1);
    }

    const melMin = hzToMel(fmin);
    const melMax = hzToMel(fmax);
    const hzPoints = new Float64Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) {
      const m = melMin + ((melMax - melMin) * i) / (nMels + 1);
      hzPoints[i] = melToHz(m);
    }

    // Lưu dạng sparse theo từng Mel bin để nhân ma trận siêu nhanh trên điện thoại
    const dense = new Float32Array(nMels * nFreqs);
    const sparse = new Array(nMels);
    for (let m = 0; m < nMels; m++) {
      const fLeft = hzPoints[m];
      const fCenter = hzPoints[m + 1];
      const fRight = hzPoints[m + 2];
      const denomUp = Math.max(1e-9, fCenter - fLeft);
      const denomDown = Math.max(1e-9, fRight - fCenter);
      const enorm = 2.0 / Math.max(1e-9, fRight - fLeft);

      const indices = [];
      const weights = [];
      for (let f = 0; f < nFreqs; f++) {
        const up = (fftFreqs[f] - fLeft) / denomUp;
        const down = (fRight - fftFreqs[f]) / denomDown;
        const tri = Math.max(0.0, Math.min(up, down));
        const w = Math.fround(tri * enorm);
        dense[m * nFreqs + f] = w;
        if (w > 0.0) {
          indices.push(f);
          weights.push(w);
        }
      }
      sparse[m] = {
        indices: Uint16Array.from(indices),
        weights: Float32Array.from(weights),
      };
    }
    return { dense, sparse, nFreqs };
  }

  function buildCenteredHannWindow(nFft, winLength) {
    const win = new Float32Array(nFft);
    const leftPad = (nFft - winLength) >> 1;
    // Khớp torch.hann_window(win_length, periodic=True)
    for (let n = 0; n < winLength; n++) {
      win[leftPad + n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / winLength));
    }
    return win;
  }

  // =========================================================================
  // 2. WAVEFORM PREPROCESSING & NOISE REDUCTION (KHỚP audio_features.py)
  // =========================================================================
  const _DENOISE_FFT = createFFT(512);
  const _DENOISE_HANN = (() => {
    const w = new Float32Array(512);
    for (let i = 0; i < 512; i++) {
      w[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / 511));
    }
    return w;
  })();

  function applyBiquadInPlace(arr, b0, b1, b2, a1, a2) {
    let z1 = 0.0;
    let z2 = 0.0;
    for (let i = 0; i < arr.length; i++) {
      const x = arr[i];
      const y = b0 * x + z1;
      z1 = b1 * x - a1 * y + z2;
      z2 = b2 * x - a2 * y;
      arr[i] = y;
    }
  }

  function applyVoiceBandFilters(wav, sampleRate = 16000) {
    if (wav.length < 16) return wav;
    const out = new Float32Array(wav.length);
    let sum = 0.0;
    for (let i = 0; i < wav.length; i++) {
      const v = Number.isFinite(wav[i]) ? wav[i] : 0.0;
      out[i] = v;
      sum += v;
    }
    const mean = sum / wav.length;
    for (let i = 0; i < wav.length; i++) out[i] -= mean;

    // 1. High-Pass Butterworth bậc 2 @ 85 Hz (cắt DC, gió quạt, ù trầm)
    const w0hp = (2.0 * Math.PI * 85.0) / sampleRate;
    const cosHp = Math.cos(w0hp);
    const alphaHp = Math.sin(w0hp) / (2.0 * Math.SQRT1_2);
    const a0Hp = 1.0 + alphaHp;
    applyBiquadInPlace(
      out,
      ((1.0 + cosHp) * 0.5) / a0Hp,
      -(1.0 + cosHp) / a0Hp,
      ((1.0 + cosHp) * 0.5) / a0Hp,
      (-2.0 * cosHp) / a0Hp,
      (1.0 - alphaHp) / a0Hp
    );

    // 2. Notch hẹp @ 50 Hz (Q=12) triệt nhiễu điện lưới 220V AC
    const w0n = (2.0 * Math.PI * 50.0) / sampleRate;
    const cosN = Math.cos(w0n);
    const alphaN = Math.sin(w0n) / (2.0 * 12.0);
    const a0N = 1.0 + alphaN;
    applyBiquadInPlace(out, 1.0 / a0N, (-2.0 * cosN) / a0N, 1.0 / a0N, (-2.0 * cosN) / a0N, (1.0 - alphaN) / a0N);

    // 3. Low-Pass Butterworth bậc 2 @ 7400 Hz (khi sampleRate = 16000)
    if (7400.0 < sampleRate * 0.49) {
      const w0lp = (2.0 * Math.PI * 7400.0) / sampleRate;
      const cosLp = Math.cos(w0lp);
      const alphaLp = Math.sin(w0lp) / (2.0 * Math.SQRT1_2);
      const a0Lp = 1.0 + alphaLp;
      applyBiquadInPlace(
        out,
        ((1.0 - cosLp) * 0.5) / a0Lp,
        (1.0 - cosLp) / a0Lp,
        ((1.0 - cosLp) * 0.5) / a0Lp,
        (-2.0 * cosLp) / a0Lp,
        (1.0 - alphaLp) / a0Lp
      );
    }
    return out;
  }

  function percentileFloat32(arr, pct) {
    if (!arr.length) return 0.0;
    const sorted = Float32Array.from(arr).sort();
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((pct / 100.0) * (sorted.length - 1))));
    return sorted[idx];
  }

  function spectralWienerDenoise(wav, sampleRate = 16000, oversubtract = 1.35, spectralFloor = 0.14) {
    const n = wav.length;
    const stats = { noiseFloorRms: 0.0, peakRms: 0.0, snrDb: 40.0, speechBandRatio: 1.0, denoised: false };
    if (n < 640) return { wav, stats };

    const nFft = 512;
    const hop = 160;
    const pad = nFft >> 1;
    const nBins = (nFft >> 1) + 1;
    const paddedLen = n + 2 * pad;
    const nFrames = 1 + Math.floor((paddedLen - nFft) / hop);
    if (nFrames < 8) return { wav, stats };

    const yp = new Float32Array(paddedLen);
    for (let i = 0; i < pad; i++) yp[i] = wav[Math.min(n - 1, pad - i)];
    yp.set(wav, pad);
    for (let i = 0; i < pad; i++) yp[pad + n + i] = wav[Math.max(0, n - 2 - i)];

    const specRe = new Float32Array(nFrames * nBins);
    const specIm = new Float32Array(nFrames * nBins);
    const mag2 = new Float32Array(nFrames * nBins);
    const frameRms = new Float32Array(nFrames);
    const speechRatios = new Float32Array(nFrames);
    const frameBuf = new Float32Array(nFft);
    const tmpRe = new Float32Array(nBins);
    const tmpIm = new Float32Array(nBins);

    const binHz = sampleRate / nFft;
    const spLo = Math.max(1, Math.round(150.0 / binHz));
    const spHi = Math.min(nBins - 1, Math.round(3800.0 / binHz));

    for (let f = 0; f < nFrames; f++) {
      const s0 = f * hop;
      let sumSq = 0.0;
      for (let k = 0; k < nFft; k++) {
        const v = yp[s0 + k] * _DENOISE_HANN[k];
        frameBuf[k] = v;
        sumSq += v * v;
      }
      frameRms[f] = Math.sqrt(sumSq / nFft + 1e-12);
      _DENOISE_FFT.forward(frameBuf, tmpRe, tmpIm);

      const off = f * nBins;
      let totE = 1e-12;
      let spE = 0.0;
      for (let b = 0; b < nBins; b++) {
        const r = tmpRe[b];
        const im = tmpIm[b];
        const p = r * r + im * im;
        specRe[off + b] = r;
        specIm[off + b] = im;
        mag2[off + b] = p;
        if (b >= 1) totE += p;
        if (b >= spLo && b <= spHi) spE += p;
      }
      speechRatios[f] = spE / totE;
    }

    const noiseRms = percentileFloat32(frameRms, 15);
    const peakRms = percentileFloat32(frameRms, 95);
    const snrDb = 20.0 * Math.log10((peakRms + 1e-7) / (noiseRms + 1e-7));

    const order = Array.from({ length: nFrames }, (_, i) => i).sort((a, b) => frameRms[a] - frameRms[b]);
    const topK = Math.max(2, Math.floor(0.35 * nFrames));
    let spSum = 0.0;
    for (let i = nFrames - topK; i < nFrames; i++) spSum += speechRatios[order[i]];
    const speechBandRatio = spSum / topK;

    stats.noiseFloorRms = noiseRms;
    stats.peakRms = peakRms;
    stats.snrDb = snrDb;
    stats.speechBandRatio = speechBandRatio;

    if (noiseRms < 0.0012 || snrDb >= 32.0 || peakRms < 1e-4) {
      return { wav, stats };
    }

    let effOver = oversubtract;
    let effFloor = spectralFloor;
    if (snrDb >= 20.0) {
      effOver = Math.min(oversubtract, 0.90);
      effFloor = Math.max(spectralFloor, 0.18);
    } else if (snrDb >= 12.0) {
      effOver = Math.min(oversubtract, 1.25);
      effFloor = Math.max(spectralFloor, 0.13);
    }
    const floorRatio = noiseRms / (peakRms + 1e-7);
    if (floorRatio > 0.45) {
      effOver = Math.min(effOver, 0.75);
      effFloor = Math.max(effFloor, 0.28);
    }

    const kNoise = Math.max(3, Math.floor(0.16 * nFrames));
    const noisePsd = new Float32Array(nBins);
    for (let i = 0; i < kNoise; i++) {
      const off = order[i] * nBins;
      for (let b = 0; b < nBins; b++) noisePsd[b] += mag2[off + b];
    }
    for (let b = 0; b < nBins; b++) noisePsd[b] /= kNoise;

    const outPad = new Float32Array(paddedLen);
    const normPad = new Float32Array(paddedLen);
    const gainRow = new Float32Array(nBins);
    const gainSm = new Float32Array(nBins);
    const cleanRe = new Float32Array(nBins);
    const cleanIm = new Float32Array(nBins);
    const timeFrame = new Float32Array(nFft);

    for (let f = 0; f < nFrames; f++) {
      const off = f * nBins;
      const offPrev = Math.max(0, f - 1) * nBins;
      const offNext = Math.min(nFrames - 1, f + 1) * nBins;
      for (let b = 0; b < nBins; b++) {
        const pSm = 0.25 * mag2[offPrev + b] + 0.5 * mag2[off + b] + 0.25 * mag2[offNext + b];
        const snrPost = pSm / (noisePsd[b] + 1e-10);
        let g = 1.0 - effOver / Math.max(snrPost, 1e-6);
        if (g < effFloor) g = effFloor;
        else if (g > 1.0) g = 1.0;
        gainRow[b] = g;
      }
      gainSm[0] = gainRow[0];
      gainSm[nBins - 1] = gainRow[nBins - 1];
      for (let b = 1; b < nBins - 1; b++) {
        gainSm[b] = 0.25 * gainRow[b - 1] + 0.5 * gainRow[b] + 0.25 * gainRow[b + 1];
      }
      for (let b = 0; b < nBins; b++) {
        cleanRe[b] = specRe[off + b] * gainSm[b];
        cleanIm[b] = specIm[off + b] * gainSm[b];
      }
      _DENOISE_FFT.inverseHalf(cleanRe, cleanIm, timeFrame);
      const s0 = f * hop;
      for (let k = 0; k < nFft; k++) {
        const w = _DENOISE_HANN[k];
        outPad[s0 + k] += timeFrame[k] * w;
        normPad[s0 + k] += w * w;
      }
    }

    const cleaned = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const d = normPad[pad + i];
      cleaned[i] = outPad[pad + i] / (d > 1e-6 ? d : 1e-6);
    }
    stats.denoised = true;
    return { wav: cleaned, stats };
  }

  function trimSilence(wav, sampleRate, frameMs = 20, hopMs = 10, padMs = 110) {
    const frameLen = Math.floor((sampleRate * frameMs) / 1000);
    const hopLen = Math.floor((sampleRate * hopMs) / 1000);
    if (wav.length <= frameLen * 2) return wav;

    const nFrames = 1 + Math.floor((wav.length - frameLen) / hopLen);
    if (nFrames <= 1) return wav;

    const rms = new Float32Array(nFrames);
    let maxRms = 0.0;
    for (let f = 0; f < nFrames; f++) {
      const base = f * hopLen;
      let sumSq = 0.0;
      for (let j = 0; j < frameLen; j++) {
        const v = wav[base + j];
        sumSq += v * v;
      }
      const val = Math.sqrt(sumSq / frameLen + 1e-12);
      rms[f] = val;
      if (val > maxRms) maxRms = val;
    }

    if (maxRms < 1e-4) return wav;

    const noiseFloor = percentileFloat32(rms, 15);
    const thresh = Math.min(0.4 * maxRms, Math.max(0.009, noiseFloor * 2.1, 0.085 * maxRms));
    let firstActive = -1;
    let lastActive = -1;
    for (let f = 0; f < nFrames; f++) {
      if (rms[f] >= thresh) {
        if (firstActive === -1) firstActive = f;
        lastActive = f;
      }
    }
    if (firstActive === -1) return wav;

    const padSamples = Math.floor((sampleRate * padMs) / 1000);
    const start = Math.max(0, firstActive * hopLen - padSamples);
    const end = Math.min(wav.length, lastActive * hopLen + frameLen + padSamples);
    if (end - start < Math.floor(sampleRate * 0.22)) return wav;
    return wav.subarray(start, end);
  }

  function softRmsNormalize(wav, targetActiveRms = 0.17) {
    const n = wav.length;
    if (n === 0) return wav;
    const out = new Float32Array(n);
    const absVals = new Float32Array(n);
    let peak = 0.0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(wav[i]);
      absVals[i] = a;
      if (a > peak) peak = a;
    }
    if (peak < 1e-4) {
      out.set(wav);
      return out;
    }
    const p60 = percentileFloat32(absVals, 60);
    let sumSq = 0.0;
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      if (absVals[i] >= p60) {
        sumSq += wav[i] * wav[i];
        cnt += 1;
      }
    }
    const activeRms = cnt >= 32 ? Math.sqrt(sumSq / cnt + 1e-12) : peak * 0.3;
    const gain = activeRms > 1e-4 ? Math.min(18.0, Math.max(0.35, targetActiveRms / activeRms)) : 0.9 / peak;
    let newPeak = 0.0;
    for (let i = 0; i < n; i++) {
      const v = wav[i] * gain;
      out[i] = v;
      const a = Math.abs(v);
      if (a > newPeak) newPeak = a;
    }
    if (newPeak > 0.95) {
      for (let i = 0; i < n; i++) {
        out[i] = Math.tanh(out[i] * 1.15) * 0.95;
      }
    }
    return out;
  }

  function preprocessRawWaveform(rawMono16k, sampleRate = 16000) {
    const n = rawMono16k.length;
    if (n === 0) {
      return {
        wav: new Float32Array(DEFAULT_CFG.target_samples),
        rawRms: 0.0,
        snrDb: 0.0,
        noiseFloorDb: -120.0,
        denoised: false,
        isBackgroundNoise: true,
      };
    }

    const filtered = applyVoiceBandFilters(rawMono16k, sampleRate);
    let rawSumSq = 0.0;
    for (let i = 0; i < filtered.length; i++) rawSumSq += filtered[i] * filtered[i];
    const rawRms = Math.sqrt(rawSumSq / filtered.length + 1e-12);

    const { wav: cleaned, stats } = spectralWienerDenoise(filtered, sampleRate);
    let cleanSumSq = 0.0;
    for (let i = 0; i < cleaned.length; i++) cleanSumSq += cleaned[i] * cleaned[i];
    const cleanRms = Math.sqrt(cleanSumSq / cleaned.length + 1e-12);

    const isBackgroundNoise =
      rawRms < DEFAULT_CFG.silence_rms_threshold ||
      (stats.snrDb < 2.8 && rawRms < 0.065) ||
      (stats.snrDb < 4.2 && rawRms < 0.045 && stats.speechBandRatio < 0.45) ||
      cleanRms < DEFAULT_CFG.silence_rms_threshold * 0.75;

    const trimmedView = trimSilence(cleaned, sampleRate);
    const normalized = softRmsNormalize(trimmedView);
    return {
      wav: normalized,
      rawRms,
      snrDb: Math.round(stats.snrDb * 10) / 10,
      noiseFloorDb: Math.round(20.0 * Math.log10(Math.max(stats.noiseFloorRms, 1e-7)) * 10) / 10,
      denoised: stats.denoised,
      isBackgroundNoise,
    };
  }

  function padOrCropWaveform(wav, targetLen = 57600) {
    const n = wav.length;
    const out = new Float32Array(targetLen);
    if (n === targetLen) {
      out.set(wav);
      return out;
    }
    if (n > targetLen) {
      // Khớp np.convolve(wav * wav, np.ones(1600), mode="same")
      const kLen = 1600;
      const prefix = new Float64Array(n + 1);
      for (let i = 0; i < n; i++) {
        prefix[i + 1] = prefix[i] + wav[i] * wav[i];
      }
      const padLeft = (kLen - 1) >> 1; // 799
      let bestCenter = 0;
      let bestEnergy = -1.0;
      for (let i = 0; i < n; i++) {
        // full[i + padLeft] = sum_{u=max(0, i+padLeft-kLen+1)}^{min(n-1, i+padLeft)} wav[u]^2
        const fullIdx = i + padLeft;
        const lo = Math.max(0, fullIdx - kLen + 1);
        const hi = Math.min(n - 1, fullIdx);
        const e = prefix[hi + 1] - prefix[lo];
        if (e > bestEnergy) {
          bestEnergy = e;
          bestCenter = i;
        }
      }
      const start = Math.max(0, Math.min(n - targetLen, bestCenter - (targetLen >> 1)));
      out.set(wav.subarray(start, start + targetLen));
      return out;
    }
    const padTotal = targetLen - n;
    const left = Math.floor(padTotal / 2);
    out.set(wav, left);
    return out;
  }

  function rollArray(arr, shift) {
    const n = arr.length;
    const out = new Float32Array(n);
    const s = ((shift % n) + n) % n;
    if (s === 0) {
      out.set(arr);
      return out;
    }
    out.set(arr.subarray(n - s), 0);
    out.set(arr.subarray(0, n - s), s);
    return out;
  }

  // =========================================================================
  // 3. LOG-MEL 64-BIN + DELTA + DELTA2 EXTRACTOR (KHỚP LogMelDeltaExtractor)
  // =========================================================================
  function createFeatureExtractor(cfg = DEFAULT_CFG) {
    const nFft = cfg.n_fft;
    const winLength = cfg.win_length;
    const hopLength = cfg.hop_length;
    const nMels = cfg.n_mels;
    const targetSamples = cfg.target_samples;
    const nFrames = 1 + Math.floor(targetSamples / hopLength);
    const pad = nFft >> 1;

    const fft = createFFT(nFft);
    const win512 = buildCenteredHannWindow(nFft, winLength);
    const melFb = buildMelFilterbank(cfg.sample_rate, nFft, nMels, cfg.fmin, cfg.fmax);

    const preEmph = new Float32Array(targetSamples);
    const padded = new Float32Array(targetSamples + 2 * pad);
    const frameBuf = new Float32Array(nFft);
    const powerBuf = new Float32Array((nFft >> 1) + 1);

    function computeDelta(src, dst) {
      for (let m = 0; m < nMels; m++) {
        const rowOff = m * nFrames;
        for (let t = 0; t < nFrames; t++) {
          const tM2 = t - 2 < 0 ? 0 : t - 2;
          const tM1 = t - 1 < 0 ? 0 : t - 1;
          const tP1 = t + 1 >= nFrames ? nFrames - 1 : t + 1;
          const tP2 = t + 2 >= nFrames ? nFrames - 1 : t + 2;
          dst[rowOff + t] =
            (-2.0 * src[rowOff + tM2] -
              src[rowOff + tM1] +
              src[rowOff + tP1] +
              2.0 * src[rowOff + tP2]) *
            0.1;
        }
      }
    }

    function normalizeChannel(arr, offset, len) {
      let sum = 0.0;
      for (let i = 0; i < len; i++) {
        sum += arr[offset + i];
      }
      const mean = sum / len;
      let varSum = 0.0;
      for (let i = 0; i < len; i++) {
        const d = arr[offset + i] - mean;
        varSum += d * d;
      }
      // PyTorch Tensor.std() mặc định unbiased=True (chia len - 1)
      const std = Math.max(Math.sqrt(varSum / Math.max(1, len - 1)), 1e-5);
      const invStd = 1.0 / std;
      for (let i = 0; i < len; i++) {
        arr[offset + i] = (arr[offset + i] - mean) * invStd;
      }
    }

    function extractOneInto(wav, outBuf, outOffset) {
      // 1. Pre-emphasis: x[0] = w[0], x[i] = w[i] - 0.97 * w[i - 1]
      preEmph[0] = wav[0];
      for (let i = 1; i < targetSamples; i++) {
        preEmph[i] = wav[i] - 0.97 * wav[i - 1];
      }

      // 2. Reflect pad (pad = 256)
      for (let i = 0; i < pad; i++) {
        padded[i] = preEmph[pad - i];
      }
      padded.set(preEmph, pad);
      const rightStart = pad + targetSamples;
      for (let i = 0; i < pad; i++) {
        padded[rightStart + i] = preEmph[targetSamples - 2 - i];
      }

      const chLen = nMels * nFrames;
      const logMel = outBuf.subarray(outOffset, outOffset + chLen);
      const delta1 = outBuf.subarray(outOffset + chLen, outOffset + 2 * chLen);
      const delta2 = outBuf.subarray(outOffset + 2 * chLen, outOffset + 3 * chLen);

      // 3. STFT -> Power -> Mel -> Log
      for (let t = 0; t < nFrames; t++) {
        const base = t * hopLength;
        for (let k = 0; k < nFft; k++) {
          frameBuf[k] = padded[base + k] * win512[k];
        }
        fft.powerSpectrum(frameBuf, powerBuf);

        for (let m = 0; m < nMels; m++) {
          const sp = melFb.sparse[m];
          const idxs = sp.indices;
          const wts = sp.weights;
          let acc = 0.0;
          for (let j = 0; j < idxs.length; j++) {
            acc += wts[j] * powerBuf[idxs[j]];
          }
          logMel[m * nFrames + t] = Math.log(acc > 1e-6 ? acc : 1e-6);
        }
      }

      // 4. Delta & Delta-Delta
      computeDelta(logMel, delta1);
      computeDelta(delta1, delta2);

      // 5. Chuẩn hóa từng kênh (mean=0, std=1)
      normalizeChannel(outBuf, outOffset, chLen);
      normalizeChannel(outBuf, outOffset + chLen, chLen);
      normalizeChannel(outBuf, outOffset + 2 * chLen, chLen);
    }

    function extractBatchTTA(trimmedWav) {
      const baseWav = padOrCropWaveform(trimmedWav, targetSamples);
      const shiftPx = Math.floor((cfg.tta_shift_ratio || 0.05) * targetSamples);
      const wavLeft = rollArray(baseWav, -shiftPx);
      const wavRight = rollArray(baseWav, shiftPx);

      const perItem = 3 * nMels * nFrames;
      const batchBuf = new Float32Array(3 * perItem);
      extractOneInto(baseWav, batchBuf, 0);
      extractOneInto(wavLeft, batchBuf, perItem);
      extractOneInto(wavRight, batchBuf, 2 * perItem);
      return {
        data: batchBuf,
        dims: [3, 3, nMels, nFrames],
      };
    }

    return {
      nFrames,
      nMels,
      extractOneInto,
      extractBatchTTA,
    };
  }

  // =========================================================================
  // 4. RESAMPLING & BROWSER AUDIO DECODING (ANDROID + IPHONE SAFARI SAFE)
  // =========================================================================
  function resampleLinearFallback(samples, fromRate, toRate) {
    if (fromRate === toRate) return samples;
    const ratio = fromRate / toRate;
    const outLen = Math.max(1, Math.round(samples.length / ratio));
    const out = new Float32Array(outLen);
    // Simple box anti-aliasing filter when downsampling
    const halfWin = ratio > 1.5 ? Math.floor(ratio / 2) : 0;
    for (let i = 0; i < outLen; i++) {
      const srcPos = i * ratio;
      if (halfWin > 0) {
        const c = Math.round(srcPos);
        const lo = Math.max(0, c - halfWin);
        const hi = Math.min(samples.length - 1, c + halfWin);
        let acc = 0.0;
        for (let k = lo; k <= hi; k++) acc += samples[k];
        out[i] = acc / (hi - lo + 1);
      } else {
        const idx0 = Math.floor(srcPos);
        const idx1 = Math.min(samples.length - 1, idx0 + 1);
        const frac = srcPos - idx0;
        out[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac;
      }
    }
    return out;
  }

  async function resampleTo16k(monoFloat32, srcRate, targetRate = 16000) {
    if (!monoFloat32 || monoFloat32.length === 0) return new Float32Array(0);
    if (srcRate === targetRate) return monoFloat32;

    const OfflineCtx =
      typeof window !== "undefined" &&
      (window.OfflineAudioContext || window.webkitOfflineAudioContext);
    if (OfflineCtx) {
      try {
        const outLen = Math.max(1, Math.ceil((monoFloat32.length * targetRate) / srcRate));
        const offline = new OfflineCtx(1, outLen, targetRate);
        const buf = offline.createBuffer(1, monoFloat32.length, srcRate);
        buf.getChannelData(0).set(monoFloat32);
        const src = offline.createBufferSource();
        src.buffer = buf;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        return new Float32Array(rendered.getChannelData(0));
      } catch (_) {
        // Fallback nếu trình duyệt hạn chế OfflineAudioContext
      }
    }
    return resampleLinearFallback(monoFloat32, srcRate, targetRate);
  }

  async function decodeAudioBufferToMono16k(arrayBuffer, targetRate = 16000) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    try {
      // Safari cũ cần bản copy ArrayBuffer
      const audioBuf = await ctx.decodeAudioData(arrayBuffer.slice(0));
      const len = audioBuf.length;
      const nCh = audioBuf.numberOfChannels;
      const mono = new Float32Array(len);
      if (nCh === 1) {
        mono.set(audioBuf.getChannelData(0));
      } else {
        const inv = 1.0 / nCh;
        for (let ch = 0; ch < nCh; ch++) {
          const data = audioBuf.getChannelData(ch);
          for (let i = 0; i < len; i++) {
            mono[i] += data[i] * inv;
          }
        }
      }
      return await resampleTo16k(mono, audioBuf.sampleRate, targetRate);
    } finally {
      try {
        await ctx.close();
      } catch (_) {}
    }
  }

  // =========================================================================
  // 5. SOFTMAX & RESULT FORMATTING
  // =========================================================================
  function softmaxMeanRows(logitsFlat, nRows, nCols) {
    const avg = new Float64Array(nCols);
    for (let r = 0; r < nRows; r++) {
      const base = r * nCols;
      let maxVal = -Infinity;
      for (let c = 0; c < nCols; c++) {
        if (logitsFlat[base + c] > maxVal) maxVal = logitsFlat[base + c];
      }
      let sumExp = 0.0;
      const exps = new Float64Array(nCols);
      for (let c = 0; c < nCols; c++) {
        const e = Math.exp(logitsFlat[base + c] - maxVal);
        exps[c] = e;
        sumExp += e;
      }
      for (let c = 0; c < nCols; c++) {
        avg[c] += exps[c] / sumExp;
      }
    }
    const out = new Float32Array(nCols);
    for (let c = 0; c < nCols; c++) {
      out[c] = avg[c] / nRows;
    }
    return out;
  }

  // =========================================================================
  // 6. HIGH-LEVEL RUNTIME ENGINE
  // =========================================================================
  class VoiceEngine {
    constructor() {
      this.meta = null;
      this.cfg = Object.assign({}, DEFAULT_CFG);
      this.session = null;
      this.extractor = null;
      this.loaded = false;
      this.loadingPromise = null;
    }

    async init(options = {}) {
      if (this.loaded) return this.meta;
      if (this.loadingPromise) return this.loadingPromise;

      this.loadingPromise = (async () => {
        const metaUrl = options.metaUrl || "./ai_model/model_meta.json";
        const wasmDir = options.wasmDir || "./vendor/ort/";

        const metaRes = await fetch(metaUrl, { cache: "no-cache" });
        if (!metaRes.ok) {
          throw new Error(`Không tải được metadata model (${metaRes.status})`);
        }
        this.meta = await metaRes.json();
        this.cfg = Object.assign({}, DEFAULT_CFG, this.meta.audio_config || {});
        this.extractor = createFeatureExtractor(this.cfg);

        const ortLib = options.ort || (typeof window !== "undefined" ? window.ort : null);
        if (!ortLib) {
          throw new Error("Chưa nạp thư viện ONNX Runtime Web (ort.wasm.min.js).");
        }

        // Single-threaded WASM SIMD: tương thích 100% Android Chrome + iOS Safari, không cần COOP/COEP
        // Dùng URL tuyệt đối để tránh ort.wasm.min.js nối chồng đường dẫn tương đối (/vendor/ort/vendor/ort/)
        if (ortLib.env && ortLib.env.wasm) {
          const resolvedWasmDir =
            typeof window !== "undefined" && window.location
              ? new URL(wasmDir, window.location.href).href
              : wasmDir;
          ortLib.env.wasm.wasmPaths = resolvedWasmDir;
          ortLib.env.wasm.numThreads = 1;
          ortLib.env.wasm.proxy = false;
        }

        const rawModelUrl = options.modelUrl || this.meta.model_url || "./ai_model/voice_cmd_crnn.onnx";
        const modelUrl =
          typeof window !== "undefined" && window.location
            ? new URL(rawModelUrl, window.location.href).href
            : rawModelUrl;
        this.session = await ortLib.InferenceSession.create(modelUrl, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });

        this.ort = ortLib;
        this.loaded = true;
        return this.meta;
      })();

      try {
        return await this.loadingPromise;
      } catch (err) {
        this.loadingPromise = null;
        throw err;
      }
    }

    async predictMono16k(mono16k, threshold = 0.6, source = "mic", margin = 0.0) {
      if (!this.loaded || !this.session) {
        await this.init();
      }
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const classes = (this.meta && this.meta.classes) || [
        "on", "off", "ask_lamp", "timer_on", "timer_off", "timer_cancel",
        "ask_time", "ask_date", "ask_weather",
        "ask_food", "ask_joke", "wake", "greet", "mood", "goodnight",
        "scold", "praise", "thanks", "unknown",
      ];
      const classDisplay = (this.meta && this.meta.class_display) || {
        on: { title: "BẬT / MỞ ĐÈN", mqtt_cmd: "ON", emoji: "💡", reply: "Đợi mình bật đèn nhé!", reply_audio: "./ai_model/replies/reply_on.mp3" },
        off: { title: "TẮT / ĐÓNG ĐÈN", mqtt_cmd: "OFF", emoji: "🌑", reply: "Đợi mình tắt đèn nhé!", reply_audio: "./ai_model/replies/reply_off.mp3" },
        ask_lamp: { title: "HỎI TRẠNG THÁI ĐÈN", mqtt_cmd: "", emoji: "🔎", reply: "Để mình kiểm tra trạng thái đèn nha!", reply_audio: "" },
        timer_on: { title: "HẸN GIỜ BẬT ĐÈN", mqtt_cmd: "", emoji: "⏰", reply: "Bạn muốn hẹn bật đèn lúc mấy giờ hay sau bao nhiêu phút nè?", reply_audio: "./ai_model/replies/reply_ask_timer_on.mp3" },
        timer_off: { title: "HẸN GIỜ TẮT ĐÈN", mqtt_cmd: "", emoji: "⏲️", reply: "Bạn muốn hẹn tắt đèn lúc mấy giờ hay sau bao nhiêu phút nè?", reply_audio: "./ai_model/replies/reply_ask_timer_off.mp3" },
        timer_cancel: { title: "HỦY LỊCH HẸN GIỜ", mqtt_cmd: "", emoji: "🗑️", reply: "Ok nè, mình đã hủy lịch hẹn giờ đèn cho bạn rồi nha!", reply_audio: "./ai_model/replies/reply_timer_cancelled.mp3" },
        ask_time: { title: "HỎI GIỜ", mqtt_cmd: "", emoji: "🕒", reply: "Để mình xem giờ nha!", reply_audio: "" },
        ask_date: { title: "HỎI NGÀY THÁNG", mqtt_cmd: "", emoji: "📅", reply: "Để mình xem lịch hôm nay nha!", reply_audio: "" },
        ask_weather: { title: "HỎI THỜI TIẾT", mqtt_cmd: "", emoji: "🌤️", reply: "Để mình xem thời tiết nha!", reply_audio: "" },
        ask_food: { title: "GỢI Ý MÓN ĂN", mqtt_cmd: "", emoji: "🍜", reply: "Hôm nay ăn cơm tấm hoặc phở bò đi nè!", reply_audio: "./ai_model/replies/reply_food_1.mp3" },
        ask_joke: { title: "KỂ CHUYỆN CƯỜI", mqtt_cmd: "", emoji: "😄", reply: "Để mình kể chuyện vui cho bạn nghe nha!", reply_audio: "./ai_model/replies/reply_joke_1.mp3" },
        wake: { title: "GỌI DY BÉ BỎNG", mqtt_cmd: "", emoji: "✨", reply: "Bạn gọi tui có gì hong dạ??", reply_audio: "./ai_model/replies/reply_wake.mp3" },
        greet: { title: "CHÀO HỎI", mqtt_cmd: "", emoji: "👋", reply: "Chào bạn nha! Tui là Dy bé bỏng nè!", reply_audio: "./ai_model/replies/reply_greet.mp3" },
        mood: { title: "TÂM SỰ / AN ỦI", mqtt_cmd: "", emoji: "🫂", reply: "Thương bạn quá à, nghỉ ngơi xíu đi nha!", reply_audio: "./ai_model/replies/reply_mood.mp3" },
        goodnight: { title: "CHÚC NGỦ NGON", mqtt_cmd: "", emoji: "🌙", reply: "Chúc bạn ngủ ngon mơ thật đẹp nha!", reply_audio: "./ai_model/replies/reply_goodnight.mp3" },
        scold: { title: "BỊ CHỬI / MẮNG", mqtt_cmd: "", emoji: "😤", reply: "Ơ kìa, đừng chửi tui mà, tui buồn á nha!", reply_audio: "./ai_model/replies/reply_scold.mp3" },
        praise: { title: "KHEN NGỢI / CƯNG", mqtt_cmd: "", emoji: "🥰", reply: "Hihi, khen làm tui ngại quá trời luôn á, cảm ơn bạn nha!", reply_audio: "./ai_model/replies/reply_praise.mp3" },
        thanks: { title: "CẢM ƠN", mqtt_cmd: "", emoji: "💖", reply: "Hông có chi đâu nè, cần gì cứ nói với Dy bé bỏng tiếp nha!", reply_audio: "./ai_model/replies/reply_thanks.mp3" },
        unknown: { title: "NGOÀI LỀ", mqtt_cmd: "", emoji: "💬", reply: "Dy bé bỏng hỏng nghe rõ, nói lại đi mà!", reply_audio: "./ai_model/replies/reply_unclear.mp3" },
      };

      const { wav, rawRms, snrDb, noiseFloorDb, denoised, isBackgroundNoise } = preprocessRawWaveform(
        mono16k,
        this.cfg.sample_rate
      );
      const rmsDb = 20.0 * Math.log10(Math.max(rawRms, 1e-7));

      if (rawRms < this.cfg.silence_rms_threshold || isBackgroundNoise) {
        const latencyMs =
          Math.round(
            ((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0) * 10
          ) / 10;
        const probsMap = {};
        for (const c of classes) probsMap[c] = c === "unknown" ? 1.0 : 0.0;
        return {
          ok: true,
          label: "unknown",
          intent: "silence",
          display_title: classDisplay.unknown.title,
          emoji: "🤫",
          mqtt_command: null,
          confidence: 1.0,
          prob_margin: 1.0,
          assistant_prob_sum: 0.0,
          is_addressed_to_assistant: false,
          probabilities: probsMap,
          threshold,
          threshold_met: false,
          is_relevant: false,
          is_silence: true,
          rms_db: Math.round(rmsDb * 10) / 10,
          snr_db: snrDb,
          noise_floor_db: noiseFloorDb,
          denoised,
          latency_ms: latencyMs,
          source,
          reply_text: "Dy bé bỏng hỏng nghe rõ, nói lại đi mà!",
          reply_audio: "./ai_model/replies/reply_unclear.mp3",
          message: "Lọc bỏ tiếng ồn nền / im lặng (không phát hiện giọng nói rõ).",
        };
      }

      const batch = this.extractor.extractBatchTTA(wav);
      const inputTensor = new this.ort.Tensor("float32", batch.data, batch.dims);
      const outputs = await this.session.run({ features: inputTensor });
      const logitsTensor = outputs.logits || outputs[Object.keys(outputs)[0]];
      const probs = softmaxMeanRows(logitsTensor.data, 3, classes.length);

      const probsMap = {};
      let bestIdx = 0;
      let bestConf = -1.0;
      let secondConf = -1.0;
      for (let i = 0; i < classes.length; i++) {
        const p = Number(probs[i]);
        probsMap[classes[i]] = Math.round(p * 10000) / 10000;
        if (p > bestConf) {
          secondConf = bestConf;
          bestConf = p;
          bestIdx = i;
        } else if (p > secondConf) {
          secondConf = p;
        }
      }
      if (secondConf < 0) secondConf = 0.0;
      const probMargin = bestConf - secondConf;
      const unknownProb = probsMap.unknown || 0.0;
      const assistantProbSum = Math.round(Math.max(0.0, 1.0 - unknownProb) * 10000) / 10000;

      const bestLabel = classes[bestIdx];
      const disp = classDisplay[bestLabel] || classDisplay.unknown;
      const socialThresh = Math.max(0.52, threshold - 0.05);
      const isCommand =
        (bestLabel === "on" || bestLabel === "off") &&
        bestConf >= threshold &&
        probMargin >= margin;
      const isAssistantOther =
        bestLabel !== "unknown" &&
        bestLabel !== "on" &&
        bestLabel !== "off" &&
        bestConf >= socialThresh &&
        probMargin >= margin;
      const isRelevant = isCommand || isAssistantOther;
      const thresholdMet = isRelevant;
      const mqttCmd = isCommand ? disp.mqtt_cmd : null;

      let intent;
      let msg;
      let replyText;
      let replyAudio;
      if (isRelevant) {
        intent = bestLabel;
        replyText = disp.reply || "Dy bé bỏng nghe rồi nè!";
        replyAudio = disp.reply_audio || "";
        msg = isCommand
          ? `Đã nhận diện lệnh ${disp.title} (${(bestConf * 100).toFixed(1)}%) → lệnh MQTT: ${mqttCmd}`
          : `Ngữ cảnh hướng tới trợ lý: ${disp.title} (${(bestConf * 100).toFixed(1)}%)`;
      } else {
        intent = bestLabel === "unknown" ? "unknown" : "unclear";
        replyText = "Dy bé bỏng hỏng nghe rõ, nói lại đi mà!";
        replyAudio = "./ai_model/replies/reply_unclear.mp3";
        if (bestLabel === "unknown") {
          msg = `Hội thoại ngoài lề / không nói với trợ lý (${(bestConf * 100).toFixed(1)}%) — bỏ qua.`;
        } else {
          msg = `Nghe lấp lửng ${disp.title} (${(bestConf * 100).toFixed(1)}%, chênh lệch ${Math.round(
            probMargin * 100
          )}%) — chưa đủ rõ.`;
        }
      }

      const latencyMs =
        Math.round(
          ((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0) * 10
        ) / 10;

      return {
        ok: true,
        label: bestLabel,
        intent,
        display_title: disp.title,
        emoji: disp.emoji,
        mqtt_command: mqttCmd,
        confidence: Math.round(bestConf * 10000) / 10000,
        prob_margin: Math.round(probMargin * 10000) / 10000,
        assistant_prob_sum: assistantProbSum,
        is_addressed_to_assistant: isRelevant,
        probabilities: probsMap,
        threshold,
        threshold_met: thresholdMet,
        is_relevant: isRelevant,
        is_silence: false,
        rms_db: Math.round(rmsDb * 10) / 10,
        snr_db: snrDb,
        noise_floor_db: noiseFloorDb,
        denoised,
        latency_ms: latencyMs,
        source,
        reply_text: replyText,
        reply_audio: replyAudio,
        message: msg,
      };
    }

    async predictAudioArrayBuffer(arrayBuffer, threshold = 0.6, source = "audio.mp3", margin = 0.0) {
      const mono16k = await decodeAudioBufferToMono16k(arrayBuffer, this.cfg.sample_rate);
      return await this.predictMono16k(mono16k, threshold, source, margin);
    }

    async predictUrl(audioUrl, threshold = 0.6, source = "sample.mp3", margin = 0.0) {
      const res = await fetch(audioUrl);
      if (!res.ok) throw new Error(`Không tải được âm thanh mẫu (${res.status})`);
      const buf = await res.arrayBuffer();
      return await this.predictAudioArrayBuffer(buf, threshold, source, margin);
    }
  }

  // =========================================================================
  // 7. WAV 16KHZ MONO PCM16 ENCODER (SIÊU NHẸ CHO LUỒNG GỬI VỀ BACKEND)
  // =========================================================================
  function encodeWav16k(monoFloat32, sampleRate = 16000) {
    const n = monoFloat32.length;
    const dataBytes = n * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buf);

    function writeAscii(off, str) {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    }
    writeAscii(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    writeAscii(8, "WAVE");
    writeAscii(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // AudioFormat = PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // ByteRate
    view.setUint16(32, 2, true); // BlockAlign
    view.setUint16(34, 16, true); // BitsPerSample
    writeAscii(36, "data");
    view.setUint32(40, dataBytes, true);

    let offset = 44;
    for (let i = 0; i < n; i++) {
      const s = Math.max(-1.0, Math.min(1.0, monoFloat32[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return buf;
  }

  // =========================================================================
  // 8. CONTINUOUS AUDIO STREAM PROCESSOR (VAD THÍCH NGHI + CẮT CHUỖI GỐI ĐẦU)
  // =========================================================================
  const VAD_PRESETS = {
    sensitive: { minRms: 0.009, snr: 2.0 },
    balanced: { minRms: 0.015, snr: 2.4 },
    noisy: { minRms: 0.026, snr: 3.0 },
  };

  function concatFloat32Chunks(chunks, totalLen) {
    const out = new Float32Array(totalLen);
    let off = 0;
    for (let i = 0; i < chunks.length; i++) {
      out.set(chunks[i], off);
      off += chunks[i].length;
    }
    return out;
  }

  class ContinuousAudioStream {
    constructor(options = {}) {
      this.mode = options.mode || "smart_vad"; // "smart_vad" | "interval"
      this.chunkSec = options.chunkSec || 3.0; // 1.5 - 4.0s
      this.silenceHoldSec = options.silenceHoldSec || 0.75;
      this.minSpeechSec = options.minSpeechSec || 0.42;
      this.preRollSec = options.preRollSec || 0.45;
      this.overlapSec = options.overlapSec || 0.7;
      this.sensitivity = options.sensitivity || "balanced";

      this.onChunkReady = options.onChunkReady || null;
      this.onStateChange = options.onStateChange || null;
      this.onSilenceSkipped = options.onSilenceSkipped || null;

      this.active = false;
      this.speaking = false;
      this.stream = null;
      this.audioCtx = null;
      this.analyser = null;
      this.processor = null;
      this.silentGain = null;
      this.sampleRate = 48000;
      this.wakeLock = null;

      this.noiseFloor = 0.005;
      this.lastRms = 0.0;
      this.mutedUntil = 0;
      this.seqCounter = 0;

      // Buffers
      this.preRollChunks = [];
      this.preRollLen = 0;
      this.activeChunks = [];
      this.activeLen = 0;
      this.activeSpeechSamples = 0;
      this.trailingSilenceSamples = 0;
      this.activePeakRms = 0;

      // Async sequential dispatch queue (không làm gián đoạn thu âm khi đang phân tích)
      this.queue = [];
      this.processingQueue = false;
      this.freqData = null;
      this.timeData = null;
    }

    updateConfig(cfg = {}) {
      if (cfg.mode) this.mode = cfg.mode;
      if (typeof cfg.chunkSec === "number") this.chunkSec = Math.max(1.5, Math.min(4.2, cfg.chunkSec));
      if (typeof cfg.silenceHoldSec === "number") {
        this.silenceHoldSec = Math.max(0.35, Math.min(1.8, cfg.silenceHoldSec));
      }
      if (cfg.sensitivity && VAD_PRESETS[cfg.sensitivity]) {
        this.sensitivity = cfg.sensitivity;
      }
    }

    getSpeechThreshold() {
      const preset = VAD_PRESETS[this.sensitivity] || VAD_PRESETS.balanced;
      return Math.max(preset.minRms, this.noiseFloor * preset.snr);
    }

    muteFor(ms) {
      const now = typeof performance !== "undefined" ? performance.now() : Date.now();
      this.mutedUntil = Math.max(this.mutedUntil, now + ms);
      this._resetBuffers();
      if (this.speaking) {
        this.speaking = false;
        if (this.onStateChange) this.onStateChange("listening");
      }
    }

    _resetBuffers() {
      this.preRollChunks = [];
      this.preRollLen = 0;
      this.activeChunks = [];
      this.activeLen = 0;
      this.activeSpeechSamples = 0;
      this.trailingSilenceSamples = 0;
      this.activePeakRms = 0;
    }

    async start() {
      if (this.active) return;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error(
          "Trình duyệt không cấp quyền Micro qua HTTP thường. Hãy mở bằng đường link HTTPS (Firebase Hosting) trên điện thoại hoặc http://localhost:8186."
        );
      }

      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.audioCtx = new AudioCtx();
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }
      this.sampleRate = this.audioCtx.sampleRate || 48000;

      const src = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.78;
      src.connect(this.analyser);
      this.freqData = new Uint8Array(this.analyser.frequencyBinCount);
      this.timeData = new Uint8Array(this.analyser.frequencyBinCount);

      this.processor = this.audioCtx.createScriptProcessor(2048, 1, 1);
      this.silentGain = this.audioCtx.createGain();
      this.silentGain.gain.value = 0;

      this._resetBuffers();
      this.noiseFloor = 0.005;
      this.active = true;
      this.speaking = false;

      this.processor.onaudioprocess = (ev) => {
        if (!this.active) return;
        const ch0 = ev.inputBuffer.getChannelData(0);
        this._handleAudioFrame(new Float32Array(ch0));
      };

      src.connect(this.processor);
      this.processor.connect(this.silentGain);
      this.silentGain.connect(this.audioCtx.destination);

      // Giữ màn hình sáng trên điện thoại trong lúc trợ lý lắng nghe liên tục
      if (navigator.wakeLock && navigator.wakeLock.request) {
        try {
          this.wakeLock = await navigator.wakeLock.request("screen");
        } catch (_) {
          this.wakeLock = null;
        }
      }

      if (this.onStateChange) this.onStateChange("listening");
    }

    stop() {
      this.active = false;
      this.speaking = false;
      this.queue = [];
      this._resetBuffers();

      if (this.processor) {
        try {
          this.processor.onaudioprocess = null;
          this.processor.disconnect();
        } catch (_) {}
        this.processor = null;
      }
      if (this.silentGain) {
        try {
          this.silentGain.disconnect();
        } catch (_) {}
        this.silentGain = null;
      }
      if (this.analyser) {
        try {
          this.analyser.disconnect();
        } catch (_) {}
        this.analyser = null;
      }
      if (this.audioCtx) {
        try {
          this.audioCtx.close();
        } catch (_) {}
        this.audioCtx = null;
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.wakeLock) {
        try {
          this.wakeLock.release();
        } catch (_) {}
        this.wakeLock = null;
      }
      this.lastRms = 0;
      if (this.onStateChange) this.onStateChange("idle");
    }

    _pushPreRoll(frame) {
      const maxPreSamples = Math.round(this.preRollSec * this.sampleRate);
      this.preRollChunks.push(frame);
      this.preRollLen += frame.length;
      while (this.preRollLen > maxPreSamples && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        this.preRollLen -= dropped.length;
      }
    }

    _takeOverlapTail(fullBuffer) {
      const effectiveOverlap = Math.min(this.overlapSec, this.chunkSec * 0.28);
      const overlapSamples = Math.min(
        fullBuffer.length,
        Math.round(effectiveOverlap * this.sampleRate)
      );
      if (overlapSamples <= 0) return null;
      return new Float32Array(fullBuffer.subarray(fullBuffer.length - overlapSamples));
    }

    _handleAudioFrame(frame) {
      const now = typeof performance !== "undefined" ? performance.now() : Date.now();
      let sumSq = 0.0;
      for (let i = 0; i < frame.length; i++) {
        sumSq += frame[i] * frame[i];
      }
      const rms = Math.sqrt(sumSq / frame.length + 1e-12);
      this.lastRms = rms;

      if (now < this.mutedUntil) {
        return;
      }

      const speechThresh = this.getSpeechThreshold();
      const continueThresh = speechThresh * 0.72;
      const isSpeech = this.speaking ? rms >= continueThresh : rms >= speechThresh;

      // Cập nhật nền tiếng ồn môi trường khi đang im lặng
      if (!isSpeech && !this.speaking) {
        this.noiseFloor = Math.min(0.03, Math.max(0.002, this.noiseFloor * 0.96 + rms * 0.04));
      }

      const maxChunkSamples = Math.round(this.chunkSec * this.sampleRate);

      // CHẾ ĐỘ 2: CHU KỲ CỐ ĐỊNH (cứ sau chunkSec giây thì cắt & gửi, có trượt gối đầu)
      if (this.mode === "interval") {
        this.activeChunks.push(frame);
        this.activeLen += frame.length;
        if (rms > this.activePeakRms) this.activePeakRms = rms;
        if (rms >= speechThresh * 0.85) {
          this.activeSpeechSamples += frame.length;
          if (!this.speaking) {
            this.speaking = true;
            if (this.onStateChange) this.onStateChange("speaking");
          }
        }

        if (this.activeLen >= maxChunkSamples) {
          const merged = concatFloat32Chunks(this.activeChunks, this.activeLen);
          const hadVoice =
            this.activePeakRms >= speechThresh * 0.85 &&
            this.activeSpeechSamples >= Math.round(0.18 * this.sampleRate);
          const peakRms = this.activePeakRms;

          const tail = this._takeOverlapTail(merged);
          this.activeChunks = tail ? [tail] : [];
          this.activeLen = tail ? tail.length : 0;
          this.activeSpeechSamples = 0;
          this.activePeakRms = 0;
          this.speaking = false;

          if (hadVoice) {
            this._enqueueChunk(merged, peakRms, "interval");
          } else {
            if (this.onStateChange) this.onStateChange("listening");
            if (this.onSilenceSkipped) this.onSilenceSkipped(this.chunkSec);
          }
        }
        return;
      }

      // CHẾ ĐỘ 1: THÔNG MINH (VAD tự bắt câu nói + pre-roll + ngắt câu theo khoảng lặng / tối đa chunkSec giây)
      if (!this.speaking) {
        this._pushPreRoll(frame);
        if (isSpeech) {
          this.speaking = true;
          this.activeChunks = this.preRollChunks.slice();
          this.activeLen = this.preRollLen;
          this.preRollChunks = [];
          this.preRollLen = 0;
          this.activeSpeechSamples = frame.length;
          this.trailingSilenceSamples = 0;
          this.activePeakRms = rms;
          if (this.onStateChange) this.onStateChange("speaking");
        }
        return;
      }

      // Đang trong câu nói
      this.activeChunks.push(frame);
      this.activeLen += frame.length;
      if (rms > this.activePeakRms) this.activePeakRms = rms;

      if (isSpeech) {
        this.activeSpeechSamples += frame.length;
        this.trailingSilenceSamples = 0;
      } else {
        this.trailingSilenceSamples += frame.length;
      }

      const silenceHoldSamples = Math.round(this.silenceHoldSec * this.sampleRate);
      const minSpeechSamples = Math.round(this.minSpeechSec * this.sampleRate);

      // Hết câu nói (người dùng dừng nói)
      if (this.trailingSilenceSamples >= silenceHoldSamples) {
        const merged = concatFloat32Chunks(this.activeChunks, this.activeLen);
        const speechDur = this.activeSpeechSamples;
        const peakRms = this.activePeakRms;
        this._resetBuffers();
        this.speaking = false;

        if (speechDur >= minSpeechSamples) {
          this._enqueueChunk(merged, peakRms, "vad_pause");
        } else {
          // Tiếng động ngắn (<0.42s, vd ho / gõ bàn) -> bỏ qua
          if (this.onStateChange) this.onStateChange("listening");
        }
        return;
      }

      // Nói liên tục đạt giới hạn cửa sổ chunkSec giây -> cắt gửi ngay & gối đầu để không đứt lệnh
      if (this.activeLen >= maxChunkSamples) {
        const merged = concatFloat32Chunks(this.activeChunks, this.activeLen);
        const peakRms = this.activePeakRms;
        const tail = this._takeOverlapTail(merged);
        this.activeChunks = tail ? [tail] : [];
        this.activeLen = tail ? tail.length : 0;
        this.activeSpeechSamples = tail ? Math.round(tail.length * 0.4) : 0;
        this.trailingSilenceSamples = 0;
        this.activePeakRms = isSpeech ? rms : 0;
        this._enqueueChunk(merged, peakRms, "vad_window");
      }
    }

    _enqueueChunk(nativeFloat32, peakRms, triggerReason) {
      this.seqCounter += 1;
      // Giữ tối đa 2 chunk trong hàng đợi để luôn phản hồi thời gian thực
      if (this.queue.length >= 2) {
        this.queue.shift();
      }
      this.queue.push({
        nativeFloat32,
        sampleRate: this.sampleRate,
        peakRms,
        seq: this.seqCounter,
        triggerReason,
      });
      this._drainQueue();
    }

    async _drainQueue() {
      if (this.processingQueue) return;
      this.processingQueue = true;
      try {
        while (this.queue.length > 0 && this.active) {
          const item = this.queue.shift();
          const pcm16k = await resampleTo16k(item.nativeFloat32, item.sampleRate, 16000);
          const durationSec = Math.round((pcm16k.length / 16000) * 10) / 10;
          const wavBuf = encodeWav16k(pcm16k, 16000);
          const wavBlob = typeof Blob !== "undefined" ? new Blob([wavBuf], { type: "audio/wav" }) : null;
          if (this.onChunkReady && this.active) {
            await this.onChunkReady({
              pcm16k,
              wavBlob,
              wavBuffer: wavBuf,
              durationSec,
              peakRms: item.peakRms,
              seq: item.seq,
              triggerReason: item.triggerReason,
            });
          }
        }
      } finally {
        this.processingQueue = false;
      }
    }

    getVisualizerData() {
      if (!this.active || !this.analyser || !this.freqData) {
        return { active: false, rms: 0, speaking: false, bands: null };
      }
      this.analyser.getByteFrequencyData(this.freqData);
      const now = typeof performance !== "undefined" ? performance.now() : Date.now();
      return {
        active: true,
        muted: now < this.mutedUntil,
        rms: now < this.mutedUntil ? 0 : this.lastRms,
        speaking: this.speaking && now >= this.mutedUntil,
        bands: this.freqData,
        noiseFloor: this.noiseFloor,
        speechThresh: this.getSpeechThreshold(),
        bufferSec: this.activeLen / (this.sampleRate || 48000),
        chunkSec: this.chunkSec,
        progressRatio: Math.min(1, this.activeLen / Math.max(1, this.chunkSec * (this.sampleRate || 48000))),
        queueDepth: this.queue.length + (this.processingQueue ? 1 : 0),
      };
    }
  }

  return {
    DEFAULT_CFG,
    VoiceEngine,
    ContinuousAudioStream,
    encodeWav16k,
    createFeatureExtractor,
    preprocessRawWaveform,
    padOrCropWaveform,
    trimSilence,
    rollArray,
    resampleTo16k,
    resampleLinearFallback,
    decodeAudioBufferToMono16k,
    softmaxMeanRows,
    buildMelFilterbank,
  };
});
