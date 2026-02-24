/**
 * Frequency Domain Analysis
 *
 * Two complementary techniques:
 *
 * 1. FFT Power Spectrum
 *    Real photographs follow a 1/fᵅ ("pink noise") power spectrum — energy
 *    falls off as spatial frequency increases.  GAN generators using transposed
 *    convolution (PGGAN, StyleGAN1/2) leave periodic peaks at half-Nyquist
 *    multiples in the 2D spectrum (the "GAN grid artefact").  Diffusion models
 *    (SD, DALL-E, Midjourney) do not have the grid artefact, but their radial
 *    spectrum deviates from the natural 1/f slope, especially at high frequencies.
 *
 * 2. Benford's Law on 8×8 DCT Coefficients
 *    The leading digit of AC DCT coefficients from natural images obeys Benford's
 *    distribution. AI-generated images deviate because their statistics arise
 *    from a learned latent distribution, not from the multiplicative natural
 *    processes that produce Benford behaviour.
 *
 * Returns: { score, spectrumImageData, profileData, benfordChi2, ganGridRatio,
 *            slopeAlpha, stats, interpretation }
 */

const FFT_SIZE = 512;       // must be power of 2; image will be cropped/padded
const BENFORD  = [0, 0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.046];
const GAN_PEAK_THRESHOLD = 4.0;  // ratio of peak-at-halfNyquist to background

export async function analyzeFrequency(imageData) {
  const { data, width, height } = imageData;

  // ── 1. Convert to grayscale, downsample to FFT_SIZE × FFT_SIZE ────────
  const size = FFT_SIZE;
  const gray = downsampleGrayscale(data, width, height, size);

  // ── 2. Apply 2D FFT ────────────────────────────────────────────────────
  const re = new Float32Array(gray);          // copy
  const im = new Float32Array(size * size);   // zeros
  fft2d(re, im, size, size);

  // ── 3. Compute log power spectrum, FFT-shifted ─────────────────────────
  const power = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    power[i] = Math.log(1 + re[i] ** 2 + im[i] ** 2);
  }
  const shifted = fftShift2d(power, size, size);

  // ── 4. Normalise for visualisation ────────────────────────────────────
  const maxVal = Math.max(...shifted);
  const spectrumPixels = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const v = Math.round((shifted[i] / maxVal) * 255);
    spectrumPixels[i * 4    ] = v;
    spectrumPixels[i * 4 + 1] = v;
    spectrumPixels[i * 4 + 2] = v;
    spectrumPixels[i * 4 + 3] = 255;
  }
  const spectrumImageData = new ImageData(spectrumPixels, size, size);

  // ── 5. Radial average power profile ───────────────────────────────────
  const cx = size / 2, cy = size / 2;
  const maxR  = Math.floor(size / 2);
  const radialSum = new Float32Array(maxR);
  const radialCnt = new Float32Array(maxR);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const r = Math.round(Math.sqrt((x - cx) ** 2 + (y - cy) ** 2));
      if (r < maxR) {
        radialSum[r] += shifted[y * size + x];
        radialCnt[r]++;
      }
    }
  }
  const profile = new Float32Array(maxR);
  for (let r = 0; r < maxR; r++) {
    profile[r] = radialCnt[r] > 0 ? radialSum[r] / radialCnt[r] : 0;
  }

  // ── 6. Fit 1/f slope (log-log linear regression, skip DC) ─────────────
  const logR  = [], logP = [];
  for (let r = 2; r < maxR; r++) {
    if (profile[r] > 0) { logR.push(Math.log(r)); logP.push(Math.log(profile[r])); }
  }
  const { slope: slopeAlpha, r2 } = linearRegression(logR, logP);
  // Natural images: slope ≈ −2 to −4 (steep falloff)
  // AI images: slope tends to be flatter (closer to 0) or irregular

  // ── 7. GAN grid artefact — peaks at half-Nyquist ──────────────────────
  // In shifted spectrum, DC is at (cx, cy). GAN peaks at (cx±size/4, cy)
  // and (cx, cy±size/4) and (cx±size/4, cy±size/4).
  const halfR  = size / 4;
  const q      = Math.round(halfR);
  const bgR    = profile[Math.round(halfR * 1.5)] || 1;
  const peakH  = shifted[cy * size + (cx + q)];
  const peakV  = shifted[(cy + q) * size + cx];
  const peakD  = shifted[(cy + q) * size + (cx + q)];
  const ganGridRatio = Math.max(peakH, peakV, peakD) / (bgR + 0.001);

  // ── 8. High-frequency energy excess ───────────────────────────────────
  const midBand  = profile.slice(Math.floor(maxR * 0.2), Math.floor(maxR * 0.5));
  const highBand = profile.slice(Math.floor(maxR * 0.6));
  const midMean  = mean(midBand), highMean = mean(highBand);
  const hfRatio  = highMean / (midMean + 0.001);
  // AI diffusion: high frequencies often anomalously elevated (hfRatio > 0.6)

  // ── 9. Benford's Law on 8×8 DCT coefficients ──────────────────────────
  const benfordChi2 = computeBenfordChi2(gray, size);

  // ── 10. Composite score ────────────────────────────────────────────────
  let score = 0.5;

  // Slope signal: natural images have steep negative slope (< −2)
  const slopeScore = slopeAlpha > −1.2 ? 0.75 :
                     slopeAlpha > −1.8 ? 0.60 :
                     slopeAlpha > −2.5 ? 0.45 :
                     slopeAlpha > −3.5 ? 0.30 : 0.20;

  // GAN grid signal
  const gridScore  = ganGridRatio > GAN_PEAK_THRESHOLD ? 0.90 :
                     ganGridRatio > 2.5                ? 0.70 :
                     ganGridRatio > 1.5                ? 0.50 : 0.25;

  // Benford signal (chi-squared; natural images < 5, AI > 20)
  const benfordScore = benfordChi2 > 25 ? 0.80 :
                       benfordChi2 > 12 ? 0.60 :
                       benfordChi2 > 6  ? 0.45 : 0.25;

  // High-freq ratio
  const hfScore = hfRatio > 0.65 ? 0.75 :
                  hfRatio > 0.45 ? 0.55 :
                  hfRatio > 0.30 ? 0.40 : 0.25;

  // Weighted combination
  score = 0.35 * slopeScore + 0.25 * gridScore + 0.25 * benfordScore + 0.15 * hfScore;
  score = clamp(score, 0.05, 0.95);

  return {
    score,
    spectrumImageData,
    profileData: Array.from(profile),
    benfordChi2:   benfordChi2.toFixed(2),
    ganGridRatio:  ganGridRatio.toFixed(2),
    slopeAlpha:    slopeAlpha.toFixed(3),
    slopeR2:       r2.toFixed(3),
    hfRatio:       hfRatio.toFixed(3),
    stats: {
      spectralSlope: slopeAlpha.toFixed(3),
      ganGridPeak:   ganGridRatio.toFixed(2),
      benfordChi2:   benfordChi2.toFixed(2),
      hfRatio:       hfRatio.toFixed(3),
    },
    interpretation: buildInterpretation(slopeAlpha, ganGridRatio, benfordChi2, hfRatio, score),
  };
}

// ── Benford's Law ─────────────────────────────────────────────────────────

function computeBenfordChi2(gray, size) {
  const digits = new Array(10).fill(0);
  const BLOCK  = 8;
  const blocks = Math.floor(size / BLOCK);

  for (let by = 0; by < blocks; by++) {
    for (let bx = 0; bx < blocks; bx++) {
      const block = [];
      for (let y = 0; y < BLOCK; y++) {
        for (let x = 0; x < BLOCK; x++) {
          block.push(gray[(by * BLOCK + y) * size + (bx * BLOCK + x)]);
        }
      }
      const coeffs = dct2dBlock8(block);
      // Skip DC (index 0,0)
      for (let k = 1; k < coeffs.length; k++) {
        const v = Math.abs(coeffs[k]);
        if (v < 1) continue;
        const d = parseInt(v.toExponential()[0]);
        if (d >= 1 && d <= 9) digits[d]++;
      }
    }
  }

  const total = digits.slice(1).reduce((a, b) => a + b, 0);
  if (total === 0) return 0;

  let chi2 = 0;
  for (let d = 1; d <= 9; d++) {
    const obs = digits[d] / total;
    const exp = BENFORD[d];
    chi2 += (obs - exp) ** 2 / exp;
  }
  return chi2;
}

/** Fast 2D 8×8 DCT-II using separable 1D transforms */
function dct2dBlock8(block) {
  const N    = 8;
  const out  = new Float32Array(N * N);
  const tmp  = new Float32Array(N * N);
  const k2N  = Math.PI / (2 * N);

  // Row DCTs
  for (let r = 0; r < N; r++) {
    for (let k = 0; k < N; k++) {
      let s = 0;
      for (let n = 0; n < N; n++) s += block[r * N + n] * Math.cos((2 * n + 1) * k * k2N);
      tmp[r * N + k] = s;
    }
  }
  // Column DCTs
  for (let c = 0; c < N; c++) {
    for (let k = 0; k < N; k++) {
      let s = 0;
      for (let n = 0; n < N; n++) s += tmp[n * N + c] * Math.cos((2 * n + 1) * k * k2N);
      out[k * N + c] = s;
    }
  }
  return out;
}

// ── 1D Cooley-Tukey FFT (in-place, power-of-2 length) ────────────────────

function fft1d(re, im) {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  // Butterfly
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wR = Math.cos(ang), wI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curR = 1, curI = 0;
      for (let j = 0; j < len >> 1; j++) {
        const uR = re[i + j], uI = im[i + j];
        const vR = re[i + j + (len>>1)] * curR - im[i + j + (len>>1)] * curI;
        const vI = re[i + j + (len>>1)] * curI + im[i + j + (len>>1)] * curR;
        re[i + j            ] = uR + vR;
        im[i + j            ] = uI + vI;
        re[i + j + (len>>1) ] = uR - vR;
        im[i + j + (len>>1) ] = uI - vI;
        [curR, curI] = [curR * wR - curI * wI, curR * wI + curI * wR];
      }
    }
  }
}

/** 2D FFT — apply 1D FFT to each row then each column */
function fft2d(re, im, W, H) {
  // Rows
  for (let y = 0; y < H; y++) {
    const rowRe = re.slice(y * W, y * W + W);
    const rowIm = im.slice(y * W, y * W + W);
    fft1d(rowRe, rowIm);
    re.set(rowRe, y * W);
    im.set(rowIm, y * W);
  }
  // Columns
  const colRe = new Float32Array(H);
  const colIm = new Float32Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { colRe[y] = re[y * W + x]; colIm[y] = im[y * W + x]; }
    fft1d(colRe, colIm);
    for (let y = 0; y < H; y++) { re[y * W + x] = colRe[y]; im[y * W + x] = colIm[y]; }
  }
}

/** Shift zero-frequency component to centre */
function fftShift2d(arr, W, H) {
  const out  = new Float32Array(W * H);
  const hW = W >> 1, hH = H >> 1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const nx = (x + hW) % W;
      const ny = (y + hH) % H;
      out[ny * W + nx] = arr[y * W + x];
    }
  }
  return out;
}

// ── Image processing helpers ──────────────────────────────────────────────

function downsampleGrayscale(rgba, srcW, srcH, dstSize) {
  // Bilinear downsample + grayscale
  const out   = new Float32Array(dstSize * dstSize);
  const scaleX = srcW / dstSize;
  const scaleY = srcH / dstSize;
  for (let dy = 0; dy < dstSize; dy++) {
    for (let dx = 0; dx < dstSize; dx++) {
      const sx = (dx + 0.5) * scaleX - 0.5;
      const sy = (dy + 0.5) * scaleY - 0.5;
      const x0 = Math.max(0, Math.floor(sx));
      const y0 = Math.max(0, Math.floor(sy));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const y1 = Math.min(srcH - 1, y0 + 1);
      const tx = sx - x0, ty = sy - y0;
      const i00 = (y0 * srcW + x0) * 4, i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4, i11 = (y1 * srcW + x1) * 4;
      const r = bilin(rgba[i00], rgba[i10], rgba[i01], rgba[i11], tx, ty);
      const g = bilin(rgba[i00+1], rgba[i10+1], rgba[i01+1], rgba[i11+1], tx, ty);
      const b = bilin(rgba[i00+2], rgba[i10+2], rgba[i01+2], rgba[i11+2], tx, ty);
      out[dy * dstSize + dx] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
  }
  return out;
}

function bilin(v00, v10, v01, v11, tx, ty) {
  return (v00 * (1 - tx) + v10 * tx) * (1 - ty) +
         (v01 * (1 - tx) + v11 * tx) * ty;
}

// ── Statistics helpers ────────────────────────────────────────────────────

function mean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length ? s / arr.length : 0;
}

function linearRegression(xs, ys) {
  const n     = xs.length;
  if (n < 2) return { slope: 0, intercept: 0, r2: 0 };
  const xMean = mean(xs), yMean = mean(ys);
  let ssXY = 0, ssXX = 0, ssYY = 0;
  for (let i = 0; i < n; i++) {
    ssXY += (xs[i] - xMean) * (ys[i] - yMean);
    ssXX += (xs[i] - xMean) ** 2;
    ssYY += (ys[i] - yMean) ** 2;
  }
  const slope     = ssXX ? ssXY / ssXX : 0;
  const intercept = yMean - slope * xMean;
  const r2        = ssXX && ssYY ? (ssXY ** 2) / (ssXX * ssYY) : 0;
  return { slope, intercept, r2 };
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ── Interpretation text ───────────────────────────────────────────────────

function buildInterpretation(slope, ganRatio, benford, hfRatio, score) {
  const lines = [];

  // Spectral slope
  if (slope > −1.2) {
    lines.push(`Spectral slope α = ${slope.toFixed(2)} (very flat). Natural images have α between −2 and −4. This extremely flat slope indicates the image lacks the typical 1/f falloff of real-world textures, which is a strong signal for AI generation.`);
  } else if (slope > −2.0) {
    lines.push(`Spectral slope α = ${slope.toFixed(2)} (slightly flat). This is at the boundary between typical real-photo slopes (−2 to −4) and AI-generated images. Mildly suspicious.`);
  } else {
    lines.push(`Spectral slope α = ${slope.toFixed(2)}. This falls within the expected 1/f range for natural photographic content.`);
  }

  // GAN grid
  if (ganRatio > GAN_PEAK_THRESHOLD) {
    lines.push(`Strong GAN grid artefact detected (peak ratio ${ganRatio.toFixed(1)}×). Periodic peaks at half-Nyquist frequencies in the 2D power spectrum are a well-known signature of transposed-convolution upsampling used by early GAN architectures.`);
  } else if (ganRatio > 2.0) {
    lines.push(`Weak GAN grid signature (peak ratio ${ganRatio.toFixed(1)}×). This is elevated above background but below the threshold for high confidence. May indicate mild upsampling artefacts.`);
  }

  // Benford
  if (benford > 20) {
    lines.push(`DCT coefficient Benford chi-squared = ${benford.toFixed(1)} (strongly non-Benford). Natural image DCT coefficients closely follow Benford's Law. This deviation indicates the image statistics do not arise from the multiplicative natural processes typical of real photographs.`);
  } else if (benford > 8) {
    lines.push(`DCT Benford chi-squared = ${benford.toFixed(1)} (moderately elevated). Benford deviation is above the typical range for unaltered photos.`);
  } else {
    lines.push(`DCT Benford chi-squared = ${benford.toFixed(1)} — consistent with natural image statistics.`);
  }

  lines.push(`High-frequency energy ratio: ${hfRatio.toFixed(3)} · Overall frequency score: ${(score * 100).toFixed(0)}%`);
  return lines;
}
