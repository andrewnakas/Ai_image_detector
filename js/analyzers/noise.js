/**
 * Noise Pattern Analysis + LBP Texture Analysis
 *
 * Two complementary noise-based techniques:
 *
 * 1. Noise Residual Analysis (PRNU-inspired)
 *    Real cameras produce Photo Response Non-Uniformity (PRNU) — spatially
 *    correlated noise that is consistent across images from the same sensor.
 *    We approximate this by:
 *    a) Extracting the high-pass noise residual (original − denoised)
 *    b) Checking whether darker image regions have higher noise variance
 *       (real cameras: shot noise is Poisson → noisier in shadows)
 *    c) Checking spatial autocorrelation of the noise map
 *
 * 2. Local Binary Pattern (LBP) Texture Uniformity
 *    AI-generated images tend to have unnaturally smooth textures at the
 *    microscopic level — reduced entropy in the LBP histogram compared to
 *    real photographs of the same resolution.
 *
 * Returns: { score, noiseImageData, stats, interpretation }
 */

const BLUR_RADIUS = 3;     // Gaussian sigma for denoising
const LBP_SAMPLE  = 256;   // max side length for LBP (resized)

export async function analyzeNoise(imageData) {
  const { data, width, height } = imageData;

  // ── 1. Convert to grayscale float ─────────────────────────────────────
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }

  // ── 2. Denoise with a Gaussian blur ───────────────────────────────────
  const blurred  = gaussianBlur(gray, width, height, BLUR_RADIUS);
  const noiseMap = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    noiseMap[i] = gray[i] - blurred[i];
  }

  // ── 3. Build visual noise image (amplified, centred at 128) ───────────
  const noisePixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const v = Math.round(noiseMap[i] * 8 + 128);
    const c = Math.max(0, Math.min(255, v));
    noisePixels[i * 4    ] = c;
    noisePixels[i * 4 + 1] = c;
    noisePixels[i * 4 + 2] = c;
    noisePixels[i * 4 + 3] = 255;
  }
  const noiseImageData = new ImageData(noisePixels, width, height);

  // ── 4. Regional brightness vs noise-variance correlation ──────────────
  // Divide image into 32×32 blocks; record (mean brightness, noise variance)
  const BLOCK = 32;
  const blocks = [];
  for (let by = 0; by + BLOCK <= height; by += BLOCK) {
    for (let bx = 0; bx + BLOCK <= width; bx += BLOCK) {
      let bSum = 0, nVarSum = 0, cnt = 0;
      for (let y = by; y < by + BLOCK; y++) {
        for (let x = bx; x < bx + BLOCK; x++) {
          bSum   += gray[y * width + x];
          nVarSum += noiseMap[y * width + x] ** 2;
          cnt++;
        }
      }
      blocks.push({ brightness: bSum / cnt, noiseVar: nVarSum / cnt });
    }
  }

  // Pearson correlation: bright regions should have less noise in real cameras
  const brightnessArr = blocks.map(b => b.brightness);
  const noiseVarArr   = blocks.map(b => b.noiseVar);
  const brightNoiseCorr = pearsonCorr(brightnessArr, noiseVarArr);
  // Real cameras: brightNoiseCorr < 0 (brighter → less shot noise)
  // AI images: correlation is near 0 (no shot-noise relationship)

  // ── 5. Noise uniformity (spatial variance of local std) ────────────────
  const localStdArr = noiseVarArr.map(v => Math.sqrt(v));
  const localStdMean = mean(localStdArr);
  const localStdCV   = stdDev(localStdArr) / (localStdMean + 0.001);
  // Low CV → uniform noise across image → AI-like
  // High CV → noise varies regionally → camera-like

  // ── 6. Noise spatial autocorrelation at lag 1 ─────────────────────────
  // Real PRNU: positively autocorrelated (same "hot pixels" repeat)
  // AI noise: near-zero autocorrelation (uncorrelated noise)
  const autoCorr = spatialAutoCorr(noiseMap, width, height, 1);

  // ── 7. LBP texture entropy ─────────────────────────────────────────────
  const lbpSize = Math.min(width, height, LBP_SAMPLE);
  const graySmall = downsampleGray(gray, width, height, lbpSize, lbpSize);
  const lbpEntropy = computeLBPEntropy(graySmall, lbpSize, lbpSize);
  // Typical real photo LBP entropy: 4.0–7.5 bits
  // Typical AI LBP entropy: 3.0–5.5 bits (smoother textures)

  // ── 8. Score ──────────────────────────────────────────────────────────
  // brightNoiseCorr < −0.3 → real (shot noise present)
  // brightNoiseCorr > −0.1 → possibly AI
  const corrScore = brightNoiseCorr < −0.35 ? 0.15 :
                    brightNoiseCorr < −0.20 ? 0.30 :
                    brightNoiseCorr < −0.05 ? 0.50 :
                    brightNoiseCorr <  0.10 ? 0.65 : 0.78;

  // localStdCV: low → AI, high → real
  const cvScore = localStdCV < 0.15 ? 0.82 :
                  localStdCV < 0.30 ? 0.65 :
                  localStdCV < 0.50 ? 0.48 :
                  localStdCV < 0.80 ? 0.33 : 0.20;

  // LBP entropy: lower → AI
  const lbpScore = lbpEntropy < 4.0 ? 0.80 :
                   lbpEntropy < 5.0 ? 0.62 :
                   lbpEntropy < 5.8 ? 0.48 :
                   lbpEntropy < 6.5 ? 0.35 : 0.22;

  // Autocorr: positive real-world PRNU
  const acScore = autoCorr > 0.15 ? 0.20 :
                  autoCorr > 0.05 ? 0.35 :
                  autoCorr >  0   ? 0.48 : 0.62;

  const score = clamp(
    0.35 * corrScore + 0.25 * cvScore + 0.25 * lbpScore + 0.15 * acScore,
    0.05, 0.95
  );

  return {
    score,
    noiseImageData,
    stats: {
      brightNoiseCorr: brightNoiseCorr.toFixed(3),
      noiseCV:         localStdCV.toFixed(3),
      lbpEntropy:      lbpEntropy.toFixed(2),
      autoCorr:        autoCorr.toFixed(3),
    },
    interpretation: buildInterpretation(brightNoiseCorr, localStdCV, lbpEntropy, autoCorr, score),
  };
}

// ── Gaussian Blur ─────────────────────────────────────────────────────────

function gaussianBlur(gray, W, H, sigma) {
  const kRadius = Math.ceil(3 * sigma);
  const k       = buildGaussKernel(sigma, kRadius);
  const tmp     = new Float32Array(W * H);
  const out     = new Float32Array(W * H);

  // Horizontal pass
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let sum = 0, w = 0;
      for (let d = -kRadius; d <= kRadius; d++) {
        const xx = Math.max(0, Math.min(W - 1, x + d));
        const kv = k[d + kRadius];
        sum += gray[y * W + xx] * kv;
        w   += kv;
      }
      tmp[y * W + x] = sum / w;
    }
  }
  // Vertical pass
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let sum = 0, w = 0;
      for (let d = -kRadius; d <= kRadius; d++) {
        const yy = Math.max(0, Math.min(H - 1, y + d));
        const kv = k[d + kRadius];
        sum += tmp[yy * W + x] * kv;
        w   += kv;
      }
      out[y * W + x] = sum / w;
    }
  }
  return out;
}

function buildGaussKernel(sigma, radius) {
  const k = new Float32Array(2 * radius + 1);
  for (let i = -radius; i <= radius; i++) {
    k[i + radius] = Math.exp(-(i * i) / (2 * sigma * sigma));
  }
  return k;
}

// ── LBP ───────────────────────────────────────────────────────────────────

function computeLBPEntropy(gray, W, H) {
  const hist = new Float32Array(256);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const center = gray[y * W + x];
      const nb = [
        gray[(y-1)*W+(x-1)], gray[(y-1)*W+x], gray[(y-1)*W+(x+1)],
        gray[    y*W+(x+1)],
        gray[(y+1)*W+(x+1)], gray[(y+1)*W+x], gray[(y+1)*W+(x-1)],
        gray[    y*W+(x-1)],
      ];
      let code = 0;
      for (let b = 0; b < 8; b++) {
        if (nb[b] >= center) code |= (1 << b);
      }
      hist[code]++;
    }
  }
  const total = hist.reduce((a, b) => a + b, 0);
  let entropy = 0;
  for (let i = 0; i < 256; i++) {
    if (hist[i] > 0) {
      const p = hist[i] / total;
      entropy -= p * Math.log2(p);
    }
  }
  return entropy;
}

// ── Spatial autocorrelation at lag d ─────────────────────────────────────

function spatialAutoCorr(arr, W, H, lag) {
  const n    = W * H;
  const mu   = mean(Array.from(arr));
  let cov = 0, varr = 0;
  for (let y = 0; y < H - lag; y++) {
    for (let x = 0; x < W - lag; x++) {
      const a = arr[y * W + x] - mu;
      const b = arr[(y + lag) * W + (x + lag)] - mu;
      cov  += a * b;
      varr += a * a;
    }
  }
  return varr > 0 ? cov / varr : 0;
}

// ── Image helpers ─────────────────────────────────────────────────────────

function downsampleGray(gray, srcW, srcH, dstW, dstH) {
  const out   = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW, scaleY = srcH / dstH;
  for (let dy = 0; dy < dstH; dy++) {
    for (let dx = 0; dx < dstW; dx++) {
      const sx = Math.min(srcW - 1, Math.round((dx + 0.5) * scaleX - 0.5));
      const sy = Math.min(srcH - 1, Math.round((dy + 0.5) * scaleY - 0.5));
      out[dy * dstW + dx] = gray[sy * srcW + sx];
    }
  }
  return out;
}

// ── Statistics ────────────────────────────────────────────────────────────

function mean(arr) {
  let s = 0;
  for (const v of arr) s += v;
  return arr.length ? s / arr.length : 0;
}

function stdDev(arr) {
  const m = mean(arr);
  let s = 0;
  for (const v of arr) s += (v - m) ** 2;
  return Math.sqrt(s / arr.length);
}

function pearsonCorr(xs, ys) {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = mean(xs), my = mean(ys);
  let num = 0, dX = 0, dY = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    dX  += (xs[i] - mx) ** 2;
    dY  += (ys[i] - my) ** 2;
  }
  const denom = Math.sqrt(dX * dY);
  return denom ? num / denom : 0;
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ── Interpretation ────────────────────────────────────────────────────────

function buildInterpretation(brightNoiseCorr, localStdCV, lbpEntropy, autoCorr, score) {
  const lines = [];

  if (brightNoiseCorr < −0.25) {
    lines.push(`Brightness-noise correlation: ${brightNoiseCorr.toFixed(3)}. A negative correlation indicates that brighter image regions have less noise — exactly the Poisson shot-noise pattern expected from a real camera sensor. This is a good indicator of genuine photographic origin.`);
  } else if (brightNoiseCorr > 0.05) {
    lines.push(`Brightness-noise correlation: ${brightNoiseCorr.toFixed(3)}. The noise does not decrease in brighter areas, which contradicts the Poisson shot-noise model of real cameras. AI generators produce noise without this physical constraint.`);
  } else {
    lines.push(`Brightness-noise correlation: ${brightNoiseCorr.toFixed(3)}. This falls in an ambiguous range — both mildly edited real photos and some AI models can produce this pattern.`);
  }

  if (localStdCV < 0.25) {
    lines.push(`Noise spatial uniformity (CV = ${localStdCV.toFixed(3)}): the noise level is almost identical across all regions of the image. Real camera sensors produce regionally variable noise due to the Bayer CFA, lens vignetting, and ISO amplification patterns. This excessive uniformity is typical of AI generation.`);
  } else {
    lines.push(`Noise spatial coefficient of variation: ${localStdCV.toFixed(3)} — within the range expected for natural photographic noise.`);
  }

  if (lbpEntropy < 4.5) {
    lines.push(`LBP texture entropy: ${lbpEntropy.toFixed(2)} bits (low). Real photographic textures span a wide range of micro-patterns; AI images tend to have smoother, more repetitive local binary patterns, leading to lower entropy.`);
  } else {
    lines.push(`LBP texture entropy: ${lbpEntropy.toFixed(2)} bits — consistent with diverse texture patterns found in real photographs.`);
  }

  lines.push(`Spatial autocorrelation: ${autoCorr.toFixed(3)} · Noise AI probability: ${(score * 100).toFixed(0)}%`);
  return lines;
}
