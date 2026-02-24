/**
 * Color Statistics Analysis
 *
 * Real photographs exhibit predictable colour properties arising from physics:
 *  • Camera colour matrices (distinct R/G/B channel relationships)
 *  • Natural chromatic aberration — lateral colour fringing at high-contrast edges
 *  • Shot-noise-driven RGB histogram roughness
 *  • Wide hue and chroma distributions reflecting real-world scene diversity
 *
 * AI-generated images often show:
 *  • Unnaturally smooth RGB histograms (too few sharp transitions)
 *  • Absent or geometrically incorrect chromatic aberration
 *  • Narrower chroma/hue distributions (training data bias towards vivid images)
 *  • Higher inter-channel correlation (R ≈ G ≈ B in smooth regions)
 *  • Unusual channel mean ratios (off-white balance)
 *
 * Returns: { score, histogramData, stats, interpretation }
 */

export function analyzeColor(imageData) {
  const { data, width, height } = imageData;
  const n = width * height;

  // ── 1. Build per-channel histograms (256 bins) ────────────────────────
  const histR = new Int32Array(256);
  const histG = new Int32Array(256);
  const histB = new Int32Array(256);

  const rVals = new Float32Array(n);
  const gVals = new Float32Array(n);
  const bVals = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    histR[r]++; histG[g]++; histB[b]++;
    rVals[i] = r; gVals[i] = g; bVals[i] = b;
  }

  // ── 2. Histogram smoothness (2nd-derivative roughness) ────────────────
  // AI images: smoother histograms → lower roughness
  // Real photos: more peaks/valleys → higher roughness
  const rSmooth = histogramRoughness(histR);
  const gSmooth = histogramRoughness(histG);
  const bSmooth = histogramRoughness(histB);
  const avgRoughness = (rSmooth + gSmooth + bSmooth) / 3;

  // ── 3. Channel statistics ─────────────────────────────────────────────
  const rMean = mean(rVals), gMean = mean(gVals), bMean = mean(bVals);
  const rStd  = stdDev(rVals, rMean);
  const gStd  = stdDev(gVals, gMean);
  const bStd  = stdDev(bVals, bMean);

  // ── 4. Cross-channel correlation ──────────────────────────────────────
  const rgCorr = pearsonCorr(rVals, gVals);
  const rbCorr = pearsonCorr(rVals, bVals);
  const gbCorr = pearsonCorr(gVals, bVals);
  const avgChannelCorr = (Math.abs(rgCorr) + Math.abs(rbCorr) + Math.abs(gbCorr)) / 3;
  // AI images: inter-channel correlation tends to be higher in smooth regions

  // ── 5. Hue distribution entropy ───────────────────────────────────────
  const hueHist = new Int32Array(36);  // 10° bins
  for (let i = 0; i < n; i++) {
    const r = rVals[i] / 255, g = gVals[i] / 255, b = bVals[i] / 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const chroma = max - min;
    if (chroma < 0.1) continue;  // skip near-grey pixels
    let hue;
    if (max === r)      hue = ((g - b) / chroma + 6) % 6;
    else if (max === g) hue = (b - r) / chroma + 2;
    else                hue = (r - g) / chroma + 4;
    hueHist[Math.floor(hue * 6) % 36]++;
  }
  const hueEntropy = shannonEntropy(hueHist);
  // Real photos: high hue entropy (diverse colours)
  // AI images: often concentrated hue distribution

  // ── 6. Chroma variance ────────────────────────────────────────────────
  const chromas = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rVals[i] / 255, g = gVals[i] / 255, b = bVals[i] / 255;
    chromas[i] = Math.max(r, g, b) - Math.min(r, g, b);
  }
  const chromaMean = mean(chromas);
  const chromaStd  = stdDev(chromas, chromaMean);
  const chromaCV   = chromaStd / (chromaMean + 0.001);

  // ── 7. Lateral Chromatic Aberration (LCA) ─────────────────────────────
  // At sharp edges, real lenses shift R and B channels relative to G by 1-3 px.
  // AI images have zero or anomalous LCA.
  const lcaScore = measureLCA(data, width, height);

  // ── 8. Score ──────────────────────────────────────────────────────────
  // Low roughness → AI; real photos have rough histograms
  const roughScore = avgRoughness < 50  ? 0.80 :
                     avgRoughness < 150 ? 0.62 :
                     avgRoughness < 400 ? 0.44 :
                     avgRoughness < 800 ? 0.30 : 0.18;

  // High cross-channel correlation → AI
  const corrScore  = avgChannelCorr > 0.95 ? 0.80 :
                     avgChannelCorr > 0.90 ? 0.65 :
                     avgChannelCorr > 0.85 ? 0.50 :
                     avgChannelCorr > 0.75 ? 0.40 : 0.25;

  // Low hue entropy → AI
  const hueScore   = hueEntropy < 2.0 ? 0.75 :
                     hueEntropy < 2.8 ? 0.58 :
                     hueEntropy < 3.4 ? 0.44 :
                     hueEntropy < 4.0 ? 0.33 : 0.20;

  // LCA absent (close to 0) → possibly AI; strong LCA → real
  const lcaAIScore = lcaScore < 0.3 ? 0.70 :
                     lcaScore < 0.6 ? 0.50 :
                     lcaScore < 1.0 ? 0.35 : 0.22;

  const score = clamp(
    0.30 * roughScore + 0.25 * corrScore + 0.25 * hueScore + 0.20 * lcaAIScore,
    0.05, 0.95
  );

  return {
    score,
    histR: Array.from(histR),
    histG: Array.from(histG),
    histB: Array.from(histB),
    stats: {
      rMean: rMean.toFixed(1), gMean: gMean.toFixed(1), bMean: bMean.toFixed(1),
      rStd:  rStd.toFixed(1),  gStd:  gStd.toFixed(1),  bStd:  bStd.toFixed(1),
      histRoughness:     avgRoughness.toFixed(0),
      channelCorr:       avgChannelCorr.toFixed(3),
      hueEntropy:        hueEntropy.toFixed(2),
      chromaCV:          chromaCV.toFixed(3),
      lcaScore:          lcaScore.toFixed(3),
    },
    interpretation: buildInterpretation(avgRoughness, avgChannelCorr, hueEntropy, lcaScore, score),
  };
}

// ── Histogram analysis ────────────────────────────────────────────────────

function histogramRoughness(hist) {
  let roughness = 0;
  for (let i = 1; i < 255; i++) {
    // 2nd derivative of histogram (discrete Laplacian)
    roughness += Math.abs(hist[i + 1] - 2 * hist[i] + hist[i - 1]);
  }
  return roughness;
}

// ── Lateral Chromatic Aberration proxy ───────────────────────────────────
// Measure the average sub-pixel shift between R and B edge positions
// by comparing gradient peak locations in a sample of columns

function measureLCA(rgba, W, H) {
  const STRIDE = Math.max(1, Math.floor(W / 60));
  let totalShift = 0, count = 0;

  for (let x = STRIDE; x < W - STRIDE; x += STRIDE) {
    let maxGrad = 0, maxY = 0;
    // Detect strongest horizontal edge in this column (G channel)
    for (let y = 2; y < H - 2; y++) {
      const g = (rgba[(y * W + x) * 4 + 1] + rgba[((y - 1) * W + x) * 4 + 1]) / 2;
      const grad = Math.abs(rgba[((y + 1) * W + x) * 4 + 1] - rgba[((y - 1) * W + x) * 4 + 1]);
      if (grad > maxGrad) { maxGrad = grad; maxY = y; }
    }
    if (maxGrad < 30 || maxY < 2 || maxY > H - 3) continue;

    // Find R and B peak positions using sub-pixel interpolation
    const rPeak = subpixelPeak(rgba, maxY, x, W, 0);
    const bPeak = subpixelPeak(rgba, maxY, x, W, 2);
    totalShift += Math.abs(rPeak - bPeak);
    count++;
  }
  return count > 0 ? totalShift / count : 0;
}

function subpixelPeak(rgba, y, x, W, ch) {
  const ym = Math.max(0, y - 1), yp = Math.min(W - 1, y + 1);
  const gm = rgba[(ym * W + x) * 4 + ch];
  const g0 = rgba[(y  * W + x) * 4 + ch];
  const gp = rgba[(yp * W + x) * 4 + ch];
  const denom = gm - 2 * g0 + gp;
  return denom !== 0 ? y - (gp - gm) / (2 * denom) : y;
}

// ── Statistics ────────────────────────────────────────────────────────────

function mean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length ? s / arr.length : 0;
}

function stdDev(arr, m) {
  if (m === undefined) m = mean(arr);
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += (arr[i] - m) ** 2;
  return Math.sqrt(s / arr.length);
}

function pearsonCorr(xs, ys) {
  const n = xs.length;
  const mx = mean(xs), my = mean(ys);
  let num = 0, dX = 0, dY = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    dX  += (xs[i] - mx) ** 2;
    dY  += (ys[i] - my) ** 2;
  }
  return Math.sqrt(dX * dY) ? num / Math.sqrt(dX * dY) : 0;
}

function shannonEntropy(hist) {
  const total = hist.reduce ? hist.reduce((a, b) => a + b, 0) :
                Array.from(hist).reduce((a, b) => a + b, 0);
  if (!total) return 0;
  let H = 0;
  for (const v of hist) {
    if (v > 0) { const p = v / total; H -= p * Math.log2(p); }
  }
  return H;
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ── Interpretation ────────────────────────────────────────────────────────

function buildInterpretation(roughness, channelCorr, hueEntropy, lca, score) {
  const lines = [];

  if (roughness < 100) {
    lines.push(`RGB histogram roughness: ${roughness.toFixed(0)} (very smooth). Real photographs have grainy, textured histograms due to sensor noise and JPEG quantisation; AI images produce unnaturally smooth distributions. This is a notable indicator of AI generation.`);
  } else if (roughness < 350) {
    lines.push(`RGB histogram roughness: ${roughness.toFixed(0)} (moderately smooth). Below the typical range for unprocessed photographs. May indicate heavy editing, heavy JPEG compression, or AI generation.`);
  } else {
    lines.push(`RGB histogram roughness: ${roughness.toFixed(0)} — within the range expected for natural camera-captured images.`);
  }

  if (channelCorr > 0.92) {
    lines.push(`Inter-channel correlation: ${channelCorr.toFixed(3)} (very high). Real-world scenes produce colour diversity that separates R, G, B channels. Extremely high correlation across all channels can indicate AI-generated content where colour is synthesised uniformly.`);
  } else {
    lines.push(`Inter-channel correlation: ${channelCorr.toFixed(3)} — within normal range for photographic content.`);
  }

  if (hueEntropy < 2.5) {
    lines.push(`Hue distribution entropy: ${hueEntropy.toFixed(2)} bits (narrow hue range). A limited variety of hues is more typical of AI images that synthesise idealised colour palettes than of photographs of real scenes.`);
  } else {
    lines.push(`Hue distribution entropy: ${hueEntropy.toFixed(2)} bits — diverse colour distribution consistent with real photographic content.`);
  }

  if (lca < 0.4) {
    lines.push(`Lateral chromatic aberration: ${lca.toFixed(3)} px (essentially absent). Real photographic lenses produce measurable lateral colour fringing at high-contrast edges due to refractive dispersion; the complete absence of this effect is more consistent with AI generation.`);
  } else {
    lines.push(`Lateral chromatic aberration: ${lca.toFixed(3)} px — detectable lens-like colour fringing at edges is a positive indicator for real photographic origin.`);
  }

  lines.push(`Overall colour AI probability: ${(score * 100).toFixed(0)}%`);
  return lines;
}
