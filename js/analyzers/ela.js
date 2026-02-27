/**
 * Error Level Analysis (ELA)
 *
 * ELA re-compresses the image at a known JPEG quality level and measures the
 * per-pixel difference between the original and re-compressed version.
 *
 * Key insight:
 *  - Real camera JPEG photos already contain compression artifacts. Re-compressing
 *    them shows non-uniform differences — edges and textures change differently
 *    from flat areas.
 *  - AI-generated images (especially PNG exports from diffusion models) have never
 *    been through a JPEG pipeline; their ELA appears very uniform or shows
 *    characteristic "rainbow" colour banding.
 *  - GAN outputs that were saved as JPEG exhibit unnaturally low overall ELA
 *    because the generator already "pre-learned" smooth gradients.
 *
 * Returns: { score, elaImageData, stats, interpretation }
 *   score — 0 (definitely real) … 1 (definitely AI)
 */

const JPEG_QUALITY = 0.75;   // re-compress quality
const AMPLIFY      = 12;     // difference amplification factor
const BLOCK_SIZE   = 16;     // block size for regional statistics

export async function analyzeELA(imgElement, originalCanvas, originalCtx) {
  const W = originalCanvas.width;
  const H = originalCanvas.height;

  // ── 1. Get original pixels ────────────────────────────────────────────
  const origPixels = originalCtx.getImageData(0, 0, W, H);

  // ── 2. Re-compress to JPEG and decode ─────────────────────────────────
  const jpegBlob   = await canvasToJpegBlob(originalCanvas, JPEG_QUALITY);
  const recompImg  = await blobToImageBitmap(jpegBlob);

  const tempCanvas = new OffscreenCanvas(W, H);
  const tempCtx    = tempCanvas.getContext('2d');
  tempCtx.drawImage(recompImg, 0, 0);
  const recompPixels = tempCtx.getImageData(0, 0, W, H);

  // ── 3. Compute amplified difference ───────────────────────────────────
  const elaData   = new Uint8ClampedArray(W * H * 4);
  const elaGray   = new Float32Array(W * H);       // luminance ELA values

  for (let i = 0; i < origPixels.data.length; i += 4) {
    const dR = Math.abs(origPixels.data[i    ] - recompPixels.data[i    ]);
    const dG = Math.abs(origPixels.data[i + 1] - recompPixels.data[i + 1]);
    const dB = Math.abs(origPixels.data[i + 2] - recompPixels.data[i + 2]);

    elaData[i    ] = Math.min(dR * AMPLIFY, 255);
    elaData[i + 1] = Math.min(dG * AMPLIFY, 255);
    elaData[i + 2] = Math.min(dB * AMPLIFY, 255);
    elaData[i + 3] = 255;

    const pixIdx = i / 4;
    elaGray[pixIdx] = (dR + dG + dB) / 3;
  }

  // ── 4. Pixel-level statistics ─────────────────────────────────────────
  const mean  = computeMean(elaGray);
  const std   = computeStd(elaGray, mean);
  const cv    = std / (mean + 0.001);   // coefficient of variation

  // ── 5. Block-level statistics (16×16 blocks) ──────────────────────────
  const blockMeans = [];
  for (let by = 0; by + BLOCK_SIZE <= H; by += BLOCK_SIZE) {
    for (let bx = 0; bx + BLOCK_SIZE <= W; bx += BLOCK_SIZE) {
      let sum = 0, cnt = 0;
      for (let y = by; y < by + BLOCK_SIZE; y++) {
        for (let x = bx; x < bx + BLOCK_SIZE; x++) {
          sum += elaGray[y * W + x];
          cnt++;
        }
      }
      blockMeans.push(sum / cnt);
    }
  }
  const blockMean = computeMean(new Float32Array(blockMeans));
  const blockStd  = computeStd(new Float32Array(blockMeans), blockMean);
  const blockCV   = blockStd / (blockMean + 0.001);

  // ── 6. Colour channel divergence (rainbow artefact check) ─────────────
  // AI images: R/G/B ELA channels diverge unexpectedly
  let rSum = 0, gSum = 0, bSum = 0;
  for (let i = 0; i < origPixels.data.length; i += 4) {
    rSum += Math.abs(origPixels.data[i    ] - recompPixels.data[i    ]);
    gSum += Math.abs(origPixels.data[i + 1] - recompPixels.data[i + 1]);
    bSum += Math.abs(origPixels.data[i + 2] - recompPixels.data[i + 2]);
  }
  const px      = W * H;
  const rMean   = rSum / px, gMean = gSum / px, bMean = bSum / px;
  const chMax   = Math.max(rMean, gMean, bMean);
  const chMin   = Math.min(rMean, gMean, bMean);
  const channelDivergence = chMax > 0 ? (chMax - chMin) / chMax : 0;

  // ── 7. Score ──────────────────────────────────────────────────────────
  // Low blockCV → uniform ELA → AI-like
  // High channelDivergence with low blockCV → extra indicator
  let score = 0.5;

  if      (blockCV < 0.15) score = 0.88;
  else if (blockCV < 0.30) score = 0.72 - (blockCV - 0.15) * 1.0;
  else if (blockCV < 0.55) score = 0.57 - (blockCV - 0.30) * 1.0;
  else if (blockCV < 0.85) score = 0.32 - (blockCV - 0.55) * 0.5;
  else                     score = 0.17;

  // Bonus if channel colours diverge unusually (rainbow artefact)
  if (channelDivergence > 0.35) score = Math.min(score + 0.12, 0.95);

  score = clamp(score, 0.05, 0.95);

  const elaImageData = new ImageData(elaData, W, H);

  return {
    score,
    elaImageData,
    stats: {
      mean:              mean.toFixed(2),
      std:               std.toFixed(2),
      cv:                cv.toFixed(3),
      blockCV:           blockCV.toFixed(3),
      channelDivergence: channelDivergence.toFixed(3),
    },
    interpretation: buildInterpretation(blockCV, channelDivergence, score),
  };
}

// ── Helpers ───────────────────────────────────────────────────────────────

function buildInterpretation(blockCV, channelDiv, score) {
  const lines = [];
  if (blockCV < 0.25) {
    lines.push('Extremely uniform ELA distribution detected across 16×16 blocks. Real photographs almost always show high regional variance — different textures, edges and colours compress at different rates. This uniformity is a strong indicator of AI generation.');
  } else if (blockCV < 0.45) {
    lines.push('Moderately uniform ELA pattern. Some regional variation exists, but it is below what is typical for natural photos. This is mildly suggestive of AI generation or heavy post-processing.');
  } else if (blockCV < 0.75) {
    lines.push('Mixed ELA variation. The block-level coefficient of variation is within a range shared by both lightly edited photographs and AI images. The ELA signal is inconclusive; other signals carry more weight.');
  } else {
    lines.push('Strong regional ELA variation consistent with a real photograph. Areas with edges and textures show distinctly higher ELA than smooth regions, which is the expected behaviour for an image with a natural JPEG history.');
  }
  if (channelDiv > 0.35) {
    lines.push('Significant colour-channel divergence detected in the ELA map (a "rainbow" artefact). This pattern sometimes appears when image-generation pipelines introduce channel-specific processing that differs from standard camera pipelines.');
  }
  lines.push(`Block coefficient of variation: ${blockCV.toFixed(3)} · Channel divergence: ${channelDiv.toFixed(3)} · AI probability estimate: ${(score * 100).toFixed(0)}%`);
  return lines;
}

async function canvasToJpegBlob(canvas, quality) {
  // HTMLCanvasElement.toBlob
  if (canvas.toBlob) {
    return new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', quality));
  }
  // OffscreenCanvas.convertToBlob
  return canvas.convertToBlob({ type: 'image/jpeg', quality });
}

async function blobToImageBitmap(blob) {
  return createImageBitmap(blob);
}

function computeMean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function computeStd(arr, mean) {
  let v = 0;
  for (let i = 0; i < arr.length; i++) v += (arr[i] - mean) ** 2;
  return Math.sqrt(v / arr.length);
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
