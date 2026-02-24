/**
 * TruthLens — Main Application
 *
 * Orchestrates the full analysis pipeline:
 *   Upload → Preview → Run analyzers in parallel → Display results
 *
 * Weighted ensemble:
 *   Model (if loaded): 40%  |  ELA: 15%  |  Frequency: 15%
 *   Noise: 10%  |  Color: 10%  |  Metadata: 10%
 */

import { analyzeELA       } from './analyzers/ela.js';
import { analyzeFrequency } from './analyzers/frequency.js';
import { analyzeNoise     } from './analyzers/noise.js';
import { analyzeColor     } from './analyzers/color.js';
import { analyzeMetadata  } from './analyzers/metadata.js';
import { loadModels, runModelDetection, areModelsLoaded } from './analyzers/model.js';

// ── State ─────────────────────────────────────────────────────────────────
let currentFile    = null;
let currentResults = null;
let currentBlobURL = null;

// ── Element refs ──────────────────────────────────────────────────────────
const sectionUpload   = document.getElementById('section-upload');
const sectionAnalysis = document.getElementById('section-analysis');
const sectionResults  = document.getElementById('section-results');

const dropZone    = document.getElementById('drop-zone');
const fileInput   = document.getElementById('file-input');
const urlInput    = document.getElementById('url-input');
const urlBtn      = document.getElementById('url-btn');
const newAnalysisBtn    = document.getElementById('new-analysis-btn');
const downloadReportBtn = document.getElementById('download-report-btn');

// ── Bootstrap ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);

function init() {
  // File input
  fileInput.addEventListener('change', e => {
    const f = e.target.files?.[0];
    if (f) startAnalysis(f);
  });

  // Drag and drop
  dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop',      e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const f = e.dataTransfer.files?.[0];
    if (f && f.type.startsWith('image/')) startAnalysis(f);
  });

  // Paste from clipboard
  document.addEventListener('paste', e => {
    const item = Array.from(e.clipboardData.items).find(i => i.type.startsWith('image/'));
    if (item) startAnalysis(item.getAsFile());
  });

  // URL input
  urlBtn.addEventListener('click', () => {
    const url = urlInput.value.trim();
    if (url) fetchAndAnalyseURL(url);
  });
  urlInput.addEventListener('keydown', e => { if (e.key === 'Enter') urlBtn.click(); });

  // Results buttons
  newAnalysisBtn.addEventListener('click', () => showSection(sectionUpload));
  downloadReportBtn.addEventListener('click', downloadReport);

  // Tab switching
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
}

// ── URL fetch ─────────────────────────────────────────────────────────────

async function fetchAndAnalyseURL(url) {
  try {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    if (!blob.type.startsWith('image/')) throw new Error('URL is not an image');
    const file = new File([blob], 'image.jpg', { type: blob.type });
    startAnalysis(file);
  } catch (e) {
    alert('Could not load image from URL: ' + e.message);
  }
}

// ── Analysis entry point ──────────────────────────────────────────────────

async function startAnalysis(file) {
  currentFile = file;
  if (currentBlobURL) { URL.revokeObjectURL(currentBlobURL); currentBlobURL = null; }
  currentBlobURL = URL.createObjectURL(file);

  showSection(sectionAnalysis);
  buildStepsList();

  // ── Load and preview image ────────────────────────────────────────────
  const img = await loadImage(currentBlobURL);
  const previewCanvas = document.getElementById('preview-canvas');
  const pCtx = previewCanvas.getContext('2d', { willReadFrequently: true });
  drawFitImage(img, previewCanvas, pCtx, 480);

  document.getElementById('preview-info').textContent =
    `${img.naturalWidth} × ${img.naturalHeight} px · ${(file.size / 1024).toFixed(0)} KB · ${file.type || 'unknown'}`;

  // Working canvas (full resolution, capped at 2048px for performance)
  const maxDim = 1800;
  const scale  = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const W = Math.round(img.naturalWidth  * scale);
  const H = Math.round(img.naturalHeight * scale);

  const workCanvas = new OffscreenCanvas(W, H);
  const workCtx    = workCanvas.getContext('2d', { willReadFrequently: true });
  workCtx.drawImage(img, 0, 0, W, H);
  const imageData  = workCtx.getImageData(0, 0, W, H);

  // ── Run heuristic analyzers in parallel ───────────────────────────────
  const [elaR, fftR, noiseR, colorR, metaR] = await Promise.all([
    runStep('ela',      () => analyzeELA(img, workCanvas, workCtx)),
    runStep('frequency',() => analyzeFrequency(imageData)),
    runStep('noise',    () => analyzeNoise(imageData)),
    runStep('color',    () => analyzeColor(imageData)),
    runStep('metadata', () => analyzeMetadata(file)),
  ]);

  // ── Optional ML model step ─────────────────────────────────────────────
  let modelR = { score: null, loaded: false };
  if (areModelsLoaded()) {
    modelR = await runStep('model', () => runModelDetection(currentBlobURL));
  } else {
    setStepState('model', 'pending', 'Load in Neural Net tab');
  }

  // ── Compute ensemble score ─────────────────────────────────────────────
  const ensemble = computeEnsemble({ ela: elaR, frequency: fftR, noise: noiseR, color: colorR, metadata: metaR, model: modelR });
  currentResults = { ela: elaR, frequency: fftR, noise: noiseR, color: colorR, metadata: metaR, model: modelR, ensemble, img, file };

  showSection(sectionResults);
  renderResults(currentResults);
}

// ── Step runner ───────────────────────────────────────────────────────────

async function runStep(key, fn) {
  setStepState(key, 'running', 'Running…');
  try {
    const result = await fn();
    setStepState(key, 'done', result.score != null ? `${(result.score * 100).toFixed(0)}% AI` : 'Done');
    return result;
  } catch (err) {
    console.error(`[${key}]`, err);
    setStepState(key, 'error', err.message?.slice(0, 50) || 'Error');
    return { score: null, error: err.message };
  }
}

// ── Ensemble scoring ──────────────────────────────────────────────────────

function computeEnsemble({ ela, frequency, noise, color, metadata, model }) {
  // Hard override: definitive metadata signals
  if (metadata?.score >= 0.95) {
    return { score: clamp(metadata.score, 0.9, 0.99), method: 'metadata-override' };
  }

  const weights = {
    model:     model?.score != null ? 0.40 : 0,
    ela:       ela?.score    != null ? 0.15 : 0,
    frequency: frequency?.score != null ? 0.15 : 0,
    noise:     noise?.score  != null ? 0.12 : 0,
    color:     color?.score  != null ? 0.10 : 0,
    metadata:  metadata?.score != null ? 0.08 : 0,
  };

  const scores = {
    model:     model?.score,
    ela:       ela?.score,
    frequency: frequency?.score,
    noise:     noise?.score,
    color:     color?.score,
    metadata:  metadata?.score,
  };

  // If model not loaded, redistribute its weight proportionally
  if (weights.model === 0) {
    const redistribute = 0.40;
    const rest = ['ela','frequency','noise','color','metadata'];
    const restTotal = rest.reduce((s, k) => s + (weights[k] > 0 ? weights[k] : 0), 0);
    if (restTotal > 0) {
      for (const k of rest) {
        if (weights[k] > 0) weights[k] += redistribute * (weights[k] / restTotal);
      }
    }
  }

  let weightedSum = 0, totalWeight = 0;
  for (const [k, w] of Object.entries(weights)) {
    if (w > 0 && scores[k] != null) {
      weightedSum  += scores[k] * w;
      totalWeight  += w;
    }
  }

  const raw   = totalWeight > 0 ? weightedSum / totalWeight : 0.5;
  const score = clamp(raw, 0.03, 0.97);
  return { score, method: 'weighted-ensemble', weights, individualScores: scores };
}

// ── Render results ────────────────────────────────────────────────────────

function renderResults({ ela, frequency, noise, color, metadata, model, ensemble, img, file }) {
  const pct = Math.round(ensemble.score * 100);
  renderGauge(pct);
  renderVerdict(pct);
  renderSignalGrid({ ela, frequency, noise, color, metadata, model });
  renderOverviewCards({ ela, frequency, noise, color, metadata, model });

  renderELATab(ela, img);
  renderFrequencyTab(frequency, img);
  renderNoiseTab(noise, img);
  renderColorTab(color);
  renderMetadataTab(metadata, file);
  renderModelTab(model);
}

// ── Gauge ─────────────────────────────────────────────────────────────────

function renderGauge(pct) {
  const canvas = document.getElementById('gauge-canvas');
  const ctx    = canvas.getContext('2d');
  const cx = canvas.width / 2, cy = canvas.height / 2;
  const radius = 85;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Track
  ctx.beginPath();
  ctx.arc(cx, cy, radius, Math.PI * 0.75, Math.PI * 2.25);
  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth   = 14;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Arc fill
  const arcStart = Math.PI * 0.75;
  const arcEnd   = arcStart + (Math.PI * 1.5 * pct / 100);
  const gradient = ctx.createLinearGradient(cx - radius, cy, cx + radius, cy);
  gradient.addColorStop(0,   '#00e676');
  gradient.addColorStop(0.5, '#ffd740');
  gradient.addColorStop(1,   '#ff5252');

  ctx.beginPath();
  ctx.arc(cx, cy, radius, arcStart, arcEnd);
  ctx.strokeStyle = gradient;
  ctx.lineWidth   = 14;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Percentage text
  document.getElementById('gauge-pct').textContent = pct + '%';
  document.getElementById('gauge-pct').style.color =
    pct >= 70 ? '#ff5252' : pct >= 45 ? '#ffd740' : '#00e676';

  // Banner class
  const banner = document.getElementById('verdict-banner');
  banner.className = 'verdict-banner ' +
    (pct >= 70 ? 'ai' : pct >= 45 ? 'uncertain' : 'real');
}

function renderVerdict(pct) {
  const chip = document.getElementById('verdict-chip');
  const summary = document.getElementById('verdict-summary');

  let label, cssClass, text;
  if (pct >= 85) {
    label = '⚠ Almost Certainly AI-Generated'; cssClass = 'ai';
    text  = `Our analysis assigns ${pct}% AI probability. Multiple independent detection signals — pixel forensics, frequency analysis, and/or metadata — strongly converge on AI generation. Treat this image with high skepticism.`;
  } else if (pct >= 70) {
    label = 'Likely AI-Generated'; cssClass = 'ai';
    text  = `${pct}% AI probability. The majority of detection signals point toward AI generation. We cannot rule out heavy editing of a real photo, but synthetic origin is the most likely explanation.`;
  } else if (pct >= 55) {
    label = 'Possibly AI-Generated'; cssClass = 'likely-ai';
    text  = `${pct}% AI probability. Some signals suggest AI generation, but the evidence is mixed. This could be a heavily edited real photo, a hybrid composite, or a newer AI model that evades some heuristics.`;
  } else if (pct >= 35) {
    label = 'Uncertain / Inconclusive'; cssClass = 'uncertain';
    text  = `${pct}% AI probability. Signals conflict with one another. This may be a lightly edited real photograph, an artistic render, or a new AI model not well-represented in training data.`;
  } else if (pct >= 20) {
    label = 'Likely Real Photograph'; cssClass = 'likely-real';
    text  = `${pct}% AI probability. Most detection signals are consistent with a real camera-captured photograph. Minor anomalies may reflect post-processing or compression.`;
  } else {
    label = 'Appears to Be a Real Photograph'; cssClass = 'real';
    text  = `${pct}% AI probability. Strong evidence for photographic origin: camera metadata, natural noise patterns, and spectral properties all align with real-world capture.`;
  }

  chip.textContent  = label;
  chip.className    = `verdict-chip ${cssClass}`;
  summary.textContent = text;
}

// ── Signal grid ───────────────────────────────────────────────────────────

const SIGNAL_META = [
  { key: 'model',     label: 'Neural Net' },
  { key: 'ela',       label: 'ELA' },
  { key: 'frequency', label: 'Frequency' },
  { key: 'noise',     label: 'Noise' },
  { key: 'color',     label: 'Color' },
  { key: 'metadata',  label: 'Metadata' },
];

function renderSignalGrid(results) {
  const grid = document.getElementById('signal-grid');
  grid.innerHTML = SIGNAL_META.map(({ key, label }) => {
    const r     = results[key];
    const pct   = r?.score != null ? Math.round(r.score * 100) : null;
    const color = signalColor(pct);
    return `
      <div class="signal-item">
        <div class="signal-name">${label}</div>
        <div class="signal-score-wrap">
          <div class="signal-score" style="color:${color}">${pct != null ? pct + '%' : '—'}</div>
          <div class="signal-bar-bg">
            <div class="signal-bar-fill" style="width:${pct ?? 0}%;background:${color}"></div>
          </div>
        </div>
      </div>`;
  }).join('');
}

// ── Overview cards ────────────────────────────────────────────────────────

function renderOverviewCards(results) {
  const grid = document.getElementById('overview-grid');
  grid.innerHTML = SIGNAL_META.map(({ key, label }) => {
    const r   = results[key];
    const pct = r?.score != null ? Math.round(r.score * 100) : null;
    const color = signalColor(pct);
    const verdict = pct == null ? 'N/A' :
                    pct >= 70 ? 'Suspicious' : pct >= 45 ? 'Mixed' : 'Natural';
    return `
      <div class="overview-card">
        <div class="overview-card-title">${label}</div>
        <div class="overview-card-score" style="color:${color}">${pct != null ? pct + '%' : '—'}</div>
        <div class="overview-card-bar">
          <div class="overview-card-fill" style="width:${pct ?? 0}%;background:${color}"></div>
        </div>
        <div class="overview-card-label">${verdict}</div>
      </div>`;
  }).join('');
}

// ── ELA tab ───────────────────────────────────────────────────────────────

function renderELATab(result, img) {
  if (!result?.elaImageData) return;
  const W = result.elaImageData.width, H = result.elaImageData.height;

  // Original
  const orig = document.getElementById('ela-original-canvas');
  orig.width = W; orig.height = H;
  orig.getContext('2d').drawImage(img, 0, 0, W, H);

  // ELA heatmap — apply a colour map for better visibility
  const elaCanvas = document.getElementById('ela-result-canvas');
  elaCanvas.width = W; elaCanvas.height = H;
  const ec = elaCanvas.getContext('2d');
  const coloured = applyHeatmap(result.elaImageData);
  ec.putImageData(coloured, 0, 0);

  // Explanation
  const el = document.getElementById('ela-explanation');
  el.innerHTML = formatAnalysisCard('ELA Analysis', result.stats, result.interpretation);
}

// ── Frequency tab ─────────────────────────────────────────────────────────

function renderFrequencyTab(result, img) {
  if (!result?.spectrumImageData) return;
  const size = result.spectrumImageData.width;

  // Original (grayscale)
  const origC = document.getElementById('fft-original-canvas');
  origC.width = size; origC.height = size;
  const oc    = origC.getContext('2d');
  oc.drawImage(img, 0, 0, size, size);
  const idata = oc.getImageData(0, 0, size, size);
  for (let i = 0; i < idata.data.length; i += 4) {
    const lum = 0.299 * idata.data[i] + 0.587 * idata.data[i+1] + 0.114 * idata.data[i+2];
    idata.data[i] = idata.data[i+1] = idata.data[i+2] = lum;
  }
  oc.putImageData(idata, 0, 0);

  // Spectrum
  const specC = document.getElementById('fft-result-canvas');
  specC.width = size; specC.height = size;
  const applySpecColour = applyFalseColour(result.spectrumImageData);
  specC.getContext('2d').putImageData(applySpecColour, 0, 0);

  // Radial profile chart
  drawRadialProfile(result.profileData);

  const el = document.getElementById('fft-explanation');
  el.innerHTML = formatAnalysisCard('Frequency Analysis', result.stats, result.interpretation);
}

function drawRadialProfile(profile) {
  const canvas = document.getElementById('fft-profile-canvas');
  const ctx    = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const data = profile?.slice(2) || [];
  if (!data.length) return;

  const max = Math.max(...data) || 1;
  ctx.fillStyle = '#0d1220';
  ctx.fillRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = H - (i / 4) * (H - 20) - 10;
    ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(W - 10, y); ctx.stroke();
  }

  // Log-scale profile
  const logMax = Math.log(max + 1);
  const pts = data.map((v, i) => ({
    x: 40 + (i / data.length) * (W - 50),
    y: H - 10 - (Math.log(v + 1) / logMax) * (H - 20),
  }));

  const grad = ctx.createLinearGradient(40, 0, W - 10, 0);
  grad.addColorStop(0, '#00d4ff');
  grad.addColorStop(1, '#7b2fff');
  ctx.strokeStyle = grad;
  ctx.lineWidth   = 2;
  ctx.beginPath();
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.stroke();

  // Label
  ctx.fillStyle = 'rgba(255,255,255,0.3)';
  ctx.font = '10px Inter, sans-serif';
  ctx.fillText('Radial Power Spectrum (log scale)', 44, 16);
  ctx.fillText('← Low frequency    High frequency →', 44, H - 2);
}

// ── Noise tab ─────────────────────────────────────────────────────────────

function renderNoiseTab(result, img) {
  if (!result?.noiseImageData) return;
  const W = result.noiseImageData.width, H = result.noiseImageData.height;

  const origC = document.getElementById('noise-original-canvas');
  origC.width = W; origC.height = H;
  origC.getContext('2d').drawImage(img, 0, 0, W, H);

  const noiseC = document.getElementById('noise-result-canvas');
  noiseC.width = W; noiseC.height = H;
  noiseC.getContext('2d').putImageData(result.noiseImageData, 0, 0);

  document.getElementById('noise-explanation').innerHTML =
    formatAnalysisCard('Noise Analysis', result.stats, result.interpretation);
}

// ── Color tab ─────────────────────────────────────────────────────────────

function renderColorTab(result) {
  if (!result) return;
  drawHistogram(result.histR, result.histG, result.histB);
  document.getElementById('color-explanation').innerHTML =
    formatAnalysisCard('Color Analysis', result.stats, result.interpretation);
}

function drawHistogram(histR, histG, histB) {
  const canvas = document.getElementById('color-histogram-canvas');
  const ctx    = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  ctx.fillStyle = '#0d1220';
  ctx.fillRect(0, 0, W, H);

  const maxVal = Math.max(...histR, ...histG, ...histB) || 1;
  const binW   = W / 256;

  const channels = [
    { hist: histR, color: 'rgba(255,82,82,0.6)' },
    { hist: histG, color: 'rgba(0,230,118,0.6)' },
    { hist: histB, color: 'rgba(0,212,255,0.6)' },
  ];

  for (const { hist, color } of channels) {
    ctx.fillStyle = color;
    for (let i = 0; i < 256; i++) {
      const barH = (hist[i] / maxVal) * (H - 20);
      ctx.fillRect(i * binW, H - barH - 2, binW, barH);
    }
  }

  ctx.fillStyle = 'rgba(255,255,255,0.25)';
  ctx.font = '10px Inter, sans-serif';
  ctx.fillText('RGB Histogram  (R / G / B channels)', 8, 14);
}

// ── Metadata tab ──────────────────────────────────────────────────────────

function renderMetadataTab(result, file) {
  const el = document.getElementById('metadata-content');
  if (!result) { el.innerHTML = '<p class="text-dim">Metadata analysis not available.</p>'; return; }

  let html = '';

  // Flags
  if (result.flags?.length) {
    html += `<div class="metadata-section"><h4>Detection Flags</h4>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px">`;
    for (const f of result.flags) {
      const cls = f.type === 'ai' ? 'flag-ai' : f.type === 'real' ? 'flag-real' :
                  f.type === 'suspicious' ? 'flag-warn' : 'flag-neutral';
      const icon = f.type === 'ai' ? '⚠' : f.type === 'real' ? '✓' : f.type === 'suspicious' ? '?' : '·';
      html += `<span class="flag-badge ${cls}" title="${escHtml(f.detail || '')}">${icon} ${escHtml(f.label)}</span>`;
    }
    html += '</div></div>';
  }

  // EXIF table
  const exif = result.exifData ? mergeExifBlocks(result.exifData) : null;
  if (exif && Object.keys(exif).length) {
    html += '<div class="metadata-section"><h4>EXIF / XMP Data</h4><table class="metadata-table">';
    const keys = [
      'Make','Model','LensMake','LensModel','Software',
      'DateTimeOriginal','DateTime','ExposureTime','FNumber','ISOSpeedRatings',
      'FocalLength','Flash','GPSLatitude','GPSLongitude','PixelXDimension','PixelYDimension',
      'ColorSpace','XResolution','YResolution','ImageDescription','UserComment',
    ];
    for (const k of keys) {
      if (exif[k] !== undefined && exif[k] !== null) {
        html += `<tr><td>${escHtml(k)}</td><td>${escHtml(String(exif[k]).slice(0, 200))}</td></tr>`;
      }
    }
    html += '</table></div>';
  }

  // PNG text chunks
  if (result.pngText?.length) {
    html += '<div class="metadata-section"><h4>PNG Text Chunks</h4><table class="metadata-table">';
    for (const c of result.pngText) {
      html += `<tr><td>${escHtml(c.keyword)}</td><td>${escHtml(c.text.slice(0, 300))}</td></tr>`;
    }
    html += '</table></div>';
  }

  // C2PA
  if (result.c2paResult?.hasCredential) {
    const c = result.c2paResult;
    html += `<div class="c2pa-box"><h4>${c.isAI ? '⚠ C2PA: AI-Generated Content Confirmed' : '✓ C2PA Content Credential Present'}</h4>
      <p>${escHtml(c.summary)}</p></div>`;
  }

  // Interpretation
  html += `<div class="analysis-card" style="margin-top:16px">
    ${result.interpretation.map(l => `<p>${escHtml(l)}</p>`).join('')}</div>`;

  el.innerHTML = html;
}

// ── Model tab ─────────────────────────────────────────────────────────────

function renderModelTab(result) {
  const el = document.getElementById('model-content');
  if (!el) return;

  let html = '';

  if (!result?.loaded) {
    html = `
      <div class="model-status-bar">
        <div class="model-status-dot ${result?.error ? 'error' : ''}"></div>
        <div>${result?.error ? 'Models not loaded: ' + escHtml(result.error || '') : 'Neural network models have not been loaded yet.'}</div>
      </div>
      <p class="text-dim" style="margin-bottom:16px;font-size:.88rem">
        Loading the models downloads ~50 MB of ONNX weights on first use.
        After that they are cached in your browser. Your image is never uploaded.
      </p>
      <button class="load-model-btn" id="load-model-btn">
        ⬇ Load Neural Network Models (~50 MB on first use)
      </button>
      <div id="model-progress" style="margin-top:16px;display:none">
        <p id="model-progress-label" class="text-dim" style="font-size:.85rem;margin-bottom:8px"></p>
        <div class="model-progress-bar"><div class="model-progress-fill" id="model-progress-fill" style="width:0%"></div></div>
      </div>`;
  } else if (result.error) {
    html = `<div class="model-status-bar"><div class="model-status-dot error"></div>
      <div>Error: ${escHtml(result.error)}</div></div>`;
  } else {
    const m1pct = Math.round((result.model1?.aiScore ?? 0.5) * 100);
    const m2pct = Math.round((result.model2?.aiScore ?? 0.5) * 100);
    const device = result.device || 'WASM';

    html = `
      <div class="model-status-bar">
        <div class="model-status-dot ready"></div>
        <div>Inference complete · Backend: <strong>${device}</strong></div>
      </div>
      <div class="model-result-card">
        <h4 style="margin-bottom:16px">Model Predictions</h4>
        ${modelBar('ViT DeepFake Detector v2', m1pct)}
        ${modelBar('SwinV2 AI Image Detector', m2pct)}
        ${modelBar('Ensemble', Math.round(((m1pct + m2pct) / 2)), true)}
        <p class="text-dim" style="font-size:.82rem;margin-top:16px">
          Model 1: ${escHtml(result.model1?.id || '')} &nbsp;·&nbsp;
          Model 2: ${escHtml(result.model2?.id || '')}
        </p>
      </div>`;
  }

  el.innerHTML = html;

  // Bind load button if present
  const loadBtn = document.getElementById('load-model-btn');
  if (loadBtn) {
    loadBtn.addEventListener('click', async () => {
      loadBtn.disabled = true;
      loadBtn.textContent = 'Loading…';
      document.getElementById('model-progress').style.display = 'block';

      const { success, error } = await loadModels((modelNum, info) => {
        const pct = info.progress != null ? Math.round(info.progress * 100) : null;
        document.getElementById('model-progress-label').textContent =
          `Model ${modelNum}: ${info.status || ''} ${pct != null ? pct + '%' : ''}`;
        if (pct != null) document.getElementById('model-progress-fill').style.width = pct + '%';
      });

      if (success && currentResults) {
        // Re-run model on the current image and update results
        const modelR = await runStep('model', () => runModelDetection(currentBlobURL));
        currentResults.model = modelR;
        currentResults.ensemble = computeEnsemble(currentResults);
        const pct = Math.round(currentResults.ensemble.score * 100);
        renderGauge(pct);
        renderVerdict(pct);
        renderSignalGrid(currentResults);
        renderOverviewCards(currentResults);
        renderModelTab(modelR);
      } else if (!success) {
        el.innerHTML = `<div class="model-status-bar"><div class="model-status-dot error"></div><div>Load failed: ${escHtml(error || 'Unknown error')}</div></div>`;
      }
    });
  }
}

function modelBar(label, pct, bold = false) {
  const color = signalColor(pct);
  return `<div class="model-bar-row">
    <div class="model-bar-label" style="${bold ? 'font-weight:700' : ''}">${escHtml(label)}</div>
    <div class="model-bar-track"><div class="model-bar-fill" style="width:${pct}%;background:${color}"></div></div>
    <div class="model-bar-pct" style="color:${color}">${pct}%</div>
  </div>`;
}

// ── Download report ───────────────────────────────────────────────────────

function downloadReport() {
  if (!currentResults) return;
  const { ensemble, ela, frequency, noise, color, metadata, model, file } = currentResults;
  const pct = Math.round(ensemble.score * 100);

  const lines = [
    '======================================================',
    '  TruthLens AI Image Detection Report',
    '======================================================',
    `File:       ${file?.name || 'unknown'}`,
    `Size:       ${file?.size ? (file.size / 1024).toFixed(0) + ' KB' : 'N/A'}`,
    `Type:       ${file?.type || 'N/A'}`,
    `Analysis:   ${new Date().toISOString()}`,
    '',
    `VERDICT:    ${pct >= 70 ? 'LIKELY AI-GENERATED' : pct >= 45 ? 'UNCERTAIN' : 'LIKELY REAL'} (${pct}% AI probability)`,
    '',
    '------------------------------------------------------',
    'Individual Signal Scores',
    '------------------------------------------------------',
    `Neural Net:    ${model?.score   != null ? (model.score   * 100).toFixed(0) + '%' : 'Not run'}`,
    `ELA:           ${ela?.score     != null ? (ela.score     * 100).toFixed(0) + '%' : 'N/A'}`,
    `Frequency:     ${frequency?.score != null ? (frequency.score * 100).toFixed(0) + '%' : 'N/A'}`,
    `Noise:         ${noise?.score   != null ? (noise.score   * 100).toFixed(0) + '%' : 'N/A'}`,
    `Color:         ${color?.score   != null ? (color.score   * 100).toFixed(0) + '%' : 'N/A'}`,
    `Metadata:      ${metadata?.score != null ? (metadata.score * 100).toFixed(0) + '%' : 'N/A'}`,
    '',
    '------------------------------------------------------',
    'Metadata Flags',
    '------------------------------------------------------',
    ...(metadata?.flags?.map(f => `[${f.type.toUpperCase()}] ${f.label}` + (f.detail ? ` — ${f.detail.slice(0, 100)}` : '')) || ['No flags']),
    '',
    '------------------------------------------------------',
    'Analysis Details',
    '------------------------------------------------------',
    'ELA:', ...(ela?.interpretation || ['N/A']).map(l => '  ' + l),
    'Frequency:', ...(frequency?.interpretation || ['N/A']).map(l => '  ' + l),
    'Noise:', ...(noise?.interpretation || ['N/A']).map(l => '  ' + l),
    'Color:', ...(color?.interpretation || ['N/A']).map(l => '  ' + l),
    'Metadata:', ...(metadata?.interpretation || ['N/A']).map(l => '  ' + l),
    '',
    '------------------------------------------------------',
    'Disclaimer',
    '------------------------------------------------------',
    'This report is generated by automated forensic analysis.',
    'No detection method is 100% accurate. Use as one signal',
    'among many when assessing image authenticity.',
    '======================================================',
  ];

  const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `truthlens-report-${Date.now()}.txt`;
  a.click();
}

// ── Analysis steps UI ─────────────────────────────────────────────────────

const STEP_DEFS = [
  { key: 'ela',       name: 'Error Level Analysis' },
  { key: 'frequency', name: 'Frequency / FFT Analysis' },
  { key: 'noise',     name: 'Noise Pattern Analysis' },
  { key: 'color',     name: 'Color Statistics' },
  { key: 'metadata',  name: 'Metadata Forensics' },
  { key: 'model',     name: 'Neural Network Inference' },
];

function buildStepsList() {
  const list = document.getElementById('steps-list');
  list.innerHTML = STEP_DEFS.map(s => `
    <div class="step-item pending" id="step-${s.key}">
      <div class="step-icon">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
          <circle cx="7" cy="7" r="6" fill="none" stroke="currentColor" stroke-width="1.5"/>
        </svg>
      </div>
      <div class="step-name">${s.name}</div>
      <div class="step-status">Pending</div>
    </div>`).join('');
}

function setStepState(key, state, statusText) {
  const el = document.getElementById(`step-${key}`);
  if (!el) return;
  el.className = `step-item ${state}`;
  el.querySelector('.step-status').textContent = statusText;

  const iconMap = {
    running: `<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M7 1v3M7 10v3M1 7h3M10 7h3"/></svg>`,
    done:    `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor"><path d="M2 7l4 4 6-6" stroke="currentColor" fill="none" stroke-width="2" stroke-linecap="round"/></svg>`,
    error:   `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor"><path d="M7 1L1 13h12L7 1zm0 4v3m0 2v1" stroke="currentColor" fill="none" stroke-width="1.5"/></svg>`,
    pending: `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor"><circle cx="7" cy="7" r="6" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>`,
  };
  el.querySelector('.step-icon').innerHTML = iconMap[state] || iconMap.pending;
}

// ── Tab switching ─────────────────────────────────────────────────────────

function switchTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabName}`));
}

// ── Section transitions ───────────────────────────────────────────────────

function showSection(section) {
  [sectionUpload, sectionAnalysis, sectionResults].forEach(s => s.classList.remove('active'));
  section.classList.add('active');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ── Image helpers ─────────────────────────────────────────────────────────

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload  = () => resolve(img);
    img.onerror = reject;
    img.src     = src;
  });
}

function drawFitImage(img, canvas, ctx, maxW) {
  const scale = Math.min(1, maxW / img.naturalWidth);
  canvas.width  = Math.round(img.naturalWidth  * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
}

// ── Visual helpers ────────────────────────────────────────────────────────

function applyHeatmap(imageData) {
  // Map grayscale ELA to a warm heatmap (black → blue → yellow → red)
  const out = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  for (let i = 0; i < out.data.length; i += 4) {
    const gray = (out.data[i] + out.data[i+1] + out.data[i+2]) / 3 / 255;
    let r, g, b;
    if      (gray < 0.25) { r = 0;   g = 0;   b = Math.round(gray * 4 * 255); }
    else if (gray < 0.5 ) { r = 0;   g = Math.round((gray - 0.25) * 4 * 255); b = 255; }
    else if (gray < 0.75) { r = Math.round((gray - 0.5) * 4 * 255); g = 255; b = Math.round((1 - (gray - 0.5) * 4) * 255); }
    else                  { r = 255; g = Math.round((1 - gray) * 4 * 255); b = 0; }
    out.data[i] = r; out.data[i+1] = g; out.data[i+2] = b;
  }
  return out;
}

function applyFalseColour(imageData) {
  // Apply a false-colour map to the spectrum for better visibility
  const out = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  for (let i = 0; i < out.data.length; i += 4) {
    const v = out.data[i] / 255;
    out.data[i  ] = Math.round(Math.min(255, v * 3 * 255));
    out.data[i+1] = Math.round(Math.min(255, (v * 3 - 1) * 255));
    out.data[i+2] = Math.round(Math.min(255, (v * 3 - 2) * 255));
  }
  return out;
}

// ── Text / HTML helpers ───────────────────────────────────────────────────

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function formatAnalysisCard(title, stats, interpretation) {
  const statRows = Object.entries(stats || {}).map(([k, v]) =>
    `<div class="stat-box"><div class="stat-label">${escHtml(k)}</div><div class="stat-value">${escHtml(String(v))}</div></div>`
  ).join('');

  const interp = (interpretation || []).map(l => `<p>${escHtml(l)}</p>`).join('');

  return `
    <h4>${escHtml(title)}</h4>
    <div class="stat-row">${statRows}</div>
    ${interp}`;
}

function mergeExifBlocks(parsed) {
  const merged = {};
  for (const block of Object.values(parsed || {})) {
    if (block && typeof block === 'object' && !Array.isArray(block)) {
      Object.assign(merged, block);
    }
  }
  return merged;
}

function signalColor(pct) {
  if (pct == null) return 'var(--text-muted)';
  if (pct >= 70)  return 'var(--red)';
  if (pct >= 45)  return 'var(--yellow)';
  return 'var(--green)';
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
