/**
 * Neural Network AI Image Detection
 *
 * Runs two state-of-the-art on-device models via Transformers.js v3:
 *
 * Model 1: onnx-community/Deep-Fake-Detector-v2-Model-ONNX
 *   Architecture: ViT (google/vit-base-patch16-224-in21k, fine-tuned)
 *   Labels: "Realism" / "Deepfake"
 *   Accuracy: 92.12% on 56,001-image test set; Deepfake recall 97.15%
 *   License: Apache 2.0
 *
 * Model 2: LPX55/detection-model-1-ONNX
 *   Architecture: SwinV2 (haywoodsloan/ai-image-detector-deploy, ONNX export)
 *   Reported accuracy: >96% on diverse AI generators
 *   License: Apache 2.0
 *
 * Models are fetched from HuggingFace Hub and cached in IndexedDB after the
 * first load — subsequent page visits use the cached weights instantly.
 *
 * Using dtype='q8' (8-bit quantised) for 3-4× smaller download (~25 MB each).
 *
 * The two model scores are blended with equal weight for the final model score.
 *
 * Returns: { score, model1, model2, loaded, error }
 */

const TRANSFORMERS_CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.3/dist/transformers.min.js';

const MODEL_1_ID = 'onnx-community/Deep-Fake-Detector-v2-Model-ONNX';
const MODEL_2_ID = 'LPX55/detection-model-1-ONNX';

// Module-level state so models survive across analyses
let _pipeline = null;
let _model1   = null;
let _model2   = null;
let _loadError = null;

// ── Public API ────────────────────────────────────────────────────────────

/**
 * Load models.  Call once, typically when user requests it.
 * @param {function} onProgress  (modelNum, loaded, total, percent)
 */
export async function loadModels(onProgress) {
  if (_model1 && _model2) return { success: true };
  _loadError = null;

  try {
    const { pipeline, env } = await import(TRANSFORMERS_CDN);

    // Allow remote model downloads from HuggingFace Hub
    env.allowRemoteModels    = true;
    env.allowLocalModels     = false;
    env.useBrowserCache      = true;   // IndexedDB caching

    // Prefer WebGPU, fall back to WASM
    const device = navigator.gpu ? 'webgpu' : 'wasm';

    _pipeline = pipeline;

    // ── Load model 1 ──────────────────────────────────────────────────
    _model1 = await _pipeline(
      'image-classification',
      MODEL_1_ID,
      {
        device,
        dtype: 'q8',
        progress_callback: (info) => onProgress?.(1, info),
      }
    );

    // ── Load model 2 ──────────────────────────────────────────────────
    _model2 = await _pipeline(
      'image-classification',
      MODEL_2_ID,
      {
        device,
        dtype: 'q8',
        progress_callback: (info) => onProgress?.(2, info),
      }
    );

    return { success: true };
  } catch (err) {
    _loadError = err.message || String(err);
    console.error('[model] Load error:', err);
    return { success: false, error: _loadError };
  }
}

/**
 * Run inference on the given image URL (or HTMLImageElement / Blob URL).
 * Falls back gracefully if models are not loaded.
 */
export async function runModelDetection(imageUrlOrElement) {
  if (!_model1 || !_model2) {
    return { score: null, loaded: false, error: _loadError || 'Models not loaded' };
  }

  try {
    const [result1, result2] = await Promise.all([
      runSingleModel(_model1, imageUrlOrElement, 'Deepfake',  'Realism'),
      runSingleModel(_model2, imageUrlOrElement, 'artificial', 'real'),
    ]);

    const score = (result1.aiScore + result2.aiScore) / 2;

    return {
      score:  clamp(score, 0.02, 0.98),
      loaded: true,
      model1: {
        id:      MODEL_1_ID,
        aiScore: result1.aiScore,
        raw:     result1.raw,
        aiLabel: result1.aiLabel,
      },
      model2: {
        id:      MODEL_2_ID,
        aiScore: result2.aiScore,
        raw:     result2.raw,
        aiLabel: result2.aiLabel,
      },
      device: navigator.gpu ? 'WebGPU' : 'WASM',
    };
  } catch (err) {
    return { score: null, loaded: true, error: err.message };
  }
}

export function areModelsLoaded() { return !!(_model1 && _model2); }

// ── Internal helpers ──────────────────────────────────────────────────────

async function runSingleModel(pipe, input, aiLabelHint, realLabelHint) {
  const raw     = await pipe(input, { topk: 5 });
  let aiScore   = 0.5;
  let aiLabel   = aiLabelHint;

  // Find the "AI" label by partial string matching (case-insensitive)
  const aiKeywords   = ['deepfake', 'fake', 'ai', 'artificial', 'generated', 'synthetic'];
  const realKeywords = ['real', 'realism', 'authentic', 'genuine', 'human'];

  for (const item of raw) {
    const lbl = (item.label || '').toLowerCase();
    if (aiKeywords.some(k => lbl.includes(k))) {
      aiScore = item.score;
      aiLabel = item.label;
      break;
    }
  }

  // Fallback: if the top result is "real" take 1 - score
  if (aiScore === 0.5 && raw.length > 0) {
    const top = raw[0];
    if (realKeywords.some(k => (top.label || '').toLowerCase().includes(k))) {
      aiScore = 1 - top.score;
      aiLabel = raw.length > 1 ? raw[1].label : aiLabelHint;
    } else {
      aiScore = top.score;
      aiLabel = top.label;
    }
  }

  return { aiScore, aiLabel, raw };
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
