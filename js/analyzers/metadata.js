/**
 * Metadata Analysis
 *
 * Examines three layers of image metadata:
 *
 * 1. EXIF / XMP / IPTC (via the exifr library)
 *    — Camera make/model/lens, exposure settings, GPS
 *    — Software field identifying AI generation tools
 *    — Stable Diffusion prompts embedded in UserComment / ImageDescription
 *
 * 2. PNG tEXt/iTXt chunks
 *    — Stable Diffusion (A1111, ComfyUI) stores the full prompt in a "parameters"
 *      or "workflow" tEXt chunk in PNG files
 *    — Parse manually from the raw ArrayBuffer without a library
 *
 * 3. C2PA Content Credentials (via @contentauth/c2pa-web)
 *    — Cryptographic content provenance standard
 *    — DALL-E 3 / Adobe Firefly / Bing Image Creator sign images with C2PA
 *    — Presence of a "c2pa.created" action from a known AI tool is near-certain
 *
 * Returns: { score, flags, exif, pngText, c2pa, interpretation }
 */

// ── AI-indicating keywords in EXIF software / description fields ──────────
const AI_SOFTWARE_PATTERNS = [
  /stable.?diffusion/i, /comfy.?ui/i, /automatic1111/i, /a1111/i,
  /dall.?e/i, /midjourney/i, /adobe.?firefly/i, /firefly/i,
  /bing.?image/i, /runway/i, /ideogram/i, /leonardo\.ai/i,
  /flux/i, /novel.?ai/i, /invoke.?ai/i, /nmkd/i, /dream.?studio/i,
  /gencraft/i, /nightcafe/i, /playground\.ai/i, /kling/i, /sora/i,
];

// Known-legitimate camera / photo software (reduces false positives)
const CAMERA_SOFTWARE = [
  /lightroom/i, /photoshop/i, /capture.?one/i, /darktable/i,
  /luminar/i, /affinity.?photo/i, /gimp/i, /rawtherapee/i,
  /picasa/i, /snapseed/i, /pixelmator/i, /iphone/i, /samsung/i,
];

// Stable Diffusion prompt fingerprint patterns
const SD_PROMPT_PATTERNS = [
  /steps\s*:/i, /cfg.?scale\s*:/i, /sampler\s*:/i, /seed\s*:/i,
  /negative prompt\s*:/i, /model hash\s*:/i, /lora\s*:/i,
  /hires\.fix/i, /denoising.?strength/i, /clip.?skip/i,
];

// ── Exifr — loaded lazily from CDN ───────────────────────────────────────
let _exifr = null;
async function getExifr() {
  if (_exifr) return _exifr;
  const mod = await import('https://cdn.jsdelivr.net/npm/exifr@7.1.3/dist/lite.esm.js');
  _exifr = mod.default || mod;
  return _exifr;
}

// ── C2PA — loaded lazily from CDN ─────────────────────────────────────────
let _c2pa = null;
async function getC2pa() {
  if (_c2pa) return _c2pa;
  try {
    const mod = await import('https://cdn.jsdelivr.net/npm/@contentauth/c2pa-web@0.16.4/dist/c2pa.min.js');
    const factory = mod.createC2pa || mod.default?.createC2pa;
    if (factory) {
      _c2pa = await factory({ wasmSrc: 'https://cdn.jsdelivr.net/npm/@contentauth/c2pa-web@0.16.4/dist/assets/wasm/toolkit_bg.wasm' });
    }
  } catch (_) { /* C2PA unavailable — skip */ }
  return _c2pa;
}

// ─────────────────────────────────────────────────────────────────────────
export async function analyzeMetadata(file) {
  const flags   = [];
  let score     = 0;
  let exifData  = null;
  let pngResult = null;
  let c2paResult= null;

  // ── 1. EXIF / XMP ─────────────────────────────────────────────────────
  try {
    const exifr = await getExifr();
    exifData = await exifr.parse(file, {
      tiff: true, xmp: true, iptc: true, icc: false,
      mergeOutput: false, translateValues: true,
    });

    if (exifData) {
      const all = mergeExif(exifData);

      // ─ Camera hardware
      const hasCamera  = !!(all.Make || all.Model || all.LensMake || all.LensModel);
      const hasOptics  = all.FNumber !== undefined || all.FocalLength !== undefined;
      const hasExposure= all.ExposureTime !== undefined || all.ShutterSpeedValue !== undefined;
      const hasISO     = all.ISOSpeedRatings !== undefined || all.ISO !== undefined;

      if (!hasCamera)   { flags.push({ type: 'suspicious', label: 'No camera make/model',  detail: 'EXIF' }); score += 20; }
      if (!hasExposure) { flags.push({ type: 'suspicious', label: 'No exposure settings',   detail: 'EXIF' }); score += 15; }
      if (!hasISO)      { flags.push({ type: 'suspicious', label: 'No ISO value',           detail: 'EXIF' }); score += 10; }

      if (hasCamera)    { flags.push({ type: 'real',       label: `Camera: ${[all.Make, all.Model].filter(Boolean).join(' ')}`, detail: 'EXIF' }); score -= 20; }
      if (hasOptics)    { flags.push({ type: 'real',       label: `f/${all.FNumber || '?'} ${all.FocalLength ? all.FocalLength + 'mm' : ''}`.trim(), detail: 'EXIF' }); }

      // ─ Software field
      const sw = (all.Software || '').toString();
      if (sw) {
        const isAI     = AI_SOFTWARE_PATTERNS.some(p => p.test(sw));
        const isCamera = CAMERA_SOFTWARE.some(p => p.test(sw));
        if (isAI) {
          flags.push({ type: 'ai',   label: `AI software: "${sw}"`, detail: 'EXIF.Software' });
          score += 85;
        } else if (isCamera) {
          flags.push({ type: 'real', label: `Photo software: "${sw}"`, detail: 'EXIF.Software' });
          score -= 10;
        } else if (sw.length > 2) {
          flags.push({ type: 'neutral', label: `Software: "${sw}"`, detail: 'EXIF.Software' });
        }
      }

      // ─ UserComment / ImageDescription — look for SD prompt
      const textFields = [all.UserComment, all.ImageDescription, all.XPComment, all.XPSubject]
        .filter(Boolean).map(v => v.toString());
      for (const txt of textFields) {
        if (SD_PROMPT_PATTERNS.some(p => p.test(txt))) {
          flags.push({ type: 'ai', label: 'AI prompt text in EXIF fields', detail: txt.slice(0, 120) });
          score += 95;
          break;
        }
      }

      // ─ GPS
      const hasGPS = all.GPSLatitude !== undefined || all.latitude !== undefined;
      if (hasGPS) {
        const lat = all.GPSLatitude ?? all.latitude;
        const lon = all.GPSLongitude ?? all.longitude;
        flags.push({ type: 'real', label: `GPS: ${(+lat).toFixed(4)}, ${(+lon).toFixed(4)}`, detail: 'EXIF.GPS' });
        score -= 15;
      }

      // ─ Dimension check (AI generators often produce multiples of 64)
      const w = all.PixelXDimension || all.ImageWidth;
      const h = all.PixelYDimension || all.ImageLength;
      if (w && h && w % 64 === 0 && h % 64 === 0 && w <= 2048 && h <= 2048) {
        flags.push({ type: 'suspicious', label: `Dimensions ${w}×${h} (multiple of 64)`, detail: 'AI generators commonly use 64-pixel multiples' });
        score += 12;
      }

      // ─ Thumbnail presence (most cameras embed a thumbnail)
      if (exifData.thumbnail) {
        flags.push({ type: 'real', label: 'EXIF thumbnail present', detail: 'Most cameras embed a JPEG thumbnail' });
        score -= 8;
      }
    } else {
      flags.push({ type: 'suspicious', label: 'No EXIF metadata', detail: 'Many AI exports omit EXIF entirely' });
      score += 25;
    }
  } catch (e) {
    flags.push({ type: 'neutral', label: 'EXIF read error', detail: e.message });
  }

  // ── 2. PNG tEXt chunk analysis (SD prompt) ────────────────────────────
  if (file.type === 'image/png' || file.name?.toLowerCase().endsWith('.png')) {
    try {
      pngResult = await parsePNGTextChunks(file);
      for (const chunk of pngResult) {
        const isSDPrompt = SD_PROMPT_PATTERNS.some(p => p.test(chunk.text));
        const isAISW     = AI_SOFTWARE_PATTERNS.some(p => p.test(chunk.text));
        if (isSDPrompt || isAISW) {
          flags.push({ type: 'ai', label: `AI prompt in PNG chunk "${chunk.keyword}"`, detail: chunk.text.slice(0, 160) });
          score += 98;
        } else if (chunk.keyword === 'Software') {
          flags.push({ type: 'neutral', label: `PNG Software: ${chunk.text.slice(0, 60)}` });
        }
      }
    } catch (_) { /* PNG parsing failed — ignore */ }
  }

  // ── 3. C2PA Content Credentials ───────────────────────────────────────
  try {
    const c2pa = await getC2pa();
    if (c2pa) {
      const readResult = await c2pa.read(file);
      if (readResult?.manifestStore) {
        const manifest = readResult.manifestStore.activeManifest;
        c2paResult = summariseC2PA(manifest);

        if (c2paResult.isAI) {
          flags.push({ type: 'ai', label: `C2PA: AI creation by "${c2paResult.generator}"`, detail: 'Cryptographic content credential' });
          score += 99;
        } else if (c2paResult.hasCredential) {
          flags.push({ type: 'real', label: 'C2PA content credential present (no AI claim)', detail: c2paResult.summary });
          score -= 20;
        }
      }
    }
  } catch (_) { /* C2PA unavailable or file unsupported */ }

  // ── 4. Final score ────────────────────────────────────────────────────
  score = clamp(score, 0, 100) / 100;

  return {
    score,
    flags,
    exifData,
    pngText:   pngResult,
    c2paResult,
    interpretation: buildInterpretation(flags, score),
  };
}

// ─────────────────────────────────────────────────────────────────────────
// PNG tEXt / iTXt chunk parser
// ─────────────────────────────────────────────────────────────────────────

async function parsePNGTextChunks(file) {
  const HEADER = [137, 80, 78, 71, 13, 10, 26, 10];
  const buf    = await file.arrayBuffer();
  const view   = new DataView(buf);
  const bytes  = new Uint8Array(buf);

  // Verify PNG signature
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== HEADER[i]) return [];
  }

  const chunks = [];
  let offset   = 8;
  const decoder= new TextDecoder('latin1');

  while (offset < bytes.length - 12) {
    const length   = view.getUint32(offset);
    const typeBytes= bytes.slice(offset + 4, offset + 8);
    const type     = String.fromCharCode(...typeBytes);

    if (type === 'IEND') break;

    if (type === 'tEXt' || type === 'iTXt') {
      const chunkData = bytes.slice(offset + 8, offset + 8 + length);
      const nullIdx   = chunkData.indexOf(0);
      if (nullIdx > 0) {
        const keyword = decoder.decode(chunkData.slice(0, nullIdx));
        let text;
        if (type === 'tEXt') {
          text = decoder.decode(chunkData.slice(nullIdx + 1));
        } else {
          // iTXt: skip compression flags & lang tag
          let dataStart = nullIdx + 1;
          dataStart += 2; // compression flag + compression method
          while (dataStart < chunkData.length && chunkData[dataStart] !== 0) dataStart++;
          dataStart++; // skip null
          while (dataStart < chunkData.length && chunkData[dataStart] !== 0) dataStart++;
          dataStart++; // skip null
          text = new TextDecoder('utf-8').decode(chunkData.slice(dataStart));
        }
        if (text.length > 0) chunks.push({ keyword, text });
      }
    }

    offset += 12 + length; // length(4) + type(4) + data(length) + crc(4)
  }
  return chunks;
}

// ─────────────────────────────────────────────────────────────────────────
// C2PA result summariser
// ─────────────────────────────────────────────────────────────────────────

function summariseC2PA(manifest) {
  if (!manifest) return { hasCredential: false, isAI: false };
  let generator = '', isAI = false;

  try {
    const assertions = manifest.assertions || [];
    for (const a of assertions) {
      if (a.label === 'c2pa.actions' && a.data?.actions) {
        for (const action of a.data.actions) {
          if (action.action === 'c2pa.created') {
            generator = action.softwareAgent || '';
            const agentLower = generator.toLowerCase();
            if (AI_SOFTWARE_PATTERNS.some(p => p.test(agentLower)) ||
                agentLower.includes('ai') || agentLower.includes('genai')) {
              isAI = true;
            }
          }
        }
      }
      if (a.label === 'c2pa.training-mining') isAI = true;
    }
  } catch (_) { /* malformed manifest */ }

  return {
    hasCredential: true,
    isAI,
    generator,
    summary: `Signed manifest found; generator: "${generator || 'unknown'}"`,
  };
}

// ─────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────

function mergeExif(parsed) {
  // exifr returns separate IFD blocks; merge into flat object
  const merged = {};
  for (const block of Object.values(parsed || {})) {
    if (block && typeof block === 'object' && !Array.isArray(block)) {
      Object.assign(merged, block);
    }
  }
  return merged;
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function buildInterpretation(flags, score) {
  const aiFlags   = flags.filter(f => f.type === 'ai');
  const realFlags = flags.filter(f => f.type === 'real');
  const suspFlags = flags.filter(f => f.type === 'suspicious');

  const lines = [];
  if (aiFlags.length > 0) {
    lines.push(`${aiFlags.length} definitive AI indicator(s) found in the image metadata: ${aiFlags.map(f => f.label).join('; ')}.`);
  }
  if (realFlags.length > 0) {
    lines.push(`${realFlags.length} authentic photographic signal(s) detected: ${realFlags.map(f => f.label).join('; ')}.`);
  }
  if (suspFlags.length > 0) {
    lines.push(`${suspFlags.length} suspicious absence(s): ${suspFlags.map(f => f.label).join('; ')}.`);
  }
  if (flags.length === 0) {
    lines.push('No metadata could be extracted. Metadata absence is common for AI-generated images but also for images stripped of EXIF by social-media platforms.');
  }
  lines.push(`Metadata AI probability: ${(score * 100).toFixed(0)}%`);
  return lines;
}
