// Pose features: a 1:1 port of scripts/posefeat.py. Keep the two identical.
// Input: frames of MediaPipe world landmarks (33 x {x,y,z,visibility}) sampled at
// FPS, or null where no person was found. Output: Float32Array [T * 14].

export const FPS = 5;
export const T = 96;
export const LEFT = [11, 13, 15, 23, 25, 27];   // shoulder, elbow, wrist, hip, knee, ankle
export const RIGHT = [12, 14, 16, 24, 26, 28];
export const FEATURES = ["knee_angle", "hip_angle", "elbow_angle", "shoulder_angle",
  "torso_lean", "hip_height", "wrist_height"];
const NF = FEATURES.length;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const deg = (r) => (r * 180) / Math.PI;

function angle(a, b, c) {
  const v1 = sub(a, b), v2 = sub(c, b);
  const cos = dot(v1, v2) / (norm(v1) * norm(v2) + 1e-6);
  return deg(Math.acos(clip(cos, -1, 1)));
}

// frames: array of (array of 33 [x,y,z,vis]) or null
export function fillMissing(frames) {
  const idx = [];
  frames.forEach((f, i) => { if (f) idx.push(i); });
  if (!idx.length) return null;
  return frames.map((f, i) => {
    if (f) return f;
    let best = idx[0];
    for (const j of idx) if (Math.abs(j - i) < Math.abs(best - i)) best = j;  // first nearest, like argmin
    return frames[best];
  });
}

export function pickSide(lm) {
  let l = 0, r = 0;
  for (const f of lm) {
    for (const i of LEFT) l += f[i][3];
    for (const i of RIGHT) r += f[i][3];
  }
  return l >= r ? LEFT : RIGHT;
}

export function frameFeatures(lm) {
  const side = pickSide(lm);
  const P = (f, k) => f[side[k]].slice(0, 3);
  let torso = 0;
  for (const f of lm) torso += norm(sub(P(f, 0), P(f, 3)));
  torso = torso / lm.length + 1e-6;
  return lm.map((f) => {
    const s = P(f, 0), e = P(f, 1), w = P(f, 2), h = P(f, 3), k = P(f, 4), a = P(f, 5);
    const th = [s[0] - h[0], s[1] - h[1]];
    const thn = Math.hypot(th[0], th[1]);
    const lean = deg(Math.acos(clip(-th[1] / (thn + 1e-6), -1, 1)));
    return [
      angle(h, k, a) / 180,
      angle(s, h, k) / 180,
      angle(s, e, w) / 180,
      angle(e, s, h) / 180,
      lean / 90,
      (a[1] - h[1]) / torso,
      (s[1] - w[1]) / torso,
    ];
  });
}

export function resample(x, n = T) {
  if (x.length === 1) return Array.from({ length: n }, () => x[0].slice());
  const out = [];
  for (let i = 0; i < n; i++) {
    const src = ((x.length - 1) * i) / (n - 1);
    const lo = Math.floor(src), hi = Math.min(lo + 1, x.length - 1), w = src - lo;
    out.push(x[lo].map((v, j) => v * (1 - w) + x[hi][j] * w));
  }
  return out;
}

// Returns { input: Float32Array(T*14), perFrame: [N][7] } or null if nobody found.
export function clipFeatures(frames) {
  const lm = fillMissing(frames);
  if (!lm) return null;
  const perFrame = frameFeatures(lm);
  const f = resample(perFrame);
  const input = new Float32Array(T * NF * 2);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < NF; j++) {
      input[t * NF * 2 + j] = f[t][j];
      input[t * NF * 2 + NF + j] = t === 0 ? 0 : f[t][j] - f[t - 1][j];
    }
  }
  return { input, perFrame, resampled: f };
}
