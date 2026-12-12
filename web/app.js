import { clipFeatures, FPS, T, LEFT, RIGHT, pickSide, fillMissing } from "./posefeat.js";

const MP_VER = "1.4.0";
const ORT_VER = "1.31.1";
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}`;
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist`;
const POSE_LOCAL = "model/pose_landmarker_full.task";
const POSE_REMOTE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";
const MAX_SECONDS = 60;  // dataset clips are ~30 s and training used the whole clip

const EXERCISES = ["squat", "push_up", "bicep_curl"];
const NAMES = { squat: "Squat", push_up: "Push-up", bicep_curl: "Bicep curl" };
const COLORS = { squat: "#C8262E", push_up: "#1F4FA3", bicep_curl: "#E3A815" };
// Darker yellow for text, so it stays readable on the light panel
const TEXT_COLORS = { ...COLORS, bicep_curl: "#8F6400" };
// The joint each exercise is judged on most, for the chart: [feature index, label]
const KEY_JOINT = {
  squat: [0, "Knee angle"],
  push_up: [1, "Hip angle (shoulder, hip, knee)"],
  bicep_curl: [2, "Elbow angle"],
};

const $ = (id) => document.getElementById(id);
const stage = $("stage"), video = $("video"), overlay = $("overlay"), readout = $("readout");
const progress = $("progress"), progressText = $("progressText"), barFill = $("barFill");

let libs = null;        // { vision, ort, session, poseBuffer }
let busy = false;
let current = null;     // { imageFrames, side, exercise }
let drawLoop = 0;

// ---------- loading ----------

async function loadLibs() {
  if (libs) return libs;
  setProgress("Loading the pose model (about 10 MB, first time only)…", 0.05);
  const [vision, ort] = await Promise.all([
    import(`${MP_URL}/vision_bundle.mjs`),
    import(`${ORT_URL}/ort.wasm.min.mjs`),
  ]);
  ort.env.wasm.wasmPaths = `${ORT_URL}/`;
  ort.env.wasm.numThreads = 1;
  const [session, poseBuffer, fileset] = await Promise.all([
    ort.InferenceSession.create("model/pose_model.onnx"),
    fetchPoseModel(),
    vision.FilesetResolver.forVisionTasks(`${MP_URL}/wasm`),
  ]);
  libs = { vision, ort, session, poseBuffer, fileset };
  return libs;
}

async function fetchPoseModel() {
  for (const url of [POSE_LOCAL, POSE_REMOTE]) {
    try {
      const r = await fetch(url);
      if (r.ok) return new Uint8Array(await r.arrayBuffer());
    } catch (_) { /* try the next one */ }
  }
  throw new Error("Couldn't download the pose model.");
}

async function newLandmarker() {
  // A fresh landmarker per video, like training: tracking starts from scratch.
  return libs.vision.PoseLandmarker.createFromOptions(libs.fileset, {
    baseOptions: { modelAssetBuffer: libs.poseBuffer, delegate: "CPU" },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

// ---------- reading the video ----------

function seek(t) {
  return new Promise((resolve) => {
    const done = () => { clearTimeout(timer); resolve(); };
    const timer = setTimeout(() => { video.removeEventListener("seeked", done); resolve(); }, 2000);
    video.addEventListener("seeked", done, { once: true });
    video.currentTime = t;
  });
}

async function extract() {
  const duration = Math.min(video.duration || 0, MAX_SECONDS);
  const n = Math.max(1, Math.floor(duration * FPS - 1e-6) + 1);
  const landmarker = await newLandmarker();
  const world = [], image = [];
  try {
    for (let k = 0; k < n; k++) {
      const t = k / FPS;
      await seek(t);
      const res = landmarker.detectForVideo(video, Math.round(t * 1000));
      if (res.worldLandmarks && res.worldLandmarks.length) {
        world.push(res.worldLandmarks[0].map((p) => [p.x, p.y, p.z, p.visibility ?? 0]));
        image.push(res.landmarks[0].map((p) => [p.x, p.y, p.visibility ?? 0]));
      } else {
        world.push(null);
        image.push(null);
      }
      setProgress(`Reading your pose: ${k + 1} of ${n} frames`, 0.1 + 0.85 * ((k + 1) / n));
    }
  } finally {
    landmarker.close();
  }
  return { world, image, cut: (video.duration || 0) > MAX_SECONDS };
}

// ---------- scoring ----------

export async function analyzeFrames(world, image, meta = {}) {
  const feats = clipFeatures(world);
  const found = world.filter(Boolean).length / Math.max(1, world.length);
  if (!feats) return { error: "Couldn't find a person in this video. Try one where your whole body is in frame." };
  const { ort, session } = libs;
  const out = await session.run({ features: new ort.Tensor("float32", feats.input, [1, T, 14]) });
  const exProbs = Array.from(out.exercise_probs.data);
  const badProbs = Array.from(out.bad_form_probs.data);
  const k = exProbs.indexOf(Math.max(...exProbs));
  const exercise = EXERCISES[k];
  const filled = fillMissing(world);
  const side = pickSide(filled);
  return { exercise, exConf: exProbs[k], exProbs, pBad: badProbs[k], perFrame: feats.perFrame, found, side,
    imageFrames: fillImage(image), ...meta };
}

function fillImage(image) {
  const idx = image.map((f, i) => (f ? i : -1)).filter((i) => i >= 0);
  if (!idx.length) return image;
  return image.map((f, i) => f || image[idx.reduce((b, j) => (Math.abs(j - i) < Math.abs(b - i) ? j : b), idx[0])]);
}

// ---------- UI ----------

function setProgress(text, frac) {
  progress.classList.add("on");
  progressText.textContent = text;
  barFill.style.width = `${Math.round(frac * 100)}%`;
}
function hideProgress() { progress.classList.remove("on"); }

function pct(x) { return `${Math.round(x * 100)}%`; }

function verdict(p) {
  if (p < 0.4) return ["Looks good", "var(--good)"];
  if (p <= 0.6) return ["Too close to call", "var(--muted)"];
  return ["Needs work", "var(--squat)"];
}

function chartSVG(r) {
  const [fi, label] = KEY_JOINT[r.exercise];
  const vals = r.perFrame.map((f) => f[fi] * 180);
  const W = 420, H = 150, L = 34, B = 22, top = 8;
  const x = (i) => L + (vals.length === 1 ? 0 : (i / (vals.length - 1)) * (W - L - 6));
  const y = (v) => top + (1 - v / 180) * (H - top - B);
  const pts = vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const grid = [0, 90, 180].map((g) => `<line x1="${L}" x2="${W - 6}" y1="${y(g)}" y2="${y(g)}" stroke="#C9CBC6" stroke-width="1"/>
    <text x="${L - 6}" y="${y(g) + 4}" font-size="11" text-anchor="end" fill="#5A5F64">${g}°</text>`).join("");
  const secs = (vals.length - 1) / FPS;
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const note = {
    squat: `Lowest knee angle: ${Math.round(lo)}°. Smaller means a deeper squat.`,
    push_up: `A straight body line is close to 180°. Lowest here: ${Math.round(lo)}°.`,
    bicep_curl: `Range: ${Math.round(lo)}° at the top of the curl to ${Math.round(hi)}° at the bottom.`,
  }[r.exercise];
  return `<div class="chart"><h2>${label} over the clip</h2>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label} over ${secs.toFixed(1)} seconds, from ${Math.round(lo)} to ${Math.round(hi)} degrees">
      ${grid}
      <text x="${L}" y="${H - 4}" font-size="11" fill="#5A5F64">0 s</text>
      <text x="${W - 6}" y="${H - 4}" font-size="11" text-anchor="end" fill="#5A5F64">${secs.toFixed(1)} s</text>
      <polyline points="${pts}" fill="none" stroke="${COLORS[r.exercise]}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
    </svg><p>${note}</p></div>`;
}

function showResult(r) {
  if (r.error) { readout.innerHTML = `<p class="warn">${r.error}</p>`; return; }
  const [vText, vColor] = verdict(r.pBad);
  const unsure = r.exConf < 0.6;
  let truth = "";
  if (r.sample) {
    const label = r.sample.quality === "bad" ? "needs work" : "good form";
    const modelSaysBad = r.pBad > 0.5;
    const right = (r.sample.quality === "bad") === modelSaysBad;
    truth = `<div class="truth">The dataset labels this clip <strong>${label}</strong>. ${
      right ? "The model agrees." : "The model got this one wrong."} This clip was in the training data, so try your own video for a fair test.</div>`;
  }
  readout.innerHTML = `
    <div><h2>Exercise</h2>
      <p class="exercise" style="color:${TEXT_COLORS[r.exercise]}">${NAMES[r.exercise]}</p>
      <div class="sub">${pct(r.exConf)} sure${unsure ? ". This might not be a squat, push-up or curl, so the form score below may not mean much." : ""}</div>
    </div>
    <div><h2>Form</h2>
      <p class="verdict" style="color:${vColor}">${vText}</p>
      <div class="meter" aria-hidden="true"><b style="left:${(r.pBad * 100).toFixed(1)}%"></b></div>
      <div class="scale"><span>Good</span><span>Needs work</span></div>
      <div class="sub">${pct(r.pBad)} chance it needs work</div>
    </div>
    ${chartSVG(r)}
    ${r.found < 0.6 ? `<p class="warn">I could only see you in ${pct(r.found)} of the frames. For a better read, film from the side with your whole body in frame.</p>` : ""}
    ${r.cut ? `<p class="warn">Only the first ${MAX_SECONDS} seconds were checked.</p>` : ""}
    ${truth}`;
}

// skeleton overlay, drawn while the clip loops
function startOverlay(r) {
  cancelAnimationFrame(drawLoop);
  const ctx = overlay.getContext("2d");
  const conns = libs.vision.PoseLandmarker.POSE_CONNECTIONS;
  const sideIdx = new Set(r.side);
  const color = COLORS[r.exercise];
  const draw = () => {
    const dpr = window.devicePixelRatio || 1;
    const cw = overlay.clientWidth, ch = overlay.clientHeight;
    if (overlay.width !== cw * dpr || overlay.height !== ch * dpr) { overlay.width = cw * dpr; overlay.height = ch * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    const vw = video.videoWidth, vh = video.videoHeight;
    if (vw && vh) {
      const s = Math.min(cw / vw, ch / vh), dw = vw * s, dh = vh * s, ox = (cw - dw) / 2, oy = (ch - dh) / 2;
      const i = Math.min(r.imageFrames.length - 1, Math.round(video.currentTime * FPS));
      const f = r.imageFrames[i];
      if (f) {
        const P = (k) => [ox + f[k][0] * dw, oy + f[k][1] * dh];
        ctx.lineCap = "round";
        for (const c of conns) {
          if (c.start < 11 || c.end < 11) continue; // skip the face
          const main = sideIdx.has(c.start) && sideIdx.has(c.end);
          ctx.strokeStyle = main ? color : "rgba(244,244,241,.55)";
          ctx.lineWidth = main ? 6 : 2;
          const [x1, y1] = P(c.start), [x2, y2] = P(c.end);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }
        ctx.fillStyle = "#F4F4F1";
        for (const k of r.side) { const [x, y] = P(k); ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill(); }
      }
    }
    drawLoop = requestAnimationFrame(draw);
  };
  draw();
}

async function run(src, sample = null) {
  if (busy) return;
  busy = true;
  cancelAnimationFrame(drawLoop);
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.file === sample?.file)));
  readout.innerHTML = `<p class="empty">Checking your form…</p>`;
  stage.classList.add("has-video");
  try {
    video.pause();
    video.src = src;
    await new Promise((res, rej) => {
      video.onloadeddata = res;
      video.onerror = () => rej(new Error("This browser can't open that video. Try an MP4 or MOV."));
    });
    await loadLibs();
    const { world, image, cut } = await extract();
    const r = await analyzeFrames(world, image, { sample, cut });
    showResult(r);
    if (!r.error) startOverlay(r);
    await seek(0);
    video.play().catch(() => {});
  } catch (e) {
    console.error(e);
    readout.innerHTML = `<p class="warn">${e.message || "Something went wrong."} Reload the page and try again.</p>`;
  } finally {
    hideProgress();
    busy = false;
  }
}

// ---------- wiring ----------

$("pick").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) run(URL.createObjectURL(f));
});
["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("dragging"); }));
stage.addEventListener("drop", (e) => {
  const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("video/"));
  if (f) run(URL.createObjectURL(f));
});

// Once a video is showing, let people pick another
const again = document.createElement("button");
again.className = "btn ghost";
again.textContent = "Check another video";
again.addEventListener("click", () => $("file").click());

async function loadSamples() {
  const box = $("samples");
  try {
    const list = await (await fetch("samples/samples.json")).json();
    for (const s of list) {
      const b = document.createElement("button");
      b.className = "chip";
      b.dataset.file = s.file;
      b.setAttribute("aria-pressed", "false");
      b.innerHTML = `<span class="plate" style="--c:${COLORS[s.exercise]}"></span>${NAMES[s.exercise]}, ${s.quality === "bad" ? "needs work" : "good form"}`;
      b.addEventListener("click", () => run(`samples/${s.file}`, s));
      box.appendChild(b);
    }
    box.appendChild(again);
  } catch (_) {
    box.innerHTML = "";
    box.appendChild(again);
  }
}

async function loadMetrics() {
  try {
    const m = await (await fetch("model/pose_metrics.json")).json();
    const tbody = document.querySelector("#metrics tbody");
    const label = { stats: "summary statistics + logistic regression", cnn: "1D-CNN over the rep" };
    for (const kind of Object.keys(m.results)) {
      const cv = m.results[kind].cv_5fold_by_person;
      const tr = document.createElement("tr");
      if (kind === m.chosen) tr.className = "ours";
      tr.innerHTML = `<td>Pose features, ${label[kind] || kind}${kind === m.chosen ? " (on this page)" : ""}</td>
        <td class="num">${pct(cv.exercise_acc_mean)}</td><td class="num">${(cv.form_acc_mean * 100).toFixed(1)}%</td>
        <td class="num">${(cv.form_majority_baseline_mean * 100).toFixed(1)}%</td>`;
      tbody.appendChild(tr);
    }
    const best = m.results[m.chosen].cv_5fold_by_person;
    const views = m.views ? Object.entries(m.views).map(([v, n]) => `${n} ${v}`).join(", ") : null;
    $("metricsSummary").textContent =
      `Run 1 learned what you were doing, but not how well. Image features capture the scene and the movement, not small differences in joint angles. ` +
      `Switching to pose fixed exercise detection (${pct(best.exercise_acc_mean)}) and lifted form to ${(best.form_acc_mean * 100).toFixed(1)}%. ` +
      `Pose scores use 5-fold cross-validation, with each person's videos kept in one fold, on ${m.videos} videos from ${m.people} people` +
      (views ? ` (${views} camera angles).` : ".");
  } catch (_) { /* table keeps the run 1 row */ }
}

loadSamples();
loadMetrics();
window.formcheck = { analyzeFrames, loadLibs };
