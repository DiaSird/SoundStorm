// SoundStorm web UI (plain browser JavaScript, no libraries).
// Strings come from i18n.js / translations/*.json via t().
"use strict";

const SAMPLE_RATE = 24000; // Mimi input rate; audio is converted in the browser
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  status: null, // last /api/status response
  slots: { content: null, prompt: null }, // {blob, name, duration}
  promptMode: "none",
  task: "free", // "free" | "dialogue" | "librispeech" (paper demo tasks)
  contentMode: "audio", // "audio" (own recording/file) | "tts" (text -> Kyutai TTS)
  tts: null, // last TTS output waiting to be adopted: {blob, url, id, duration_s, tts_s}
  google: null, // {task, id, refs: {track: url}} of the loaded Google example
  googleToken: null,
  busy: false,
  result: null, // meta of the result on screen
  checkpoints: [],
  history: [],
};

// ------------------------------------------------------------------ helpers
/** Fetch JSON. Server errors carry {code, detail}; they are translated here. */
async function api(path, body) {
  const init = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) {
    const translated = data.code ? t(`err.${data.code}`, { v: data.detail ?? "" }) : null;
    throw new Error(translated && translated !== `err.${data.code}` ? translated : data.error || `HTTP ${res.status}`);
  }
  return data;
}

let toastTimer;
function toast(message, kind = "ok") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), kind === "error" ? 7000 : 3000);
}

const fmtTime = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const fmtDate = (sec) => new Date(sec * 1000).toLocaleString(LANG);
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// ------------------------------------------------------- audio conversion
/** Decode any browser-supported audio and render it as 24 kHz mono. */
async function decodeToMono(arrayBuffer) {
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    const length = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
    // An offline context with 1 channel resamples and down-mixes for us.
    const offline = new OfflineAudioContext(1, length, SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  } finally {
    ctx.close();
  }
}

/** Float32 samples -> 16-bit PCM WAV Blob. */
function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  writeStr(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); writeStr(8, "WAVE");
  writeStr(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

const blobToBase64 = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result); // data:audio/wav;base64,...
  reader.onerror = reject;
  reader.readAsDataURL(blob);
});

// ------------------------------------------------------------ wave player
/** Waveform + play button. Only one player plays at a time. */
class WavePlayer {
  static current = null;

  constructor(container, { label, src, download }) {
    this.el = document.createElement("div");
    this.el.className = "player";
    this.el.innerHTML = `
      <div class="meta"><b>${escapeHtml(label)}</b>${download
        ? `<a href="${src}" download="${download}" data-i18n="common.download">${t("common.download")}</a>` : ""}</div>
      <button class="play">▶</button>
      <canvas></canvas>
      <span class="time">0:00.0 / 0:00.0</span>`;
    container.append(this.el);
    this.canvas = $("canvas", this.el);
    this.button = $(".play", this.el);
    this.timeLabel = $(".time", this.el);
    this.audio = new Audio(src);
    this.peaks = null;

    this.button.onclick = () => this.toggle();
    this.canvas.onclick = (e) => {
      if (!this.audio.duration) return;
      this.audio.currentTime = (e.offsetX / this.canvas.clientWidth) * this.audio.duration;
      this.draw();
      this.updateTime();
    };
    this.audio.onended = () => { this.button.textContent = "▶"; this.draw(); };
    this.audio.onloadedmetadata = () => this.updateTime();
    new ResizeObserver(() => this.draw()).observe(this.canvas);
    this.loadPeaks(src);
  }

  async loadPeaks(src) {
    try {
      const samples = await decodeToMono(await (await fetch(src)).arrayBuffer());
      const bins = 400, step = Math.max(1, Math.floor(samples.length / bins));
      this.peaks = Array.from({ length: bins }, (_, i) => {
        let max = 0;
        for (let j = i * step; j < Math.min(samples.length, (i + 1) * step); j++) max = Math.max(max, Math.abs(samples[j]));
        return max;
      });
      const norm = Math.max(...this.peaks, 1e-4);
      this.peaks = this.peaks.map((p) => p / norm);
      this.draw();
    } catch (err) {
      console.warn("waveform", err);
    }
  }

  toggle() {
    if (this.audio.paused) {
      if (WavePlayer.current && WavePlayer.current !== this) WavePlayer.current.pause();
      WavePlayer.current = this;
      this.audio.play();
      this.button.textContent = "❚❚";
      this.tick();
    } else {
      this.pause();
    }
  }

  pause() { this.audio.pause(); this.button.textContent = "▶"; }

  tick() {
    this.draw();
    this.updateTime();
    if (!this.audio.paused) requestAnimationFrame(() => this.tick());
  }

  updateTime() {
    this.timeLabel.textContent = `${fmtTime(this.audio.currentTime)} / ${fmtTime(this.audio.duration || 0)}`;
  }

  draw() {
    const c = this.canvas, dpr = devicePixelRatio || 1;
    c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
    const g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    if (!this.peaks) return;
    const styles = getComputedStyle(document.documentElement);
    const progress = this.audio.duration ? this.audio.currentTime / this.audio.duration : 0;
    const barW = c.width / this.peaks.length;
    this.peaks.forEach((p, i) => {
      const h = Math.max(1.5 * dpr, p * c.height * 0.9);
      g.fillStyle = i / this.peaks.length <= progress ? styles.getPropertyValue("--accent") : styles.getPropertyValue("--wave");
      g.fillRect(i * barW, (c.height - h) / 2, Math.max(1, barW - dpr * 0.6), h);
    });
  }
}

// ---------------------------------------------------------- input slots
function renderSlot(slot) {
  const s = state.slots[slot];
  if (!s) return;
  const drop = $(`[data-drop="${slot}"]`);
  drop.classList.add("filled");
  drop.innerHTML = "";
  const label = `${s.name}(${t("common.seconds", { v: s.duration.toFixed(1) })})`;
  new WavePlayer(drop, { label, src: s.url });
}

async function setSlot(slot, blobOrFile, name) {
  try {
    const samples = await decodeToMono(await blobOrFile.arrayBuffer());
    const blob = encodeWav(samples, SAMPLE_RATE);
    state.slots[slot] = { blob, name, duration: samples.length / SAMPLE_RATE, url: URL.createObjectURL(blob) };
    renderSlot(slot);
    updateGenerateButton();
  } catch (err) {
    toast(t("toast.badAudio", { v: err.message }), "error");
  }
}

/** Empty a slot and restore its drop hint. */
function clearSlot(slot) {
  state.slots[slot] = null;
  const key = slot === "content" ? "input.drop" : "prompt.drop";
  const drop = $(`[data-drop="${slot}"]`);
  drop.classList.remove("filled");
  drop.innerHTML = `<p data-i18n="${key}">${t(key)}</p>`;
  updateGenerateButton();
}

function setupDropZones() {
  $$("[data-drop]").forEach((zone) => {
    const slot = zone.dataset.drop;
    zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
    zone.ondragleave = () => zone.classList.remove("over");
    zone.ondrop = (e) => {
      e.preventDefault(); zone.classList.remove("over");
      const file = e.dataTransfer.files[0];
      if (file) setSlot(slot, file, file.name);
    };
  });
  $$("[data-file]").forEach((input) => {
    input.onchange = () => {
      const file = input.files[0];
      if (file) setSlot(input.dataset.file, file, file.name);
      input.value = "";
    };
  });
}

// ------------------------------------------------------------- recording
const recorder = { media: null, chunks: [], slot: null, stream: null, start: 0, raf: 0, cancelled: false };

async function startRecording(slot) {
  try {
    recorder.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    toast(t("toast.noMic", { v: err.message }), "error");
    return;
  }
  recorder.slot = slot; recorder.chunks = []; recorder.cancelled = false;
  recorder.media = new MediaRecorder(recorder.stream);
  recorder.media.ondataavailable = (e) => recorder.chunks.push(e.data);
  recorder.media.onstop = () => {
    recorder.stream.getTracks().forEach((tr) => tr.stop());
    cancelAnimationFrame(recorder.raf);
    $("#record-sheet").hidden = true;
    if (!recorder.cancelled) {
      const blob = new Blob(recorder.chunks, { type: recorder.media.mimeType });
      setSlot(recorder.slot, blob, t("rec.name", { v: new Date().toLocaleTimeString(LANG) }));
    }
  };
  recorder.media.start();
  recorder.start = performance.now();
  $("#record-sheet").hidden = false;
  drawLevel();
}

function drawLevel() {
  const ctx = new AudioContext();
  const analyser = ctx.createAnalyser();
  ctx.createMediaStreamSource(recorder.stream).connect(analyser);
  const data = new Uint8Array(analyser.fftSize);
  const canvas = $("#level-meter"), g = canvas.getContext("2d");
  const loop = () => {
    if (recorder.media.state !== "recording") { ctx.close(); return; }
    analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (const v of data) peak = Math.max(peak, Math.abs(v - 128) / 128);
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.fillStyle = peak > 0.9 ? "#ff3b30" : "#34c759";
    g.fillRect(0, 0, canvas.width * peak, canvas.height);
    $("#record-timer").textContent = t("common.seconds", { v: ((performance.now() - recorder.start) / 1000).toFixed(1) });
    recorder.raf = requestAnimationFrame(loop);
  };
  loop();
}

function setupRecording() {
  $$("[data-record]").forEach((btn) => (btn.onclick = () => startRecording(btn.dataset.record)));
  $("#record-stop").onclick = () => recorder.media.stop();
  $("#record-cancel").onclick = () => { recorder.cancelled = true; recorder.media.stop(); };
}

// ------------------------------------------------------------ parameters
const DEFAULTS = {
  "first-steps": 16, "other-steps": 1, temperature: 1, seed: 0, greedy: true, "prompt-seconds": 3,
  "num-unprompted": 3, "ls-prompt-seconds": 3,
};
const SECOND_SLIDERS = ["prompt-seconds", "ls-prompt-seconds"];

function refreshParamLabels() {
  $$(".slider-row input[type=range]").forEach((r) => {
    const out = r.nextElementSibling;
    out.textContent = r.id === "temperature" ? Number(r.value).toFixed(2)
      : SECOND_SLIDERS.includes(r.id) ? t("common.seconds", { v: Number(r.value).toFixed(1) }) : r.value;
  });
}

function setupParams() {
  const saved = JSON.parse(localStorage.getItem("soundstorm-params") || "{}");
  const setValue = (id, value) => {
    const el = $(`#${id}`);
    if (el.type === "checkbox") el.checked = value; else el.value = value;
  };
  for (const [id, def] of Object.entries(DEFAULTS)) setValue(id, saved[id] ?? def);
  const save = () => {
    refreshParamLabels();
    const values = Object.fromEntries(Object.keys(DEFAULTS).map((id) => {
      const el = $(`#${id}`);
      return [id, el.type === "checkbox" ? el.checked : el.value];
    }));
    localStorage.setItem("soundstorm-params", JSON.stringify(values));
  };
  $$("input", $('.content[data-view="generate"]')).forEach((el) => el.addEventListener("input", save));
  $("#dice").onclick = () => { $("#seed").value = Math.floor(Math.random() * 1e6); save(); };
  $("#reset-params").onclick = () => { for (const [id, def] of Object.entries(DEFAULTS)) setValue(id, def); save(); };
  save();

  $$("#prompt-mode button").forEach((btn) => (btn.onclick = () => {
    state.promptMode = btn.dataset.mode;
    $$("#prompt-mode button").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".mode-pane").forEach((p) => (p.hidden = p.dataset.pane !== state.promptMode));
    updateGenerateButton();
  }));
}

function collectParams() {
  return {
    first_level_steps: Number($("#first-steps").value),
    other_level_steps: Number($("#other-steps").value),
    temperature: Number($("#temperature").value),
    greedy_last_step: $("#greedy").checked,
    seed: $("#seed").value === "" ? null : Number($("#seed").value),
    prompt_seconds: Number($(state.task === "librispeech" ? "#ls-prompt-seconds" : "#prompt-seconds").value),
  };
}

// ----------------------------------------------------------------- tasks
// Demo tasks of the SoundStorm paper page
// (https://google-research.github.io/seanet/soundstorm/examples/).
// "Use Google's sample audio" loads the page's inputs into the slots; the
// server downloads and caches them (/google/<file>). Google's outputs for the
// same example are shown next to ours for comparison.
const GOOGLE_SAMPLES = {
  // Dialogue Synthesis: text + voice prompt -> dialogue. Only Google's voice
  // prompt is used as input; Google's two synthesized dialogues are shown for
  // comparison. We have no text-to-semantic model, so the semantic tokens come
  // from the user's own content audio and the text is shown for reference.
  dialogue: ["rb_travel", "mp_joke", "mr_sport", "pj_music", "jm_sleep"],
  // Unprompted and Prompted Generation on LibriSpeech test-clean.
  librispeech: ["0", "1", "2", "3"],
};
const NUM_GOOGLE_UNPROMPTED = 3;

/** Files of one Google example: {inputs: {slot: file}, refs: {track: file}, text}. */
function googleExample(task, id) {
  if (task === "dialogue") {
    return {
      inputs: { prompt: `dialogue/${id}_prompt.mp3` },
      refs: { google_dialogue_1: `dialogue/${id}_1.mp3`, google_dialogue_2: `dialogue/${id}_2.mp3` },
      text: `dialogue/${id}.txt`,
    };
  }
  const refs = { google_input: `librispeech/${id}_original.mp3` };
  for (let i = 0; i < NUM_GOOGLE_UNPROMPTED; i++) refs[`google_unprompted_${i}`] = `librispeech/${id}_unprompted_${i}.mp3`;
  refs.google_prompted = `librispeech/${id}_prompted.mp3`;
  return { inputs: { content: `librispeech/${id}_original.mp3` }, refs, text: null };
}

const useGoogle = () => state.task !== "free" && $("#google-use").checked;

function renderTask() {
  const task = state.task;
  $$("#task-switch button").forEach((b) => b.classList.toggle("active", b.dataset.task === task));
  $("#task-hint").textContent = t(`task.${task}Hint`);
  $("#google-pane").hidden = task === "free";
  $$("[data-task-only]").forEach((el) => (el.hidden = el.dataset.taskOnly !== task));
  $("#google-select-row").hidden = !useGoogle();
  $("#google-players").hidden = !useGoogle();

  // Dialogue always uses a prompt file; LibriSpeech uses the first seconds of the input.
  $("#prompt-card").hidden = task === "librispeech";
  $("#prompt-mode").hidden = task === "dialogue";
  const mode = task === "dialogue" ? "file" : state.promptMode;
  $$(".mode-pane").forEach((p) => (p.hidden = p.dataset.pane !== mode));
  $("#input-title").dataset.i18n = task === "free" ? "input.title" : `input.title_${task}`;
  $("#input-sub").dataset.i18n = task === "free" ? "input.sub" : `input.sub_${task}`;
  applyI18n($("#input-title").parentElement);

  const samples = GOOGLE_SAMPLES[task] || [];
  const select = $("#google-sample");
  if (select.dataset.task !== task) {
    select.dataset.task = task;
    select.innerHTML = samples.map((id) => `<option value="${id}">${t("google.sample", { v: id })}</option>`).join("");
  }
  updateGenerateButton();
}

async function fetchGoogleBlob(file) {
  const res = await fetch(`/google/${file}`);
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.code ? t(`err.${data.code}`, { v: data.detail ?? "" }) : `HTTP ${res.status}`);
  }
  return res.blob();
}

/** Load the selected Google example into the input slots and show Google's outputs. */
async function loadGoogleExample() {
  if (!useGoogle()) { state.google = null; return; }
  const task = state.task, id = $("#google-sample").value;
  const example = googleExample(task, id);
  // A Google file left in a slot that this example does not fill (e.g. the
  // LibriSpeech original in the content slot) is cleared; own audio is kept.
  for (const slot of Object.keys(state.slots)) {
    if (state.slots[slot]?.fromGoogle && !(slot in example.inputs)) clearSlot(slot);
  }
  const token = (state.googleToken = Symbol("google")); // ignore stale loads
  state.google = { task, id, refs: {} };
  const players = $("#google-players");
  players.innerHTML = `<p class="hint"><span class="spinner"></span>${t("google.loading")}</p>`;
  try {
    for (const [slot, file] of Object.entries(example.inputs)) {
      const blob = await fetchGoogleBlob(file);
      if (token !== state.googleToken) return;
      await setSlot(slot, blob, file.split("/").pop());
      if (state.slots[slot]) state.slots[slot].fromGoogle = true;
    }
    if (example.text) {
      const text = await (await fetchGoogleBlob(example.text)).text();
      if (token !== state.googleToken) return;
      // Turns are separated by "|" on the page; the editor shows one turn per line.
      $("#tts-text").value = text.split("|").map((s) => s.trim()).filter(Boolean).join("\n");
      setContentMode("tts"); // the dialogue text is ready to be synthesized
    }
    state.google.refs = Object.fromEntries(Object.entries(example.refs).map(([k, f]) => [k, `/google/${f}`]));
    players.innerHTML = "";
    renderGooglePlayers(players, state.google.refs);
  } catch (err) {
    if (token === state.googleToken) {
      players.innerHTML = "";
      toast(err.message, "error");
    }
  }
}

function googleTrackLabel(key) {
  const name = key.replace(/^google_/, "");
  const m = name.match(/^(unprompted|dialogue)_(\d+)$/);
  const label = !m ? t(`result.${name}`)
    : m[1] === "unprompted" ? t("result.unprompted", { v: Number(m[2]) + 1 }) : t("result.dialogue", { v: m[2] });
  return t("google.label", { v: label });
}

function renderGooglePlayers(container, refs) {
  for (const [key, src] of Object.entries(refs)) new WavePlayer(container, { label: googleTrackLabel(key), src });
}

/** Content source: own audio (record / file) or TTS of a text. */
function setContentMode(mode) {
  state.contentMode = mode;
  $$("#content-mode button").forEach((b) => b.classList.toggle("active", b.dataset.cmode === mode));
  $$("[data-cpane]").forEach((p) => (p.hidden = p.dataset.cpane !== mode));
}

/** Show the last TTS output with a "use as content" button. */
function renderTtsPreview() {
  const box = $("#tts-preview");
  box.innerHTML = "";
  $("#tts-adopt-row").hidden = !state.tts;
  if (!state.tts) return;
  new WavePlayer(box, { label: t("tts.preview"), src: state.tts.url, download: `tts_${state.tts.id}.wav` });
  $("#tts-info").textContent = t("tts.done", { v: state.tts.duration_s, s: state.tts.tts_s });
}

/** Text (one turn per line) -> Kyutai TTS on the server (subprocess) -> preview. */
async function synthesizeText() {
  const turns = $("#tts-text").value.split("\n").map((s) => s.trim()).filter(Boolean);
  if (!turns.length) { toast(t("err.no_text"), "error"); return; }
  const btn = $("#tts-btn");
  state.busy = true; btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>${t("tts.running")}`;
  updateGenerateButton();
  try {
    const info = await api("/api/tts", { turns, seed: $("#seed").value === "" ? null : Number($("#seed").value) });
    const blob = await (await fetch(info.url)).blob();
    state.tts = { ...info, blob, url: URL.createObjectURL(blob) };
    renderTtsPreview();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    state.busy = false; btn.disabled = false;
    btn.textContent = t("tts.button");
    updateGenerateButton();
  }
}

/** Use the previewed TTS output as the content audio (its codebook 0 = what is said). */
async function adoptTts() {
  if (!state.tts) return;
  await setSlot("content", state.tts.blob, t("tts.name", { v: state.tts.id }));
  setContentMode("audio"); // show the adopted audio in the content slot
  toast(t("tts.adopted"));
}

function setupTasks() {
  state.task = localStorage.getItem("soundstorm-task") || "free";
  if (!(state.task in { free: 1, ...GOOGLE_SAMPLES })) state.task = "free";
  $$("#task-switch button").forEach((btn) => (btn.onclick = () => {
    state.task = btn.dataset.task;
    localStorage.setItem("soundstorm-task", state.task);
    renderTask();
    loadGoogleExample();
  }));
  $("#google-use").onchange = () => { renderTask(); loadGoogleExample(); };
  $("#google-sample").onchange = loadGoogleExample;
  $("#tts-btn").onclick = synthesizeText;
  $("#tts-adopt").onclick = adoptTts;
  $$("#content-mode button").forEach((b) => (b.onclick = () => setContentMode(b.dataset.cmode)));
  setContentMode("audio");
  renderTask();
  loadGoogleExample();
}

// ---------------------------------------------------------------- model
function renderCheckpoints() {
  const select = $("#ckpt-select");
  const previous = select.value;
  select.innerHTML = state.checkpoints.length
    ? state.checkpoints.map((c) => `<option value="${escapeHtml(c.path)}">${escapeHtml(c.path.split(/[\\/]/).slice(-3).join("/"))}(${c.size_mb} MB)</option>`).join("")
    : `<option value="">${t("side.noCkpt")}</option>`;
  if (previous) select.value = previous;
}

function renderModel() {
  const status = state.status;
  if (!status) return;
  const badge = $("#device-badge");
  badge.textContent = status.cuda ? (status.gpu || "GPU") : t("toolbar.cpuOnly");
  const m = status.model;
  badge.classList.toggle("ok", !!m);
  $("#subtitle").textContent = m ? `${m.params_m}M · Q=${m.num_levels} · ${m.device}` : t("app.noModel");
  $("#model-info").innerHTML = m ? [
    ["info.params", `${m.params_m} M`], ["info.levels", m.num_levels], ["info.dimDepth", `${m.dim} / ${m.depth}`],
    ["info.heads", m.num_heads], ["info.norm", m.conv_norm], ["info.device", m.device],
  ].map(([k, v]) => `<dt>${t(k)}</dt><dd>${escapeHtml(v)}</dd>`).join("") : "";
  updateGenerateButton();
}

async function loadModel() {
  const ckpt = $("#ckpt-path").value.trim() || $("#ckpt-select").value;
  if (!ckpt) { toast(t("toast.pickCkpt"), "error"); return; }
  const btn = $("#load-btn");
  btn.disabled = true; btn.textContent = t("side.loading");
  try {
    await api("/api/load", { ckpt, device: $("#device-select").value || null });
    state.status = await api("/api/status");
    renderModel();
    toast(t("toast.loaded"));
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false; btn.textContent = t("side.load");
  }
}

// ------------------------------------------------------------- generate
function updateGenerateButton() {
  let reason = "";
  if (!state.status?.loaded) reason = t("gen.needModel");
  else if (!state.slots.content) reason = t("gen.needInput");
  else if ((state.task === "dialogue" || (state.task === "free" && state.promptMode === "file")) && !state.slots.prompt) {
    reason = t("gen.needPrompt");
  }
  $("#generate-hint").textContent = state.busy ? t("gen.busy")
    : reason || t(state.task === "librispeech" ? "gen.readyLibrispeech" : "gen.ready", {
      v: state.slots.content.duration.toFixed(1), n: Number($("#num-unprompted").value) + 1,
    });
  const btn = $("#generate-btn");
  btn.disabled = state.busy || !!reason;
  btn.innerHTML = state.busy ? `<span class="spinner"></span>${t("gen.running")}` : t("gen.button");
}

async function generate() {
  state.busy = true;
  updateGenerateButton();
  try {
    const usesPrompt = state.task === "dialogue" || (state.task === "free" && state.promptMode === "file");
    const google = useGoogle() && state.google?.task === state.task ? state.google : null;
    const body = {
      task: state.task,
      name: google ? `Google ${t(`task.${state.task}`)} ${google.id}` : state.slots.content.name,
      content: await blobToBase64(state.slots.content.blob),
      prompt: usesPrompt ? await blobToBase64(state.slots.prompt.blob) : null,
      prompt_mode: state.promptMode,
      num_unprompted: Number($("#num-unprompted").value),
      google: google ? google.refs : null,
      params: collectParams(),
    };
    const meta = await api("/api/generate", body);
    showResult(meta);
    await refreshHistory(meta.id);
    toast(t("toast.generated", { v: meta.stats.elapsed_s }));
  } catch (err) {
    toast(err.message, "error");
  } finally {
    state.busy = false;
    updateGenerateButton();
  }
}

const RESULT_TRACKS = ["generated", "prompted", "resynth", "input", "prompt"];

/** Ordered result tracks: unprompted_0.. come right after "generated". */
function resultTrackKeys(files) {
  const unprompted = Object.keys(files).filter((k) => k.startsWith("unprompted_")).sort();
  return ["generated", ...unprompted, ...RESULT_TRACKS.slice(1)].filter((k) => files[k]);
}

function resultLabel(key) {
  const m = key.match(/^unprompted_(\d+)$/);
  return m ? t("result.unprompted", { v: Number(m[1]) + 1 }) : t(`result.${key}`);
}

function showResult(meta) {
  state.result = meta;
  if (WavePlayer.current) WavePlayer.current.pause();
  $("#result-card").hidden = false;
  $("#result-title").textContent = `${meta.name} · ${fmtDate(meta.created)}`;
  const players = $("#players");
  players.innerHTML = "";
  for (const key of resultTrackKeys(meta.files)) {
    new WavePlayer(players, { label: resultLabel(key), src: meta.files[key], download: `${meta.id}_${key}.wav` });
  }
  const refs = meta.google || {};
  $("#google-result").hidden = !Object.keys(refs).length;
  $("#google-result-players").innerHTML = "";
  renderGooglePlayers($("#google-result-players"), refs);
  renderStats();
  $("#result-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderStats() {
  const meta = state.result;
  if (!meta) return;
  const s = meta.stats;
  const mode = `${t(`task.${meta.task || "free"}`)} · ${t(`prompt.${meta.prompt_mode}`)}`;
  $("#stats").innerHTML = [
    ["stats.duration", t("common.seconds", { v: s.duration_s })], ["stats.elapsed", t("common.seconds", { v: s.elapsed_s })],
    ["stats.rtf", s.rtf], ["stats.passes", s.forward_passes], ["stats.frames", s.frames],
    ["stats.prompt", `${mode}(${s.prompt_frames})`], ["stats.match", `${(s.token_match * 100).toFixed(1)}%`],
    ["stats.tempSeed", `${meta.params.temperature} / ${meta.params.seed ?? "-"}`],
  ].map(([k, v]) => `<div><dt>${t(k)}</dt><dd>${escapeHtml(v)}</dd></div>`).join("");
}

function renderHistory(activeId) {
  const list = $("#history");
  list.innerHTML = state.history.length ? "" : `<li class="empty">${t("side.noHistory")}</li>`;
  for (const item of state.history) {
    const li = document.createElement("li");
    li.classList.toggle("active", item.id === activeId);
    li.innerHTML = `<span>${escapeHtml(item.name)}</span><small>${fmtDate(item.created)} · ${t("common.seconds", { v: item.stats.duration_s })}</small>`;
    li.onclick = () => {
      $$("#history li").forEach((x) => x.classList.remove("active"));
      li.classList.add("active");
      showResult(item);
    };
    list.append(li);
  }
}

async function refreshHistory(activeId = state.result?.id) {
  state.history = await api("/api/history");
  renderHistory(activeId);
}

// ------------------------------------------------------------- language
function setupLanguageSwitch() {
  const box = $("#lang-switch");
  box.innerHTML = Object.entries(LANGUAGES).map(([code, label]) => `<button data-lang="${code}">${label}</button>`).join("");
  $$("button", box).forEach((btn) => (btn.onclick = () => changeLanguage(btn.dataset.lang)));
}

/** Switch language and re-render every dynamic part of the page. */
async function changeLanguage(lang) {
  try {
    await setLang(lang);
  } catch (err) {
    toast(err.message, "error");
    return;
  }
  $$("#lang-switch button").forEach((b) => b.classList.toggle("active", b.dataset.lang === LANG));
  refreshParamLabels();
  renderCheckpoints();
  renderModel();
  renderHistory(state.result?.id);
  ["content", "prompt"].forEach(renderSlot);
  if (state.result) showResult(state.result);
  if (state.task) {
    $("#google-sample").dataset.task = ""; // rebuild translated option labels
    const selected = $("#google-sample").value;
    renderTask();
    if (selected) $("#google-sample").value = selected;
    renderTtsPreview();
    if (state.google?.refs && useGoogle()) {
      $("#google-players").innerHTML = "";
      renderGooglePlayers($("#google-players"), state.google.refs);
    }
  }
  updateGenerateButton();
  languageHooks.forEach((hook) => hook());
}

// Other scripts (train.js) register re-render callbacks here.
const languageHooks = [];

// ----------------------------------------------------------------- views
const viewHooks = []; // called with the view name when it becomes visible

function showView(view) {
  $$("#view-switch button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$("main[data-view]").forEach((m) => (m.hidden = m.dataset.view !== view));
  $$("[data-side]").forEach((s) => (s.hidden = s.dataset.side !== view));
  localStorage.setItem("soundstorm-view", view);
  viewHooks.forEach((hook) => hook(view));
}

// ------------------------------------------------------------------ boot
async function boot() {
  setupLanguageSwitch();
  await changeLanguage(LANG);
  setupDropZones();
  setupRecording();
  setupParams();
  setupTasks();
  $("#load-btn").onclick = loadModel;
  $("#generate-btn").onclick = generate;
  $("#refresh-history").onclick = () => refreshHistory();
  $("#toggle-sidebar").onclick = () => $("#sidebar").classList.toggle("hidden");
  $("#zoom").onclick = () => $("#window").classList.toggle("zoomed");
  $$("#view-switch button").forEach((b) => (b.onclick = () => showView(b.dataset.view)));
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("#generate-btn").disabled) generate();
    if (e.code === "Space" && WavePlayer.current && e.target === document.body) { e.preventDefault(); WavePlayer.current.toggle(); }
  });
  try {
    state.checkpoints = await api("/api/checkpoints");
    renderCheckpoints();
    state.status = await api("/api/status");
    renderModel();
    await refreshHistory();
  } catch (err) {
    toast(t("toast.noServer", { v: err.message }), "error");
  }
}

boot().then(() => showView(localStorage.getItem("soundstorm-view") || "generate"));
