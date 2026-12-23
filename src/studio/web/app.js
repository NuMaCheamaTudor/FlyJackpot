"use strict";
// FlyJackpot Research Studio — browser interface (no external dependencies).
// All telemetry shown here comes from the server's recorded episode data.

const $ = (id) => document.getElementById(id);
const MODES = ["walk", "turn", "approach", "avoid", "stop", "probe", "resume", "done", "recover"];
const MODE_COLORS = { walk: "#6ddcbd", turn: "#a880f2", approach: "#549ef9", avoid: "#fa993f",
  stop: "#f25454", probe: "#fdd940", resume: "#8ce673", done: "#999999", recover: "#f273bf" };
const KIND_COLORS = { pillar: "#8c94a8", block: "#9e8570", bead: "#f29e33", post: "#5cb8e0", patch: "#edcc40" };
const KIND_DEFAULTS = { bead: { size: 0.45, height: 0.25 }, post: { size: 0.4, height: 0.25 },
  pillar: { size: 0.8, height: 1.2 }, block: { size: 0.9, height: 0.8 }, patch: { size: 1.2, height: 0.1 } };
const TARGET_KINDS = new Set(["bead", "post", "patch"]);
const COLLIDES = new Set(["pillar", "block", "bead", "post"]);
const EVENT_COLORS = { interaction_start: "#fdd940", interaction_end: "#e0b830", fault: "#ff5555",
  waypoint: "#7fb2ff", target: "#549ef9", protocol: "#ffa04b", contact: "#f08aa5", mode: null, plan: null };

const S = {
  scenarios: [], scenario: null, config: null, baseConfig: null, edited: false, tool: "select",
  episode: null, tel: null, episodeId: null, live: false, followLive: true,
  t: 0, playing: false, speed: 1, lastNow: performance.now(), dirty: true,
  cam: { preset: "follow", az: 135, el: -30, dist: 9, lookat: [0, 0, 0.3] },
  orbit: { az: 135, el: -32, dist: 12, pan: [0, 0] }, zoom: { follow: 1, top: 1, close: 1, cinematic: 1 },
  ws: null, wsBusy: false, wsSent: 0, reqId: 0, lastKey: "", shownIndex: -1, renderMs: 0, encodeMs: 0,
  frameUrl: null, pollTimer: null, exportJob: null, lastIndex: -1, editorDrag: null,
};

// ------------------------------------------------------------------ http
async function api(path, options = {}) {
  const init = { method: options.method || "GET", headers: {} };
  if (options.body !== undefined) {
    init.body = JSON.stringify(options.body);
    init.headers["Content-Type"] = "application/json";
  }
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch (e) { data = { error: response.statusText }; }
  if (!response.ok) throw new Error(data && data.error ? data.error : `HTTP ${response.status}`);
  return data;
}

// ------------------------------------------------------------- utilities
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const deg = (r) => (r * 180) / Math.PI;
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const wrap180 = (a) => ((((a + 180) % 360) + 360) % 360) - 180;
function bisectRight(arr, x) { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m + 1; else hi = m; } return lo; }
function frameIndex() {
  if (!S.tel || !S.tel.tick.length) return -1;
  return clamp(bisectRight(S.tel.tick, Math.round(S.t * 1e4 + 1e-6)) - 1, 0, S.tel.tick.length - 1);
}
function endTime() { return S.tel && S.tel.tick.length ? S.tel.tick[S.tel.tick.length - 1] * 1e-4 : 0; }
function plannedEnd() {
  if (S.live && S.episode && S.episode.meta && S.episode.meta.duration_s) return S.episode.meta.duration_s;
  return endTime();
}
function setError(msg) { const e = $("cfg-error"); e.textContent = msg || ""; e.classList.toggle("hidden", !msg); }
function bytes(n) { return n ? (n / 1048576).toFixed(0) + " MB" : "—"; }

// ------------------------------------------------------------- scenarios
async function init() {
  const state = await api("/api/state");
  S.scenarios = state.scenarios;
  const list = $("scenario-list");
  list.innerHTML = "";
  for (const sc of state.scenarios) {
    const div = document.createElement("div");
    div.className = "scenario";
    div.style.setProperty("--c", sc.accent);
    div.dataset.id = sc.id;
    const tag = sc.mode === "recorded-c0" ? "recorded playback" : sc.mode.replace("scripted-", "scripted · ");
    div.innerHTML = `<div class="n"></div><div class="m">${tag} · seed ${sc.seed} · ${sc.duration_s}s</div>`;
    div.querySelector(".n").textContent = sc.name;
    div.onclick = () => selectScenario(sc.id);
    list.appendChild(div);
  }
  const exp = $("export-camera");
  for (const c of state.cameras) exp.add(new Option(c, c, c === "cinematic", c === "cinematic"));
  renderEpisodeList(state.episodes);
  const legend = $("mode-legend");
  legend.innerHTML = MODES.map((m) => `<span><i style="background:${MODE_COLORS[m]}"></i>${m}</span>`).join("");
  connectSocket();
  const initial = new URLSearchParams(location.search).get("scenario") || "multi-object";
  await selectScenario(S.scenarios.some((s) => s.id === initial) ? initial : S.scenarios[0].id);
  pollSystem();
  setInterval(pollSystem, 2000);
  requestAnimationFrame(loop);
}

async function refreshEpisodes() {
  const state = await api("/api/state");
  renderEpisodeList(state.episodes);
  return state.episodes;
}

function renderEpisodeList(episodes) {
  S.episodeList = episodes;
  const list = $("episode-list");
  list.innerHTML = "";
  for (const ep of episodes) {
    const div = document.createElement("div");
    div.className = "episode" + (ep.id === S.episodeId ? " sel" : "");
    const kind = ep.kind === "phase31" ? "RECORDED PHASE 3.1" : (ep.status || "saved").toUpperCase();
    div.innerHTML = `<div class="k">${kind}${ep.created ? " · " + ep.created : ""}</div><div class="n"></div>`;
    div.querySelector(".n").textContent = ep.id;
    div.title = ep.path || "";
    div.onclick = () => openEpisode(ep.id);
    list.appendChild(div);
  }
}

async function selectScenario(id) {
  const sc = S.scenarios.find((s) => s.id === id);
  if (!sc) return;
  S.scenario = sc;
  document.querySelectorAll(".scenario").forEach((d) => d.classList.toggle("sel", d.dataset.id === id));
  document.documentElement.style.setProperty("--accent", sc.accent);
  $("sc-name").textContent = sc.name;
  const tag = $("sc-controller");
  tag.textContent = sc.controller;
  tag.classList.toggle("recorded", sc.mode === "recorded-c0");
  $("sc-desc").textContent = sc.description;
  $("sc-expected").textContent = sc.expected_behavior;
  setError("");
  const recorded = sc.mode === "recorded-c0";
  $("config").classList.toggle("hidden", recorded);
  if (recorded) {
    await openEpisode("phase31-integrated20");
    return;
  }
  $("cfg-seed").value = sc.seed;
  $("cfg-duration").value = sc.duration_s;
  await fetchConfig(sc.seed);
  S.edited = false;
  // Show the most recent saved episode of this scenario so the viewport is never empty.
  const saved = (S.episodeList || []).filter((e) => e.kind === "studio" && e.id.startsWith(id + "-") || e.id === "demo-" + id);
  const demo = saved.find((e) => e.id === "demo-" + id) || saved[0];
  if (demo && !S.live) await openEpisode(demo.id);
  else if (!S.live) { clearEpisode(); $("viewport-msg").textContent = "Press ▶ Start to compute this scenario live."; }
}

async function fetchConfig(seed) {
  try {
    const data = await api(`/api/scenarios/${S.scenario.id}?seed=${seed}`);
    S.config = data.scenario;
    S.baseConfig = JSON.parse(JSON.stringify(data.scenario));
    $("layout-hash").textContent = "layout " + data.layout_sha256.slice(0, 10);
    setError("");
  } catch (e) { setError(e.message); }
  drawEditor();
}

// ------------------------------------------------------------- episodes
function clearEpisode() {
  S.episode = null; S.tel = null; S.episodeId = null; S.t = 0; S.playing = false;
  $("frame").removeAttribute("src");
  $("viewport-msg").classList.remove("hidden");
  $("provenance").textContent = "NO EPISODE"; $("provenance").className = "badge muted";
  $("episode-title").textContent = "—";
  $("diag-banner").classList.add("hidden");
  S.dirty = true;
}

async function openEpisode(id) {
  try {
    const info = await api(`/api/episodes/${encodeURIComponent(id)}`);
    const tel = await api(`/api/episodes/${encodeURIComponent(id)}/telemetry?since=0`);
    S.episode = info; S.tel = tel; S.episodeId = id;
    S.live = !!tel.live; S.followLive = S.live;
    S.t = S.live ? endTime() : 0; S.playing = false; S.shownIndex = -1; S.lastKey = "";
    applyEpisodeChrome();
    if (S.live) startPolling();
    renderEpisodeList(S.episodeList || []);
    $("viewport-msg").classList.toggle("hidden", tel.tick.length > 0);
    if (!tel.tick.length) $("viewport-msg").textContent = "Waiting for the first simulated frame…";
    S.dirty = true;
  } catch (e) {
    setError(`Could not open episode: ${e.message}`);
  }
}

function applyEpisodeChrome() {
  const ep = S.episode, kind = ep.kind;
  const badge = $("provenance");
  if (S.live) { badge.textContent = "LIVE COMPUTATION"; badge.className = "badge live"; }
  else if (kind === "phase31") { badge.textContent = "RECORDED PLAYBACK · PHASE 3.1"; badge.className = "badge recorded"; }
  else { badge.textContent = "SAVED EPISODE · REPLAY"; badge.className = "badge saved"; }
  badge.title = ep.provenance || "";
  $("episode-title").textContent = `${ep.name} — ${ep.id} · seed ${ep.seed ?? "—"}`;
  const banner = $("diag-banner");
  banner.classList.remove("hidden");
  if (kind === "phase31") {
    banner.className = "diag-banner recorded";
    banner.textContent = "RECORDED Phase 3.1 episode: body driven by a scripted CPG schedule; full-C0 spikes recorded in lockstep (they did not steer the body). Replayed without re-simulation.";
  } else {
    banner.className = "diag-banner";
    banner.textContent = "SCRIPTED DIAGNOSTIC CONTROLLER — software demonstration of turning, stopping, approach and object probing. Not produced by a neural model; not a scientific result.";
  }
  $("live-banner").classList.toggle("hidden", !S.live);
  $("btn-pause-sim").classList.toggle("hidden", !S.live);
  $("btn-stop-sim").classList.toggle("hidden", !S.live);
  $("population-section").classList.toggle("hidden", !ep.population);
  $("drive-title").textContent = kind === "phase31" ? "Recorded motor command L / R (scripted schedule)" : "Scripted drive L / R";
  $("tele-source").textContent = S.live ? "(streaming from the live worker)" : kind === "phase31" ? "(recorded, Phase 3.1)" : "(recorded episode)";
  renderValidation();
}

function startPolling() {
  stopPolling();
  S.pollTimer = setInterval(pollLive, 350);
}
function stopPolling() { if (S.pollTimer) clearInterval(S.pollTimer); S.pollTimer = null; }

async function pollLive() {
  if (!S.episodeId || !S.tel) return;
  const id = S.episodeId;
  let data;
  try { data = await api(`/api/episodes/${encodeURIComponent(id)}/telemetry?since=${S.tel.tick.length}`); }
  catch (e) { return; }
  if (id !== S.episodeId) return;
  for (const key of ["tick", "pos", "heading", "speed", "mode", "drive", "probe", "stance", "touching", "target", "wall_s", "rss_bytes"]) {
    if (!S.tel[key]) S.tel[key] = [];
    S.tel[key].push(...(data[key] || []));
  }
  S.tel.events = data.events; S.tel.status = data.status; S.tel.error = data.error;
  S.tel.performance = data.performance; S.tel.validation = data.validation;
  if (S.tel.tick.length) $("viewport-msg").classList.add("hidden");
  if (S.followLive) S.t = endTime();
  const total = S.episode.meta.duration_s || 0;
  $("live-progress").textContent = `${data.status} · ${endTime().toFixed(2)} / ${total.toFixed(2)} s simulated`;
  $("btn-pause-sim").textContent = data.status === "paused" ? "Resume sim" : "Pause sim";
  S.dirty = true;
  if (!data.live) {
    stopPolling();
    S.live = false;
    $("live-progress").textContent = data.status === "failed" ? `FAILED: ${data.error}` : `${data.status}: episode saved`;
    if (data.status === "failed") setError(`Simulation failed: ${data.error}. Recorded frames up to the failure are kept.`);
    S.episode = await api(`/api/episodes/${encodeURIComponent(id)}`);
    S.tel.validation = S.episode.meta.validation;
    applyEpisodeChrome();
    await refreshEpisodes();
    if (data.status !== "failed") { S.followLive = false; }
  }
}

// ------------------------------------------------------------ live runs
async function startRun() {
  if (!S.scenario || S.scenario.mode === "recorded-c0") return;
  const seed = parseInt($("cfg-seed").value, 10);
  const duration = parseFloat($("cfg-duration").value);
  if (!Number.isInteger(seed) || seed < 0) return setError("Seed must be a non-negative integer.");
  if (!Number.isFinite(duration) || duration <= 0 || duration > 30) return setError("Duration must be between 0.1 and 30 s.");
  const body = { scenario_id: S.scenario.id, seed, duration_s: Math.round(duration * 1e4) / 1e4 };
  if (S.edited) {
    body.objects = S.config.objects;
    body.start = S.config.start;
    body.targets = S.config.controller.targets;
  }
  setError("");
  $("btn-start").disabled = true;
  try {
    const data = await api("/api/runs", { method: "POST", body });
    await refreshEpisodes();
    await openEpisode(data.episode.id);
    S.cam.preset = S.cam.preset || "follow";
  } catch (e) {
    setError(e.message);
  } finally {
    $("btn-start").disabled = false;
  }
}

async function simCommand(cmd) {
  if (!S.episodeId) return;
  try { await api(`/api/runs/${encodeURIComponent(S.episodeId)}/${cmd}`, { method: "POST" }); }
  catch (e) { setError(e.message); }
}

// --------------------------------------------------------------- render
function connectSocket() {
  const ws = new WebSocket(`ws://${location.host}/ws/render`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (msg) => {
    S.wsBusy = false;
    if (typeof msg.data === "string") {
      const err = JSON.parse(msg.data);
      $("render-stats").textContent = "render error: " + err.error;
      return;
    }
    const view = new DataView(msg.data);
    S.shownIndex = view.getUint32(4, true);
    S.renderMs = view.getFloat32(8, true); S.encodeMs = view.getFloat32(12, true);
    const blob = new Blob([new Uint8Array(msg.data, 16)], { type: "image/jpeg" });
    const url = URL.createObjectURL(blob);
    const img = $("frame");
    img.onload = () => { if (S.frameUrl) URL.revokeObjectURL(S.frameUrl); S.frameUrl = url; };
    img.src = url;
    const fps = 1000 / Math.max(1, performance.now() - S.wsSent);
    $("render-stats").textContent = `render ${S.renderMs.toFixed(1)} ms · jpeg ${S.encodeMs.toFixed(1)} ms · ${fps.toFixed(0)} fps`;
  };
  ws.onclose = () => { S.ws = null; S.wsBusy = false; setTimeout(connectSocket, 1000); };
  ws.onopen = () => { S.ws = ws; S.wsBusy = false; S.lastKey = ""; };
}

function requestRender(index) {
  if (!S.ws || S.ws.readyState !== 1 || index < 0) return;
  if (S.wsBusy && performance.now() - S.wsSent < 2000) return;
  const vp = $("viewport");
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.round(vp.clientWidth * ratio / 16) * 16, h = Math.round(vp.clientHeight * ratio / 16) * 16;
  const scale = Math.min(1, 1600 / w, 1000 / h);
  w = Math.max(320, Math.round(w * scale / 16) * 16); h = Math.max(240, Math.round(h * scale / 16) * 16);
  const c = S.cam;
  const overlays = { trajectory: $("ov-trajectory").checked, contacts: $("ov-contacts").checked,
    all_contacts: $("ov-all").checked, mode_ring: $("ov-mode").checked, target: true, highlight: true };
  const camera = { azimuth: +c.az.toFixed(2), elevation: +c.el.toFixed(2), distance: +c.dist.toFixed(3),
    lookat: c.lookat.map((v) => +v.toFixed(3)) };
  const key = JSON.stringify([S.episodeId, index, camera, overlays, w, h]);
  if (key === S.lastKey) return;
  S.lastKey = key;
  S.wsBusy = true; S.wsSent = performance.now();
  S.ws.send(JSON.stringify({ req: ++S.reqId, episode: S.episodeId, index, camera, width: w, height: h, overlays, quality: 84 }));
}

// --------------------------------------------------------------- camera
function framePose(i) {
  const p = S.tel.pos[i] || [0, 0, 0];
  const h = S.tel.heading[i] || 0;
  return { x: p[0] || 0, y: p[1] || 0, z: p[2] || 0, h };
}
function cameraTarget(i, dt) {
  const pose = framePose(i);
  let preset = S.cam.preset;
  if (preset === "cinematic") {
    const m = MODES[S.tel.mode[i]];
    preset = m === "stop" || m === "probe" ? "close" : m === "turn" ? "cine-orbit" : "follow";
    if (S.tel.mode[i] === null || S.tel.mode[i] === undefined) preset = "follow";
  }
  const dir = [Math.cos(pose.h), Math.sin(pose.h)];
  const zoom = S.zoom[S.cam.preset] || 1;
  switch (preset) {
    case "top": return { az: 90, el: -89.9, dist: 30 * zoom, lookat: [pose.x, pose.y, 0] };
    case "close": return { az: deg(pose.h) + 145, el: -18, dist: 4.2 * zoom, lookat: [pose.x + 0.7 * dir[0], pose.y + 0.7 * dir[1], Math.max(0.5, pose.z - 0.4)] };
    case "cine-orbit": S.orbit.cineAz = (S.orbit.cineAz ?? S.cam.az) + 14 * dt * S.speed * (S.playing ? 1 : 0);
      return { az: S.orbit.cineAz, el: -34, dist: 11 * zoom, lookat: [pose.x, pose.y, 0.3] };
    case "orbit": return { az: S.orbit.az, el: S.orbit.el, dist: S.orbit.dist, lookat: [pose.x + S.orbit.pan[0], pose.y + S.orbit.pan[1], 0.3] };
    default: return { az: deg(pose.h), el: -30, dist: 9 * zoom, lookat: [pose.x + dir[0], pose.y + dir[1], 0.3] };
  }
}
function updateCamera(dt, index) {
  if (index < 0) return;
  const target = cameraTarget(index, dt);
  const c = S.cam;
  // Exponential smoothing keeps transitions smooth without hiding behaviour.
  const k = c.preset === "orbit" ? 1 : 1 - Math.exp(-dt * (c.snap ? 60 : 5));
  c.snap = false;
  c.az += wrap180(target.az - c.az) * k;
  c.el += (target.el - c.el) * k;
  c.dist += (target.dist - c.dist) * k;
  for (let j = 0; j < 3; j++) c.lookat[j] += (target.lookat[j] - c.lookat[j]) * (c.preset === "orbit" ? 1 : Math.min(1, k * 1.6));
}
function setCamera(preset) {
  if (preset === "orbit" && S.cam.preset !== "orbit") {
    S.orbit.az = S.cam.az; S.orbit.el = S.cam.el; S.orbit.dist = S.cam.dist; S.orbit.pan = [0, 0];
  }
  if (preset === "cinematic") S.orbit.cineAz = S.cam.az;
  S.cam.preset = preset;
  document.querySelectorAll("#camera-buttons button").forEach((b) => b.classList.toggle("active", b.dataset.cam === preset));
  $("hud-cam").textContent = "camera: " + (preset === "orbit" ? "free orbit (drag · shift-drag pan · wheel zoom)" : preset);
}
function resetCamera() {
  S.zoom = { follow: 1, top: 1, close: 1, cinematic: 1 };
  S.orbit = { az: 135, el: -32, dist: 12, pan: [0, 0] };
  setCamera("follow");
  S.cam.snap = true;
}
function bindViewport() {
  const img = $("frame");
  let drag = null;
  img.addEventListener("contextmenu", (e) => e.preventDefault());
  img.addEventListener("mousedown", (e) => {
    if (S.cam.preset !== "orbit") setCamera("orbit");
    drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 };
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const a = (S.orbit.az * Math.PI) / 180, s = S.orbit.dist / 400;
      S.orbit.pan[0] += (-Math.sin(a) * dx - Math.cos(a) * dy) * s * -1;
      S.orbit.pan[1] += (Math.cos(a) * dx - Math.sin(a) * dy) * s * -1;
    } else {
      S.orbit.az -= dx * 0.35;
      S.orbit.el = clamp(S.orbit.el - dy * 0.3, -89.9, -2);
    }
  });
  window.addEventListener("mouseup", () => { drag = null; });
  img.addEventListener("wheel", (e) => {
    e.preventDefault();
    const f = Math.exp(e.deltaY * 0.0012);
    if (S.cam.preset === "orbit") S.orbit.dist = clamp(S.orbit.dist * f, 1.2, 80);
    else S.zoom[S.cam.preset] = clamp((S.zoom[S.cam.preset] || 1) * f, 0.2, 6);
  }, { passive: false });
}

// --------------------------------------------------------------- loop
function loop(now) {
  const dt = Math.min(0.1, (now - S.lastNow) / 1000);
  S.lastNow = now;
  if (S.tel && S.tel.tick.length) {
    if (S.playing) {
      S.t += dt * S.speed;
      const end = endTime();
      if (S.t >= end) {
        S.t = end;
        if (S.live) S.followLive = true; else S.playing = false;
      }
    }
    const index = frameIndex();
    updateCamera(dt, index);
    requestRender(index);
    if (index !== S.lastIndex || S.dirty) { updatePanels(index); S.lastIndex = index; S.dirty = false; }
    drawScrub(index);
  }
  $("btn-play").textContent = S.playing ? "❚❚" : "▶";
  requestAnimationFrame(loop);
}

// --------------------------------------------------------------- panels
function updatePanels(i) {
  const T = S.tel, ep = S.episode;
  if (!T || i < 0) return;
  const t = T.tick[i] * 1e-4;
  const mode = T.mode[i] !== null && T.mode[i] !== undefined ? MODES[T.mode[i]] : null;
  $("hud-time").textContent = `${t.toFixed(3)} s`;
  const chip = $("hud-mode");
  chip.textContent = mode ? mode.toUpperCase() : ep.kind === "phase31" ? "SCRIPTED CPG" : "—";
  chip.style.background = mode ? MODE_COLORS[mode] : "#6ddcbd";
  let label = "";
  if (mode === "probe") label = `DIAGNOSTIC SCRIPTED INTERACTION · foreleg probe of ${T.target[i]}`;
  else if (mode === "stop") label = `Stopped at ${T.target[i] || "waypoint"}`;
  else if (mode === "approach") label = `Approaching ${T.target[i]}`;
  else if (mode === "avoid") label = "Avoiding obstacle";
  else if (mode === "turn") label = "Turning (scripted)";
  else if (mode === "recover") label = "Scripted recovery · backing away";
  else if (mode === "resume") label = "Resuming locomotion";
  if (T.touching[i] && T.touching[i].length) label += `  ·  contact: ${T.touching[i].join(", ")}`;
  $("hud-label").textContent = label;
  $("time-readout").textContent = `${t.toFixed(3)} / ${plannedEnd().toFixed(3)} s`;
  $("frame-readout").textContent = `frame ${i + 1}/${T.tick.length} · tick ${T.tick[i].toLocaleString()}`;

  const pos = T.pos[i] || [], perf = T.performance || (ep.meta && ep.meta.performance);
  const wall = T.wall_s[i];
  const rows = [["sec", "Clock"], ["Simulation time", `${t.toFixed(4)} s`],
    ["Wall-clock (compute)", wall !== null && wall !== undefined ? `${wall.toFixed(2)} s` : "—"],
    ["Throughput at frame", wall ? `${(t / wall).toFixed(4)} sim s / s` : "—"]];
  if (perf && perf.sim_seconds_per_wall_second) rows.push(["Episode throughput", `${perf.sim_seconds_per_wall_second.toFixed(4)}×`]);
  if (ep.meta && ep.meta.recorded_sim_seconds_per_wall_second) rows.push(["Recorded throughput", `${ep.meta.recorded_sim_seconds_per_wall_second.toFixed(4)}×`]);
  rows.push(["sec", "Body (recorded)"],
    ["Position x / y / z", `${fmt(pos[0])} / ${fmt(pos[1])} / ${fmt(pos[2])} mm`],
    ["Heading", `${fmt(deg(T.heading[i] || 0), 1)}°`], ["Speed", `${fmt(T.speed[i], 1)} mm/s`]);
  if (T.stance[i] !== null && T.stance[i] !== undefined) rows.push(["Legs in ground contact", `${T.stance[i]} / 6`]);
  rows.push(["sec", "Controller"], ["Mode", mode || (ep.kind === "phase31" ? "scripted CPG schedule" : "—")]);
  const drive = T.drive[i];
  if (drive) rows.push(["Drive L / R", `${fmt(drive[0])} / ${fmt(drive[1])}`]);
  if (T.target[i]) rows.push(["Target", T.target[i]]);
  if (T.probe[i]) rows.push(["Probe posture", `${(T.probe[i] * 100).toFixed(0)} %`]);
  rows.push(["Object contacts", (T.touching[i] || []).join(", ") || "none"]);
  if (ep.population) {
    const bins = ep.population.bin_ticks, b = clamp(bisectRight(bins, T.tick[i]) - 2, 0, bins.length - 2);
    rows.push(["sec", "Recorded full C0 (50 ms bin)"]);
    rows.push(["Whole-C0 spikes", ep.population.groups["Whole C0"][b].toLocaleString()]);
    for (const g of ["MN9", "ORN", "KC", "MBON"]) rows.push([`${g} spikes`, String(ep.population.groups[g][b])]);
    if (ep.runtime) {
      const w = ep.runtime.find((r) => r.end >= T.tick[i]) || ep.runtime[ep.runtime.length - 1];
      rows.push(["Brain / physics (window)", `${(w.brain_s * 1000).toFixed(0)} / ${(w.physics_s * 1000).toFixed(0)} ms`]);
      rows.push(["Host / brain RSS", `${bytes(w.host_rss_bytes)} / ${bytes(w.brain_rss_bytes)}`]);
    }
  }
  if (T.rss_bytes && T.rss_bytes.length) rows.push(["sec", "Worker"], ["Worker RSS at frame", bytes(T.rss_bytes[Math.min(i, T.rss_bytes.length - 1)])]);
  $("readouts").innerHTML = rows.map(([k, v]) => k === "sec" ? `<div class="sec">${v}</div>` : `<div class="k">${k}</div><div class="v">${v}</div>`).join("");

  drawCharts(i);
  drawMinimap(i);
  renderEvents(i);
}

function renderValidation() {
  const v = (S.tel && S.tel.validation) || (S.episode && S.episode.meta && S.episode.meta.validation);
  const box = $("validation");
  if (!v || !v.length) { box.innerHTML = S.episode && S.episode.kind === "phase31" ? "Recorded Phase 3.1 episode: integrity verified against its manifest: " + (S.episode.meta.manifest_verified ? "yes" : "no") : "—"; return; }
  box.innerHTML = v.map((c) => `<div class="check"><span>${c.check} <span class="muted">${c.detail}</span></span><span><span class="mono">${JSON.stringify(c.value)}</span> <span class="p ${c.passed ? "ok" : "no"}">${c.passed ? "PASS" : "FAIL"}</span></span></div>`).join("")
    + `<div class="muted" style="margin-top:4px">Software-behaviour checks of the scripted scenario, not scientific validation.</div>`;
}

function visibleEvents() {
  const showContacts = $("ev-contacts").checked;
  return (S.tel.events || S.episode.events || []).filter((e) => e.type !== "plan" && (showContacts || e.type !== "contact"));
}
function renderEvents(i) {
  const box = $("events"), now = S.tel.tick[i];
  const events = visibleEvents();
  const key = S.episodeId + ":" + events.length + ":" + $("ev-contacts").checked;
  if (box.dataset.key !== key) {
    box.dataset.key = key;
    box.innerHTML = "";
    for (const e of events.slice(0, 1500)) {
      const div = document.createElement("div");
      div.className = `ev ${e.type}`;
      div.dataset.tick = e.tick;
      div.innerHTML = `<span class="t">${(e.tick * 1e-4).toFixed(3)}</span><span class="l"></span>`;
      div.querySelector(".l").textContent = e.label;
      div.onclick = () => seek(e.tick * 1e-4);
      box.appendChild(div);
    }
  }
  let current = null;
  for (const div of box.children) {
    const past = +div.dataset.tick <= now;
    div.classList.toggle("past", past);
    div.classList.remove("now");
    if (past) current = div;
  }
  if (current) {
    current.classList.add("now");
    if (S.playing) current.scrollIntoView({ block: "nearest" });
  }
}

// ---------------------------------------------------------------- charts
function prepCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  return ctx;
}
function lineChart(canvas, series, opts) {
  const ctx = prepCanvas(canvas), W = canvas.width, H = canvas.height, pad = { l: 40, r: 8, t: 8, b: 16 };
  const xs = S.tel.tick.map((t) => t * 1e-4), xmax = Math.max(plannedEnd(), 1e-3);
  let lo = opts.min, hi = opts.max;
  if (lo === undefined || hi === undefined) {
    const all = series.flatMap((s) => s.y.filter((v) => v !== null && Number.isFinite(v)));
    lo = lo ?? Math.min(0, ...all); hi = hi ?? Math.max(1e-6, ...all);
    if (hi - lo < 1e-6) hi = lo + 1;
  }
  const X = (x) => pad.l + (x / xmax) * (W - pad.l - pad.r), Y = (y) => H - pad.b - ((y - lo) / (hi - lo)) * (H - pad.t - pad.b);
  ctx.strokeStyle = "#24323a"; ctx.fillStyle = "#7f938f"; ctx.font = "10px Menlo, monospace"; ctx.lineWidth = 1;
  for (const f of [0, 0.5, 1]) {
    const y = lo + f * (hi - lo);
    ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(W - pad.r, Y(y)); ctx.stroke();
    ctx.fillText(y.toFixed(Math.abs(hi - lo) < 5 ? 2 : 0), 2, Y(y) + 3);
  }
  ctx.fillText(`${xmax.toFixed(1)} s`, W - pad.r - 34, H - 3);
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.beginPath();
    let started = false;
    for (let k = 0; k < xs.length; k++) {
      const v = s.y[k];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      if (!started) { ctx.moveTo(X(xs[k]), Y(v)); started = true; } else ctx.lineTo(X(xs[k]), Y(v));
    }
    ctx.stroke();
  }
  cursor(ctx, X(opts.cursor), pad.t, H - pad.b);
}
function cursor(ctx, x, y0, y1) {
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke(); ctx.setLineDash([]);
}
function drawCharts(i) {
  const T = S.tel, t = T.tick[i] * 1e-4;
  lineChart($("ch-speed"), [{ y: T.speed, color: "#6ddcbd" }], { cursor: t, min: 0 });
  const unwrapped = []; let prev = null, acc = 0;
  for (const h of T.heading) {
    if (h === null || h === undefined) { unwrapped.push(null); continue; }
    let d = deg(h);
    if (prev !== null) { let diff = d - prev; while (diff > 180) diff -= 360; while (diff < -180) diff += 360; acc += diff; } else acc = d;
    prev = d; unwrapped.push(acc);
  }
  lineChart($("ch-heading"), [{ y: unwrapped, color: "#a880f2" }], { cursor: t });
  lineChart($("ch-drive"), [{ y: T.drive.map((d) => (d ? d[0] : null)), color: "#549ef9" },
    { y: T.drive.map((d) => (d ? d[1] : null)), color: "#fa993f" }], { cursor: t, min: -1.1, max: 1.3 });
  // mode band
  const c = $("ch-mode"), ctx = prepCanvas(c), W = c.width, H = c.height, xmax = Math.max(plannedEnd(), 1e-3);
  for (let k = 0; k < T.tick.length - 1; k++) {
    const m = T.mode[k];
    ctx.fillStyle = m === null || m === undefined ? "#2a3a40" : MODE_COLORS[MODES[m]];
    const x0 = 40 + (T.tick[k] * 1e-4 / xmax) * (W - 48), x1 = 40 + (T.tick[k + 1] * 1e-4 / xmax) * (W - 48);
    ctx.fillRect(x0, 6, Math.max(1, x1 - x0 + 0.5), H - 12);
  }
  cursor(ctx, 40 + (t / xmax) * (W - 48), 0, H);
  if (S.episode.population) drawPopulation(t);
}
function drawPopulation(t) {
  const pop = S.episode.population, c = $("ch-pop"), ctx = prepCanvas(c), W = c.width, H = c.height;
  const names = Object.keys(pop.groups), bins = pop.bin_ticks, n = bins.length - 1, pad = 58;
  const rowH = (H - 14) / names.length, end = bins[n] * 1e-4;
  ctx.font = "10px Menlo, monospace";
  names.forEach((name, r) => {
    const counts = pop.groups[name], max = Math.max(1, ...counts);
    ctx.fillStyle = "#9fb3ae"; ctx.fillText(name, 2, 10 + r * rowH + rowH / 2);
    for (let b = 0; b < n; b++) {
      const v = counts[b];
      if (!v) { ctx.fillStyle = "#121b1f"; }
      else { const f = Math.log1p(v) / Math.log1p(max); ctx.fillStyle = `hsl(${170 - 120 * f}, 70%, ${18 + 45 * f}%)`; }
      const x0 = pad + (bins[b] * 1e-4 / end) * (W - pad - 6), x1 = pad + (bins[b + 1] * 1e-4 / end) * (W - pad - 6);
      ctx.fillRect(x0, 4 + r * rowH, x1 - x0 + 0.6, rowH - 1);
    }
  });
  cursor(ctx, pad + (t / end) * (W - pad - 6), 0, H);
  const rt = S.episode.runtime;
  if (rt) {
    const c2 = $("ch-runtime"), ctx2 = prepCanvas(c2), W2 = c2.width, H2 = c2.height, mx = Math.max(...rt.map((r) => r.window_s));
    const X = (tick) => 40 + (tick * 1e-4 / end) * (W2 - 48), Y = (v) => H2 - 14 - (v / mx) * (H2 - 22);
    ctx2.font = "10px Menlo, monospace"; ctx2.fillStyle = "#7f938f";
    ctx2.fillText(mx.toFixed(2), 2, 12); ctx2.fillText("0", 2, H2 - 14);
    for (const [key, color] of [["physics_s", "#fa993f"], ["brain_s", "#a880f2"]]) {
      ctx2.strokeStyle = color; ctx2.lineWidth = 1.3; ctx2.beginPath();
      rt.forEach((r, k) => { const x = X(r.end), y = Y(r[key]); if (k) ctx2.lineTo(x, y); else ctx2.moveTo(x, y); });
      ctx2.stroke();
    }
    ctx2.fillStyle = "#fa993f"; ctx2.fillText("physics", W2 - 110, 12); ctx2.fillStyle = "#a880f2"; ctx2.fillText("brain", W2 - 50, 12);
    cursor(ctx2, X(t * 1e4), 0, H2);
  }
}

// ---------------------------------------------------------------- maps
function mapFrame(canvas, bounds) {
  const W = canvas.width, H = canvas.height, m = 14;
  const sx = (W - 2 * m) / (bounds[2] - bounds[0]), sy = (H - 2 * m) / (bounds[3] - bounds[1]), s = Math.min(sx, sy);
  const ox = (W - s * (bounds[2] - bounds[0])) / 2, oy = (H - s * (bounds[3] - bounds[1])) / 2;
  return { s, X: (x) => ox + (x - bounds[0]) * s, Y: (y) => H - oy - (y - bounds[1]) * s,
    inv: (px, py) => [bounds[0] + (px - ox) / s, bounds[1] + (H - oy - py) / s] };
}
function drawObjects(ctx, f, objects) {
  for (const o of objects || []) {
    ctx.fillStyle = KIND_COLORS[o.kind] || "#888";
    ctx.globalAlpha = o.kind === "patch" ? 0.55 : 1;
    if (o.kind === "block") {
      ctx.save(); ctx.translate(f.X(o.x), f.Y(o.y)); ctx.rotate(-(o.yaw_deg || 0) * Math.PI / 180);
      ctx.fillRect(-o.size * f.s, -o.size * f.s, 2 * o.size * f.s, 2 * o.size * f.s); ctx.restore();
    } else { ctx.beginPath(); ctx.arc(f.X(o.x), f.Y(o.y), Math.max(2, o.size * f.s), 0, 2 * Math.PI); ctx.fill(); }
    ctx.globalAlpha = 1;
  }
}
function drawFly(ctx, f, x, y, h, color) {
  ctx.save(); ctx.translate(f.X(x), f.Y(y)); ctx.rotate(-h);
  ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(9, 0); ctx.lineTo(-6, 5); ctx.lineTo(-3, 0); ctx.lineTo(-6, -5); ctx.closePath(); ctx.fill();
  ctx.restore();
}
function episodeBounds() {
  const sc = S.episode.scenario;
  if (sc) { const [hx, hy] = sc.arena.half_size_mm; return [-hx, -hy, hx, hy]; }
  const xs = S.tel.pos.map((p) => p[0]), ys = S.tel.pos.map((p) => p[1]);
  const srcs = (S.episode.meta.sources || []);
  const allx = xs.concat(srcs.map((s) => s.x_mm)), ally = ys.concat(srcs.map((s) => s.y_mm));
  const cx = (Math.min(...allx) + Math.max(...allx)) / 2, cy = (Math.min(...ally) + Math.max(...ally)) / 2;
  const half = Math.max(Math.max(...allx) - Math.min(...allx), Math.max(...ally) - Math.min(...ally)) / 2 + 4;
  return [cx - half * 1.45, cy - half, cx + half * 1.45, cy + half];
}
function drawMinimap(i) {
  const c = $("minimap"), ctx = prepCanvas(c), T = S.tel;
  const bounds = episodeBounds(), f = mapFrame(c, bounds);
  ctx.fillStyle = "#121b20"; ctx.fillRect(f.X(bounds[0]), f.Y(bounds[3]), (bounds[2] - bounds[0]) * f.s, (bounds[3] - bounds[1]) * f.s);
  if (S.episode.scenario && S.episode.scenario.arena.walls) { ctx.strokeStyle = "#5b6f76"; ctx.lineWidth = 2; ctx.strokeRect(f.X(bounds[0]), f.Y(bounds[3]), (bounds[2] - bounds[0]) * f.s, (bounds[3] - bounds[1]) * f.s); }
  if (S.episode.scenario) drawObjects(ctx, f, S.episode.scenario.objects);
  for (const s of S.episode.meta.sources || []) {
    ctx.fillStyle = { sugar: "#f28a21", water: "#218af0", odor: "#9e66db" }[s.kind] || "#888"; ctx.globalAlpha = 0.5;
    ctx.beginPath(); ctx.arc(f.X(s.x_mm), f.Y(s.y_mm), s.radius_mm * f.s, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
  }
  ctx.lineWidth = 2;
  for (let k = 1; k <= i; k++) {
    const a = T.pos[k - 1], b = T.pos[k];
    if (!a || !b) continue;
    ctx.strokeStyle = T.mode[k] !== null && T.mode[k] !== undefined ? MODE_COLORS[MODES[T.mode[k]]] : "#6ddcbd";
    ctx.beginPath(); ctx.moveTo(f.X(a[0]), f.Y(a[1])); ctx.lineTo(f.X(b[0]), f.Y(b[1])); ctx.stroke();
  }
  ctx.globalAlpha = 0.25; ctx.strokeStyle = "#9fb3ae"; ctx.lineWidth = 1; ctx.beginPath();
  for (let k = i; k < T.pos.length; k++) { const p = T.pos[k]; if (p) { if (k === i) ctx.moveTo(f.X(p[0]), f.Y(p[1])); else ctx.lineTo(f.X(p[0]), f.Y(p[1])); } }
  ctx.stroke(); ctx.globalAlpha = 1;
  const p = T.pos[i];
  if (p) drawFly(ctx, f, p[0], p[1], T.heading[i] || 0, "#ffffff");
  ctx.fillStyle = "#7f938f"; ctx.font = "10px Menlo, monospace";
  ctx.fillText(`${(bounds[2] - bounds[0]).toFixed(0)} × ${(bounds[3] - bounds[1]).toFixed(0)} mm`, 6, c.height - 5);
  c._frame = f;
}

// ---------------------------------------------------------------- editor
function drawEditor() {
  const c = $("editor"), ctx = prepCanvas(c), cfg = S.config;
  if (!cfg) return;
  const [hx, hy] = cfg.arena.half_size_mm, f = mapFrame(c, [-hx, -hy, hx, hy]);
  ctx.fillStyle = `rgb(${cfg.arena.floor_rgb.map((v) => Math.round(v * 255)).join(",")})`;
  ctx.fillRect(f.X(-hx), f.Y(hy), 2 * hx * f.s, 2 * hy * f.s);
  ctx.strokeStyle = "rgba(255,255,255,0.06)"; ctx.lineWidth = 1;
  for (let g = Math.ceil(-hx); g <= hx; g += 2) { ctx.beginPath(); ctx.moveTo(f.X(g), f.Y(-hy)); ctx.lineTo(f.X(g), f.Y(hy)); ctx.stroke(); }
  for (let g = Math.ceil(-hy); g <= hy; g += 2) { ctx.beginPath(); ctx.moveTo(f.X(-hx), f.Y(g)); ctx.lineTo(f.X(hx), f.Y(g)); ctx.stroke(); }
  if (cfg.arena.walls) { ctx.strokeStyle = "#8aa0a6"; ctx.lineWidth = 3; ctx.strokeRect(f.X(-hx), f.Y(hy), 2 * hx * f.s, 2 * hy * f.s); }
  drawObjects(ctx, f, cfg.objects);
  ctx.font = "bold 11px -apple-system, sans-serif"; ctx.fillStyle = "#e8eee9";
  const targets = cfg.controller.targets || [];
  for (const o of cfg.objects) {
    const n = targets.indexOf(o.id);
    if (n >= 0) { ctx.fillStyle = "#fdd940"; ctx.fillText(`#${n + 1}`, f.X(o.x) + o.size * f.s + 3, f.Y(o.y) - 3); }
  }
  (cfg.controller.waypoints || []).forEach((w, n) => {
    ctx.strokeStyle = "#7fb2ff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(f.X(w[0]), f.Y(w[1]), 6, 0, 7); ctx.stroke();
    ctx.fillStyle = "#7fb2ff"; ctx.fillText(`W${n + 1}`, f.X(w[0]) + 8, f.Y(w[1]) + 4);
  });
  const st = cfg.start;
  ctx.strokeStyle = "rgba(255,255,255,.25)"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(f.X(st.x), f.Y(st.y), 2 * f.s, 0, 7); ctx.stroke(); ctx.setLineDash([]);
  drawFly(ctx, f, st.x, st.y, (st.heading_deg * Math.PI) / 180, "#6ddcbd");
  c._frame = f;
}
function editorPoint(e) {
  const c = $("editor"), r = c.getBoundingClientRect();
  return c._frame.inv((e.clientX - r.left) * (c.width / r.width), (e.clientY - r.top) * (c.height / r.height));
}
function markEdited() {
  S.edited = true;
  $("layout-hash").textContent = "edited layout";
  drawEditor();
}
function bindEditor() {
  const c = $("editor");
  document.querySelectorAll("#tools button").forEach((b) => (b.onclick = () => {
    S.tool = b.dataset.tool;
    document.querySelectorAll("#tools button").forEach((x) => x.classList.toggle("active", x === b));
  }));
  c.addEventListener("mousedown", (e) => {
    if (!S.config) return;
    const [x, y] = editorPoint(e), cfg = S.config, [hx, hy] = cfg.arena.half_size_mm;
    setError("");
    if (S.tool === "select") {
      if (Math.hypot(x - cfg.start.x, y - cfg.start.y) < 2.5) S.editorDrag = { shift: e.shiftKey };
      return;
    }
    if (S.tool === "remove") {
      let best = null, bestD = 1e9;
      for (const o of cfg.objects) { const d = Math.hypot(o.x - x, o.y - y) - o.size; if (d < bestD) { bestD = d; best = o; } }
      if (best && bestD < 1.5) {
        cfg.objects = cfg.objects.filter((o) => o !== best);
        cfg.controller.targets = (cfg.controller.targets || []).filter((t) => t !== best.id);
        markEdited();
      }
      return;
    }
    const kind = S.tool, d = KIND_DEFAULTS[kind], foot = kind === "block" ? d.size * 1.42 : d.size;
    if (Math.abs(x) + foot > hx || Math.abs(y) + foot > hy) return setError("Object must lie inside the arena.");
    if (COLLIDES.has(kind) && Math.hypot(x - cfg.start.x, y - cfg.start.y) < foot + 2) return setError("Too close to the fly's start position.");
    let n = 1; while (cfg.objects.some((o) => o.id === `${kind}-${n}`)) n++;
    const obj = { id: `${kind}-${n}`, kind, x: +x.toFixed(2), y: +y.toFixed(2), size: d.size, height: d.height, yaw_deg: 0, label: "" };
    cfg.objects.push(obj);
    if (cfg.controller.mode === "scripted-forage" && TARGET_KINDS.has(kind) && kind !== "patch") cfg.controller.targets = [...(cfg.controller.targets || []), obj.id];
    markEdited();
  });
  window.addEventListener("mousemove", (e) => {
    if (!S.editorDrag || !S.config) return;
    const [x, y] = editorPoint(e), cfg = S.config, [hx, hy] = cfg.arena.half_size_mm;
    if (e.shiftKey) cfg.start.heading_deg = Math.round(deg(Math.atan2(y - cfg.start.y, x - cfg.start.x)));
    else { cfg.start.x = +clamp(x, -hx + 2.6, hx - 2.6).toFixed(2); cfg.start.y = +clamp(y, -hy + 2.6, hy - 2.6).toFixed(2); }
    markEdited();
  });
  window.addEventListener("mouseup", () => { S.editorDrag = null; });
}

// ---------------------------------------------------------------- timeline
function seek(t) {
  if (!S.tel) return;
  S.t = clamp(t, 0, endTime());
  S.followLive = S.live && S.t >= endTime() - 1e-6;
  S.dirty = true;
}
function drawScrub(i) {
  const c = $("scrub");
  const r = c.getBoundingClientRect();
  if (c.width !== Math.round(r.width * 2)) { c.width = Math.round(r.width * 2); c.height = 92; }
  const ctx = prepCanvas(c), W = c.width, H = c.height, T = S.tel, total = Math.max(plannedEnd(), 1e-3);
  const X = (t) => 8 + (t / total) * (W - 16);
  ctx.fillStyle = "#18232a"; ctx.fillRect(X(0), 30, X(endTime()) - X(0), 30);
  for (let k = 0; k < T.tick.length - 1; k++) {
    const m = T.mode[k];
    if (m === null || m === undefined) continue;
    ctx.fillStyle = MODE_COLORS[MODES[m]];
    ctx.fillRect(X(T.tick[k] * 1e-4), 64, Math.max(1, X(T.tick[k + 1] * 1e-4) - X(T.tick[k] * 1e-4) + 0.5), 14);
  }
  ctx.fillStyle = "rgba(109,220,189,.35)"; ctx.fillRect(X(0), 30, X(S.t) - X(0), 30);
  for (const e of (T.events || S.episode.events || [])) {
    const color = EVENT_COLORS[e.type];
    if (!color || (e.type === "contact" && (e.edge !== "enter" || e.target === "wall"))) continue;
    ctx.fillStyle = color;
    const big = e.type === "interaction_start" || e.type === "fault";
    ctx.fillRect(X(e.tick * 1e-4) - (big ? 2 : 1), big ? 6 : 18, big ? 4 : 2, big ? 26 : 14);
  }
  ctx.fillStyle = "#ffffff"; ctx.fillRect(X(S.t) - 2, 2, 4, H - 4);
  ctx.fillStyle = "#9fb3ae"; ctx.font = "20px Menlo, monospace";
  ctx.fillText("events", 12, 24); ctx.fillText("mode", 12, 88);
}
function bindScrub() {
  const c = $("scrub");
  let down = false;
  const go = (e) => { const r = c.getBoundingClientRect(); const f = clamp((e.clientX - r.left - 4) / (r.width - 8), 0, 1); seek(f * Math.max(plannedEnd(), 1e-3)); };
  c.addEventListener("mousedown", (e) => { down = true; S.playing = false; go(e); });
  window.addEventListener("mousemove", (e) => { if (down) go(e); });
  window.addEventListener("mouseup", () => { down = false; });
  $("minimap").addEventListener("click", (e) => {
    const m = $("minimap"); if (!m._frame || !S.tel) return;
    const r = m.getBoundingClientRect();
    const [x, y] = m._frame.inv((e.clientX - r.left) * (m.width / r.width), (e.clientY - r.top) * (m.height / r.height));
    let best = 0, bestD = 1e9;
    S.tel.pos.forEach((p, k) => { if (p) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bestD) { bestD = d; best = k; } } });
    S.playing = false; seek(S.tel.tick[best] * 1e-4);
  });
}
function step(delta) {
  if (!S.tel) return;
  S.playing = false;
  const i = clamp(frameIndex() + delta, 0, S.tel.tick.length - 1);
  seek(S.tel.tick[i] * 1e-4);
}

// ---------------------------------------------------------------- export
async function exportVideo() {
  if (!S.episodeId) return;
  const status = $("export-status");
  try {
    const data = await api(`/api/episodes/${encodeURIComponent(S.episodeId)}/export`, { method: "POST",
      body: { camera: $("export-camera").value, fps: +$("export-fps").value, speed: S.speed >= 0.25 ? S.speed : 1 } });
    S.exportJob = data.job;
    status.textContent = "exporting… 0%";
    const timer = setInterval(async () => {
      const job = await api(`/api/jobs/${S.exportJob}`);
      if (job.status === "running") status.textContent = `exporting… ${(job.progress * 100).toFixed(0)}%`;
      else {
        clearInterval(timer);
        if (job.status === "done") status.innerHTML = `✓ <a href="/exports/${job.output}" target="_blank" title="${job.output}">open MP4</a> (${job.meta.video_frames} frames, ${job.meta.camera})`;
        else status.textContent = `export failed: ${job.error}`;
      }
    }, 500);
  } catch (e) { status.textContent = `export failed: ${e.message}`; }
}

async function pollSystem() {
  try {
    const s = await api("/api/system");
    $("sysinfo").textContent = `server ${bytes(s.server_rss_bytes)} · workers ${s.worker_rss_bytes.map(bytes).join(", ") || "none"} · free ${bytes(s.system_available_bytes)}`;
  } catch (e) { $("sysinfo").textContent = "server unreachable"; }
}

// ---------------------------------------------------------------- wiring
function bindControls() {
  $("btn-start").onclick = startRun;
  $("btn-reset").onclick = async () => {
    if (!S.scenario || S.scenario.mode === "recorded-c0") { resetCamera(); seek(0); return; }
    $("cfg-seed").value = S.scenario.seed; $("cfg-duration").value = S.scenario.duration_s;
    await fetchConfig(S.scenario.seed); S.edited = false; resetCamera(); seek(0); S.playing = false;
  };
  $("cfg-seed-rand").onclick = () => { $("cfg-seed").value = Math.floor(Math.random() * 100000); $("cfg-seed").dispatchEvent(new Event("change")); };
  $("cfg-seed").addEventListener("change", () => {
    const seed = parseInt($("cfg-seed").value, 10);
    if (S.scenario && !S.edited && Number.isInteger(seed) && seed >= 0) fetchConfig(seed);
  });
  $("btn-play").onclick = () => {
    if (!S.tel) return;
    if (!S.playing && S.t >= endTime() - 1e-6 && !S.live) S.t = 0;
    S.playing = !S.playing; if (S.playing) S.followLive = false;
  };
  $("btn-stop").onclick = () => { S.playing = false; seek(0); };
  $("btn-step-back").onclick = () => step(-1);
  $("btn-step-fwd").onclick = () => step(1);
  $("btn-replay").onclick = () => { if (!S.tel) return; S.followLive = false; seek(0); S.playing = true; };
  $("speed").onchange = () => { S.speed = parseFloat($("speed").value); };
  $("btn-pause-sim").onclick = () => simCommand(S.tel && S.tel.status === "paused" ? "resume" : "pause");
  $("btn-stop-sim").onclick = () => simCommand("stop");
  $("btn-export").onclick = exportVideo;
  $("btn-load").onclick = async () => {
    const path = $("load-path").value.trim();
    if (!path) return;
    try { const d = await api("/api/episodes/load", { method: "POST", body: { path } }); await refreshEpisodes(); await openEpisode(d.episode.id); setError(""); }
    catch (e) { setError(`Load failed: ${e.message}`); }
  };
  document.querySelectorAll("#camera-buttons button").forEach((b) => (b.onclick = () => setCamera(b.dataset.cam)));
  $("cam-reset").onclick = resetCamera;
  $("ev-contacts").onchange = () => { S.dirty = true; };
  ["ov-trajectory", "ov-contacts", "ov-all", "ov-mode"].forEach((id) => ($(id).onchange = () => { S.lastKey = ""; }));
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); $("btn-play").click(); }
    else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "r" || e.key === "R") resetCamera();
    else if ("12345".includes(e.key)) setCamera(["follow", "orbit", "top", "close", "cinematic"][+e.key - 1]);
  });
  window.addEventListener("resize", () => { S.lastKey = ""; });
}

bindViewport();
bindEditor();
bindScrub();
bindControls();
setCamera("follow");
init().catch((e) => { $("viewport-msg").textContent = "Failed to start: " + e.message; });
