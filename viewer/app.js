import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const $ = (id) => document.getElementById(id);
const IDEAS = ["a ceramic vase with a narrow neck", "a chess pawn", "a star-shaped cookie cutter",
  "a gear with twelve teeth", "a wine glass", "a table lamp shade"];
const MAX_PLATES = 320; // performance cap; thinner layers are subsampled for display only

// ---------- scene ----------
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1115);
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 20000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.8;
scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, 2, 1.5);
scene.add(sun);
const grid = new THREE.GridHelper(1, 20, 0x2b3240, 0x1d222b);
scene.add(grid);

const state = { id: null, man: null, res: null, plates: [], solid: null, ghost: null, group: new THREE.Group(),
  mode: "layers", explode: 1.6, build: 0, buildAnim: null, hovered: -1, selected: -1, layerSvgs: [] };
scene.add(state.group);

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

// ---------- slice SVG -> THREE.Shape (our SVGs hold only "M x y L x y ... Z" polygons) ----------
function parseLayer(svgText) {
  const shapes = [];
  for (const m of svgText.matchAll(/<path[^>]*\sd="([^"]+)"/g)) {
    const rings = [];
    for (const sub of m[1].split("M").map((s) => s.trim()).filter(Boolean)) {
      const nums = sub.replace(/[LZ]/g, " ").trim().split(/\s+/).map(Number);
      const pts = [];
      for (let i = 0; i + 1 < nums.length; i += 2) pts.push(new THREE.Vector2(nums[i], nums[i + 1]));
      if (pts.length >= 3) rings.push(pts);
    }
    if (!rings.length) continue;
    // one <path> per connected region: the largest ring is the outline, the rest are holes
    rings.sort((a, b) => Math.abs(THREE.ShapeUtils.area(b)) - Math.abs(THREE.ShapeUtils.area(a)));
    const shape = new THREE.Shape(rings[0]);
    for (const h of rings.slice(1)) shape.holes.push(new THREE.Path(h));
    shapes.push(shape);
  }
  return shapes;
}

function layerColor(t) {
  return new THREE.Color().setHSL(0.06 + 0.5 * t, 0.75, 0.58);
}

// ---------- loading a run ----------
async function loadRun(id) {
  setDevRun(id);
  const res = await (await fetch(`/runs/${id}/result.json`)).json();
  if (res.status === "failed") { log(`That run failed: ${res.error}`, "err"); return; }
  const man = await (await fetch(`/runs/${id}/slices/manifest.json`)).json();
  clearScene();
  Object.assign(state, { id, res, man, selected: -1, hovered: -1 });
  $("empty").style.display = "none";
  $("title").innerHTML = `<b>${esc(res.spec.object_phrase)}</b>${res.spec.bbox_mm.W.toFixed(0)} × ${res.spec.bbox_mm.D.toFixed(0)} × ${res.spec.bbox_mm.H.toFixed(0)} mm · ${man.layer_count} layers of ${man.layer_height_mm} mm<span class="badge ${res.status}">${res.status.replace("_", " ")}</span>`;
  document.querySelectorAll(".run").forEach((e) => e.classList.toggle("sel", e.dataset.id === id));
  renderPanels(res, man);

  const { W, D, H } = man.bbox_mm;
  const size = Math.max(W, D, H);
  grid.scale.setScalar(size * 2.2);
  controls.target.set(0, H * 0.75, 0);
  camera.position.set(size * 1.6, H * 1.3 + size * 0.5, size * 1.9);
  camera.near = size / 200; camera.far = size * 50; camera.updateProjectionMatrix();

  // solid + ghost
  const gltf = await new GLTFLoader().loadAsync(`/runs/${id}/mesh.glb`);
  const geo = [];
  gltf.scene.traverse((o) => { if (o.isMesh) geo.push(o.geometry); });
  state.solid = new THREE.Mesh(geo[0], new THREE.MeshStandardMaterial({ color: 0xff7a45, roughness: 0.55, metalness: 0.05 }));
  state.ghost = new THREE.Mesh(geo[0], new THREE.MeshBasicMaterial({ color: 0x8b93a1, wireframe: true, transparent: true, opacity: 0.06 }));
  state.group.add(state.solid, state.ghost);

  // plates
  const step = Math.max(1, Math.ceil(man.layers.length / MAX_PLATES));
  const shown = man.layers.filter((_, i) => i % step === 0);
  const texts = await Promise.all(shown.map((l) => fetch(`/runs/${id}/slices/${l.file}`).then((r) => r.text())));
  state.layerSvgs = texts;
  const thick = man.layer_height_mm * step * 0.82;
  state.half = thick / 2;
  const o = man.origin_mm || { xmin: -W / 2, ymax: D / 2, zmin: 0 };
  shown.forEach((l, i) => {
    const shapes = parseLayer(texts[i]);
    if (!shapes.length) return;
    const g = new THREE.ExtrudeGeometry(shapes, { depth: thick, bevelEnabled: false, curveSegments: 1 });
    g.rotateX(Math.PI / 2); // shape (x, y) -> world (x, z); extrusion goes down -y
    const mat = new THREE.MeshStandardMaterial({ color: layerColor(i / Math.max(1, shown.length - 1)), roughness: 0.6 });
    const p = new THREE.Mesh(g, mat);
    p.position.set(o.xmin, 0, -o.ymax);
    p.userData = { z: l.z_mm + o.zmin, i, layer: l, svgIndex: i, base: mat.color.clone() };
    state.plates.push(p);
    state.group.add(p);
  });
  $("build").max = state.plates.length;
  setBuild(state.plates.length);
  setMode(state.mode);
  selectPlate(Math.floor(state.plates.length * 0.5));
}

function clearScene() {
  for (const o of [...state.group.children]) {
    state.group.remove(o);
    o.geometry?.dispose?.();
    o.material?.dispose?.();
  }
  state.plates = []; state.solid = state.ghost = null;
}

// ---------- layout of plates ----------
function layoutPlates(now = performance.now()) {
  const e = state.mode === "layers" ? state.explode : 1;
  for (const p of state.plates) {
    const target = p.userData.z * e + state.half; // plate spans z*e ± half
    let y = target, vis = p.userData.i < state.build;
    if (state.buildAnim) {
      const f = state.buildAnim.k - p.userData.i; // 0..1 while this plate is falling
      vis = f > 0;
      const t = Math.min(1, Math.max(0, f));
      const drop = state.man.bbox_mm.H * 0.35 * (1 - t) * (1 - t);
      y = target + drop;
    }
    p.visible = vis && state.mode === "layers";
    p.position.y = y;
  }
  if (state.solid) state.solid.visible = state.mode === "solid";
  if (state.ghost) {
    state.ghost.visible = state.mode === "layers";
    state.ghost.scale.y = e; // the ghost stretches with the explode factor
  }
}

function setMode(m) {
  state.mode = m;
  $("mLayers").classList.toggle("on", m === "layers");
  $("mSolid").classList.toggle("on", m === "solid");
}
function setBuild(k) { state.build = k; $("build").value = k; }

$("mLayers").onclick = () => setMode("layers");
$("mSolid").onclick = () => setMode("solid");
$("explode").oninput = (e) => { state.explode = +e.target.value; };
$("build").oninput = (e) => { state.buildAnim = null; setBuild(+e.target.value); selectPlate(Math.max(0, +e.target.value - 1)); };
$("play").onclick = () => {
  setMode("layers");
  state.buildAnim = { k: 0, t0: performance.now(), dur: Math.min(9000, 2500 + state.plates.length * 25) };
};

// ---------- picking ----------
const ray = new THREE.Raycaster();
const mouse = new THREE.Vector2();
canvas.addEventListener("pointermove", (ev) => {
  const r = canvas.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObjects(state.plates.filter((p) => p.visible), false)[0];
  if (hit) selectPlate(hit.object.userData.i);
});
canvas.addEventListener("pointerdown", () => { controls.autoRotate = false; });

function selectPlate(i) {
  if (i === state.selected || !state.plates[i]) return;
  const prev = state.plates[state.selected];
  if (prev) prev.material.emissive.setHex(0x000000);
  state.selected = i;
  const p = state.plates[i];
  p.material.emissive.setHex(0x553311);
  const l = p.userData.layer;
  $("layersvg").innerHTML = state.layerSvgs[p.userData.svgIndex].replace(/width="[^"]*mm" height="[^"]*mm"/, "");
  $("layerinfo").textContent = `Layer ${l.index + 1} of ${state.man.layer_count} · z = ${l.z_mm.toFixed(2)} mm · ` +
    `${(l.area_mm2 / 100).toFixed(1)} cm² · ${l.regions} region${l.regions === 1 ? "" : "s"} · ` +
    `${state.man.bbox_mm.W.toFixed(1)} × ${state.man.bbox_mm.D.toFixed(1)} mm frame`;
}

// ---------- panels ----------
function renderPanels(res, man) {
  const figs = [];
  const assets = res.assets_from || res.id; // an edit run points at its parent's pictures
  if (res.reference_image) figs.push(`<figure><img src="/runs/${assets}/${res.reference_image}" alt="your photo"><figcaption>your photo</figcaption></figure>`);
  for (const [v, rel] of Object.entries(res.generated_views || {}))
    figs.push(`<figure><img src="/runs/${assets}/${rel}" alt="generated ${v} view"><figcaption>${v} view generated from your photo</figcaption></figure>`);
  figs.push(...Object.entries(res.views).map(([v, info]) =>
    `<figure><img src="/runs/${res.id}/${info.png}" alt="${v} view"><figcaption>${v} view (${info.face ? `your edit, ${info.face} face, ` : info.from_image ? "traced from a picture, " : ""}used for the shape)</figcaption></figure>`));
  if (res.reference) figs.push(`<figure><img src="/runs/${res.id}/${res.reference}" alt="reference"><figcaption>${res.reference_image ? "Espresso's labelled drawing of your photo" : "reference picture"}</figcaption></figure>`);
  $("pics").innerHTML = figs.join("");
  $("editBtn").hidden = false;
  $("dl").innerHTML = [
    [`/runs/${res.id}/mesh.stl`, "STL (print)"], [`/runs/${res.id}/mesh.glb`, "GLB (3D)"],
    [`/api/runs/${res.id}/slices.zip`, "Slices ZIP"], [`/runs/${res.id}/report.md`, "Report"],
  ].map(([h, t]) => `<a href="${h}" download>${t}</a>`).join("");
  const notes = [...(res.notes || []), ...(res.best_effort || [])];
  $("meta").innerHTML = notes.length ? `<h2>Notes</h2><ul class="notes">${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : "";
}

// ---------- generate + progress ----------
function log(text, cls = "") {
  const li = document.createElement("li");
  li.textContent = text;
  li.className = cls;
  $("log").querySelectorAll("li").forEach((e) => e.classList.remove("last"));
  if (!cls) li.classList.add("last");
  $("log").prepend(li);
}

// ---------- reference photo ----------
// Resized in the browser (long side 1600 px, JPEG on white) so a 12 MP phone photo uploads
// fast and always lands under Espresso's 5 MB limit; the server checks it again.
const PHOTO_HINT = $("photoHint").innerHTML;
state.image = null;

async function setPhoto(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { log("That file is not a picture.", "err"); return; }
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const k = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
    const c = document.createElement("canvas");
    c.width = Math.round(bmp.width * k);
    c.height = Math.round(bmp.height * k);
    const g = c.getContext("2d");
    g.fillStyle = "#fff"; // a transparent product shot becomes white, not black
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(bmp, 0, 0, c.width, c.height);
    state.image = c.toDataURL("image/jpeg", 0.9);
  } catch {
    log("That picture could not be read; try a PNG, JPEG or WebP.", "err");
    return;
  }
  $("photoPrev").src = state.image;
  $("photoPrev").hidden = $("photoClear").hidden = false;
  $("photoHint").innerHTML = `<b>${esc(file.name || "pasted photo")}</b>: the solid copies this object. Words are optional now.`;
}

function clearPhoto() {
  state.image = null;
  $("photo").value = "";
  $("photoPrev").hidden = $("photoClear").hidden = true;
  $("photoHint").innerHTML = PHOTO_HINT;
}

$("photo").onchange = (e) => setPhoto(e.target.files[0]);
$("photoClear").onclick = (e) => { e.preventDefault(); clearPhoto(); };
$("photoBox").addEventListener("dragover", (e) => { e.preventDefault(); $("photoBox").classList.add("drag"); });
$("photoBox").addEventListener("dragleave", () => $("photoBox").classList.remove("drag"));
$("photoBox").addEventListener("drop", (e) => {
  e.preventDefault();
  $("photoBox").classList.remove("drag");
  setPhoto(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) { e.preventDefault(); setPhoto(f); }
});

async function generate() {
  const description = $("desc").value.trim();
  if (!description && !state.image) return;
  $("go").disabled = true;
  $("log").innerHTML = "";
  log(state.image ? (description ? `“${description}” + your photo` : "your photo") : `“${description}”`);
  const body = { description };
  if (state.image) body.image = state.image;
  if (+$("height").value) body.height_mm = +$("height").value;
  if (+$("layerh").value) body.layer_mm = +$("layerh").value;
  try {
    const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(await r.text());
    const { id } = await r.json();
    await follow(id);
  } catch (e) {
    log(String(e), "err");
  } finally {
    $("go").disabled = false;
  }
}

async function follow(id, { reference = true } = {}) {
  setDevRun(id);
  let seen = 0, loaded = false, waits = 0;
  for (;;) {
    if (loaded && ++waits > 180) return; // the reference picture never came; stop polling
    await new Promise((r) => setTimeout(r, 900));
    const s = await (await fetch(`/api/runs/${id}/status`)).json();
    const ev = s.events || [];
    for (; seen < ev.length; seen++) {
      const e = ev[seen];
      log(e.message, e.stage === "error" ? "err" : e.stage === "needs_input" ? "q" : "");
    }
    if (s.stage === "needs_input") { log("Add that detail to the description and generate again.", "q"); return; }
    if (s.stage === "error") return;
    if (s.done && !loaded) {
      loaded = true;
      await refreshRuns();
      await loadRun(id);
      $("play").click();
      if (s.reference || !reference) return;
    } else if (s.done && s.reference) {
      renderPanels(await (await fetch(`/runs/${id}/result.json`)).json(), state.man);
      await refreshRuns();
      return;
    }
  }
}

const hasModel = (r) => r.status === "ok" || r.status === "best_effort";

async function refreshRuns() {
  const runs = await (await fetch("/api/runs")).json();
  // dev mode also lists failed and running runs, so their F13 calls can be inspected
  $("runs").innerHTML = runs.filter((r) => state.dev || hasModel(r)).map((r) =>
    `<div class="run${r.id === state.id || r.id === state.devRun ? " sel" : ""}" data-id="${r.id}" data-model="${hasModel(r) ? 1 : 0}">` +
    (r.thumb ? `<img src="/runs/${r.id}/${r.thumb}" alt="">` : `<img alt="" src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='4' height='3'/%3E">`) +
    `<div>${state.dev ? `<span class="st ${r.status}">${esc(r.status || "")}</span> ` : ""}${esc(r.description || r.id)}</div></div>`).join("");
  document.querySelectorAll(".run").forEach((e) => {
    e.onclick = () => (e.dataset.model === "1" ? loadRun(e.dataset.id) : setDevRun(e.dataset.id));
  });
  return runs;
}

// ---------- dev mode: every F13 call and its output ----------
state.dev = new URLSearchParams(location.search).has("dev") || localStorage.getItem("dotmesh.dev") === "1";
state.devRun = null;
state.devSig = "";
state.devOpen = new Set();

function setDev(on) {
  state.dev = on;
  localStorage.setItem("dotmesh.dev", on ? "1" : "0");
  document.body.classList.toggle("dev", on);
  $("devmode").checked = on;
  refreshRuns();
  devRefresh(true);
}
$("devmode").onchange = (e) => setDev(e.target.checked);

function setDevRun(id) {
  if (state.devRun === id) return;
  state.devRun = id;
  state.devSig = "";
  state.devOpen.clear();
  document.querySelectorAll(".run").forEach((e) => e.classList.toggle("sel", e.dataset.id === id));
  devRefresh(true);
}

async function devRefresh(force = false) {
  if (!state.dev || !state.devRun) return;
  const id = state.devRun;
  let data;
  try {
    data = await (await fetch(`/api/runs/${id}/calls`)).json();
  } catch { return; }
  if (id !== state.devRun) return;
  const sig = JSON.stringify(data);
  if (!force && sig === state.devSig) return;
  state.devSig = sig;
  state.devData = data;
  renderDev(data);
}
setInterval(() => {
  const d = state.devData;
  const settled = d && d.run === state.devRun && d.done &&
    !d.calls.some((c) => c.state === "queued" || c.state === "in flight");
  if (!settled) devRefresh(); // keep polling while a call (e.g. the reference picture) is still out
}, 1500);

const fmtS = (s) => (s == null ? "–" : `${(+s).toFixed(1)} s`);

function curlFor(c) {
  const body = c.request || { model: "espresso", messages: [{ role: "user", content: c.prompt }], labels: false, photo: false };
  const json = JSON.stringify(body).replace(/'/g, "'\\''");
  return `curl -sS "$ESPRESSO_BASE_URL/chat/completions" \\\n  -H "Authorization: Bearer $ESPRESSO_API_KEY" \\\n  -H 'Content-Type: application/json' \\\n  -d '${json}' \\\n  | jq -r '.choices[0].message.content' > out.svg`;
}

function renderDev(data) {
  const run = data.run;
  const calls = data.calls || [];
  const done = calls.filter((c) => c.state === "done").length;
  const errs = calls.filter((c) => c.state === "error").length;
  const live = calls.filter((c) => c.state === "queued" || c.state === "in flight").length;
  const spec = data.spec;
  $("devhead").innerHTML =
    `<div><b>${esc(run)}</b></div>` +
    (spec ? `<div>spec: ${esc(spec.symmetry)} · “${esc(spec.object_phrase)}” · views ${esc((spec.views || []).join(", "))}</div>` : "") +
    `<div>${calls.length} call${calls.length === 1 ? "" : "s"}: ${done} ok, ${errs} failed, ${live} in progress · run: ${esc(data.status || data.stage || "")}${data.done ? "" : " (live)"}</div>` +
    (data.error ? `<div class="err">${esc(data.error)}</div>` : "") +
    (!calls.length ? `<div>No F13 calls in this run${data.message ? `: stopped at “${esc(data.message)}”` : ""}.</div>` : "");

  $("devlist").innerHTML = calls.map((c, n) => {
    const t0 = data.t0 || c.started || 0;
    const start = c.started ? c.started - t0 : 0;
    const ev = c.evaluation;
    const acc = c.accepted;
    const cls = ["call", acc ? "acc" : "", c.state === "error" ? "error" : "", c.state === "queued" || c.state === "in flight" ? "inflight" : ""].join(" ");
    const statusPill = c.state === "done" ? `<span class="pill ok">${c.status}</span>`
      : c.state === "cancelled" ? `<span class="pill" title="${esc(c.error?.message || "")}">cancelled</span>`
      : c.state === "error" ? `<span class="pill bad">${esc(c.status)}${c.error?.code ? " " + esc(c.error.code) : ""}</span>`
      : `<span class="pill warn">${esc(c.state)}</span>`;
    const src = c.source === "local-cache" ? `<span class="pill">local cache</span>`
      : c.source === "espresso" && c.secs != null && c.secs < 3 ? `<span class="pill warn" title="Fresh drawings take 10 s or more">${fmtS(c.secs)}: probably Espresso's own cache</span>`
      : "";
    const timing = `+${start.toFixed(1)} s · ${["done", "error", "cancelled"].includes(c.state) ? fmtS(c.secs) : "running…"}` +
      (c.queued_secs ? ` (queued ${fmtS(c.queued_secs)})` : "");
    const head = `<div class="callhead"><span class="n">#${n + 1}</span><b>${esc(c.tag || "call")}</b>${statusPill}<span>${timing}</span>${src}` +
      (acc ? `<span class="pill ok">used for the ${esc(acc.view)} view${acc.best_effort ? " (best effort)" : ""}</span>` : "") +
      (ev && !acc ? `<span class="pill ${ev.passed ? "warn" : "bad"}">${ev.passed ? "passed, not used" : "rejected"}</span>` : "") +
      `</div>`;
    const prompt = `<pre>${esc(c.prompt || "")}</pre>`;
    const f = c.files || {};
    const thumbs = [
      f.svg ? `<a href="/runs/${run}/${f.svg}" target="_blank"><img src="/runs/${run}/${f.svg}" alt="output"></a><span>output SVG${c.svg_bytes ? ` · ${(c.svg_bytes / 1024).toFixed(1)} KB` : ""}</span>` : "",
      f.photo ? `<a href="/runs/${run}/${f.photo}" target="_blank"><img src="/runs/${run}/${f.photo}" alt="photo"></a><span>photo</span>` : "",
      ev?.mask ? `<a class="mask" href="/runs/${run}/${ev.mask}" target="_blank"><img src="/runs/${run}/${ev.mask}" alt="mask"></a><span>silhouette mask</span>` : "",
    ].join("");
    const gates = ev?.gates ? `<div class="gates">${Object.entries(ev.gates).map(([k, g]) => {
      const detail = Object.entries(g).filter(([kk]) => kk !== "pass").map(([kk, v]) => `${kk}=${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ");
      return `<span class="gate ${g.pass ? "p" : "f"}" title="${esc(detail)}">${esc(k)}</span>`;
    }).join("")}</div>` : "";
    const verdict = ev?.verdict ? `<div class="kv">Gemini check: <b>${ev.verdict.passed ? "pass" : "reject"}</b> · shows ${esc(ev.verdict.view_shown || "?")} · ${esc(ev.verdict.reason || "")}</div>` : "";
    const parts = ev?.parts?.length || ev?.dropped?.length ? `<div class="kv">parts kept: <b>${esc((ev.parts || []).join(", ") || "–")}</b> · dropped: <b>${esc((ev.dropped || []).join(", ") || "–")}</b></div>` : "";
    const meta = c.response_id ? `<div class="kv">response <b>${esc(c.response_id)}</b> · finish ${esc(c.finish_reason || "?")} · cache key ${esc(c.key || "")}</div>` : "";
    const retries = c.retries?.length ? `<div class="kv">retries: ${c.retries.map((r) => `${esc(r.status)} ${esc(r.code || "")}, waited ${r.wait_secs} s`).join(" · ")}</div>` : "";
    const error = c.error ? `<pre>${esc(JSON.stringify(c.error, null, 1))}</pre>` : "";
    const links = `<div class="links">` +
      (f.svg ? `<a href="/runs/${run}/${f.svg}" target="_blank">raw SVG</a>` : "") +
      (f.response ? `<a href="/runs/${run}/${f.response}" target="_blank">response JSON</a>` : "") +
      `<button data-copy="prompt" data-i="${n}">copy prompt</button><button data-copy="curl" data-i="${n}">copy curl</button></div>`;
    const req = c.request ? `<details data-id="${c.id}"${state.devOpen.has(c.id) ? " open" : ""}><summary>request body</summary><pre>${esc(JSON.stringify(c.request, null, 1))}</pre></details>` : "";
    const unchecked = !ev && c.state === "done" && c.tag && !c.tag.startsWith("reference")
      ? `<div class="kv">Not checked: another wording for this view was accepted first.</div>`
      : c.tag?.startsWith("reference") ? `<div class="kv">Shown in the viewer only; never used for the shape.</div>` : "";
    const out = thumbs || gates ? `<div class="callout"><div class="thumbs">${thumbs}</div><div>${gates}${verdict}${unchecked}${parts}${meta}${retries}</div></div>` : `${unchecked}${meta}${retries}`;
    return `<article class="${cls}">${head}${prompt}${out}${error}${req}${links}</article>`;
  }).join("");
}

$("devlist").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-copy]");
  if (!b) return;
  const c = state.devData.calls[+b.dataset.i];
  await navigator.clipboard.writeText(b.dataset.copy === "curl" ? curlFor(c) : c.prompt || "");
  const t = b.textContent; b.textContent = "copied"; setTimeout(() => { b.textContent = t; }, 900);
});
$("devlist").addEventListener("toggle", (e) => {
  const d = e.target.closest("details[data-id]");
  if (d) (d.open ? state.devOpen.add(d.dataset.id) : state.devOpen.delete(d.dataset.id));
}, true);

function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

$("go").onclick = generate;
$("desc").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate(); });
$("ideas").innerHTML = IDEAS.map((i) => `<span class="chip">${i}</span>`).join("");
$("ideas").querySelectorAll(".chip").forEach((c) => { c.onclick = () => { $("desc").value = c.textContent; }; });


// ---------- view editor: the view cube, the drawings on its faces, their parts ----------
// Faces in BoxGeometry material order (+x, -x, +y, -y, +z, -z). The cube's front (+z) faces
// the viewer, so each face shows its drawing as seen from outside: the right face's image
// right is the back, the top face's image up is the back, as in the pipeline's frames.
const FACES = ["right", "left", "top", "bottom", "front", "back"];
const FACE_VIEW = { front: "front", back: "front", right: "side", left: "side", top: "top", bottom: "top" };
const OPP = { front: "back", back: "front", right: "left", left: "right", top: "bottom", bottom: "top" };
const ed = { run: null, drawings: [], faces: {}, selFace: "front", sel: null, imgCache: new Map(), need: [], brush: null };
// Paint colours: parts painted one colour are one object, in every drawing and every face.
const PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#9a6324"];
const SHAPES_SEL = "path, rect, circle, ellipse, polygon, polyline";
function paint(root, colors) {
  for (const [id, c] of colors) root.querySelector(`g[id="${CSS.escape(id)}"]`)?.querySelectorAll(SHAPES_SEL)
    .forEach((el) => { el.setAttribute("fill", c); el.style.fill = c; });
}

const cubeCanvas = $("cube");
const cubeRenderer = new THREE.WebGLRenderer({ canvas: cubeCanvas, antialias: true, alpha: true });
cubeRenderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const cubeScene = new THREE.Scene();
const cubeCam = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
cubeCam.position.set(2.75, 2.25, 3.55);
const cubeControls = new OrbitControls(cubeCam, cubeCanvas);
cubeControls.enableZoom = false; cubeControls.enablePan = false; cubeControls.enableDamping = true;
const cube = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.4, 1.4), FACES.map(() => new THREE.MeshBasicMaterial()));
cubeScene.add(cube);
cubeScene.add(new THREE.LineSegments(new THREE.EdgesGeometry(cube.geometry), new THREE.LineBasicMaterial({ color: 0x8b93a1 })));

// where the camera goes to show a face: straight at it, a little from above and the side
const FACE_DIR = { front: [0.55, 0.5, 1], back: [-0.55, 0.5, -1], right: [1, 0.5, -0.55], left: [-1, 0.5, 0.55],
                   top: [0.35, 1, 0.75], bottom: [0.35, -1, 0.75] };
let cubeAim = null;
const CUBE_DIST = cubeCam.position.length();
function aimCube(face) {
  cubeAim = new THREE.Vector3(...FACE_DIR[face]).normalize().multiplyScalar(CUBE_DIST);
}

function sizeCube() {
  const w = cubeCanvas.clientWidth || 300;
  cubeRenderer.setSize(w, w, false);
  cubeCam.aspect = 1; cubeCam.updateProjectionMatrix();
}

// Drawings are F13 output shown inline: keep only drawing elements, no scripts or handlers.
function sanitize(svgText) {
  const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
  const root = doc.documentElement;
  if (root.nodeName !== "svg" || doc.querySelector("parsererror")) throw new Error("not an SVG");
  root.querySelectorAll("script, foreignObject, iframe, object, embed, image, use").forEach((e) => e.remove());
  for (const el of [root, ...root.querySelectorAll("*")])
    for (const a of [...el.attributes]) if (/^on/i.test(a.name) || /javascript:/i.test(a.value)) el.removeAttribute(a.name);
  return root;
}

function partsOf(root) {
  return [...root.querySelectorAll('g[id^="component"]')].map((g) => {
    const w = document.createTreeWalker(g, NodeFilter.SHOW_COMMENT);
    const c = w.nextNode();
    return { id: g.id, name: (c && c.nodeValue.trim()) || g.id };
  });
}

// the drawing as it will be built: removed parts taken out, sized for an <img>
function cleanedSvg(d) {
  const root = sanitize(d.text);
  for (const id of d.drop) root.querySelector(`g[id="${CSS.escape(id)}"]`)?.remove();
  paint(root, d.colors);
  const vb = (root.getAttribute("viewBox") || "0 0 1024 1024").split(/[ ,]+/).map(Number);
  root.setAttribute("width", vb[2]); root.setAttribute("height", vb[3]);
  return new XMLSerializer().serializeToString(root);
}

function drawingImage(d) {
  const key = d.src + "|" + d.rev + "|" + [...d.drop].sort().join(",") + "|" + [...d.colors].sort().join(",");
  if (!ed.imgCache.has(key)) {
    ed.imgCache.set(key, new Promise((ok, bad) => {
      const img = new Image();
      img.onload = () => ok(img);
      img.onerror = bad;
      img.src = URL.createObjectURL(new Blob([cleanedSvg(d)], { type: "image/svg+xml" }));
    }));
  }
  return ed.imgCache.get(key);
}

async function faceTexture(face) {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const g = c.getContext("2d");
  const d = ed.drawings.find((x) => x.src === ed.faces[face]);
  g.fillStyle = d ? "#ffffff" : "#1d222b";
  g.fillRect(0, 0, 512, 512);
  if (d) {
    try {
      const img = await drawingImage(d);
      const k = Math.min(440 / img.width, 400 / img.height);
      g.drawImage(img, (512 - img.width * k) / 2, 76 + (400 - img.height * k) / 2, img.width * k, img.height * k);
    } catch { /* a broken drawing leaves the face white */ }
  }
  g.font = "600 40px system-ui, sans-serif";
  g.fillStyle = d ? "#5a6272" : "#8b93a1";
  g.fillText(face.toUpperCase(), 24, 56);
  if (!d) {
    g.font = "28px system-ui, sans-serif";
    g.fillText(ed.need.includes(face) || ed.need.includes(OPP[face]) ? "needs a drawing" : "empty", 24, 280);
  }
  if (face === ed.selFace) {
    g.strokeStyle = "#ff7a45"; g.lineWidth = 22; g.strokeRect(11, 11, 490, 490);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

async function refreshCube() {
  const tex = await Promise.all(FACES.map(faceTexture));
  tex.forEach((t, i) => { cube.material[i].map?.dispose(); cube.material[i].map = t; cube.material[i].needsUpdate = true; });
}

function requiredFaces(sym, appendage) {
  // one face of each pair is needed; listed as the usual face of the pair
  return { axisymmetric: ["front"], prismatic: ["top"], mirror: appendage ? ["front", "top"] : ["front", "right", "top"],
           free: ["front", "right", "top"] }[sym] || [];
}

async function openEditor() {
  if (!state.id) return;
  document.body.classList.add("editing");
  edMsg("loading the drawings…");
  const data = await (await fetch(`/api/runs/${state.id}/drawings`)).json();
  const texts = await Promise.all(data.drawings.map((d) => fetch(d.url).then((r) => r.text())));
  ed.run = state.id;
  ed.drawings = data.drawings.map((d, i) => ({ ...d, text: texts[i], original: texts[i], drop: new Set(d.drop),
    colors: new Map(Object.entries(d.colors || {})), rev: 0, edited: false }));
  ed.faces = { ...data.faces };
  ed.need = requiredFaces(data.symmetry, data.appendage);
  ed.symmetry = data.symmetry;
  ed.selFace = "front";
  ed.sel = ed.faces.front || ed.drawings[0]?.src || null;
  ed.pictures = data.pictures;
  ed.hiddenPics = new Set(JSON.parse(localStorage.getItem(`dotmesh.hidden.${ed.run}`) || "[]"));
  renderPics();
  sizeCube();
  edMsg(`${data.symmetry}${data.appendage ? ` with a ${esc(data.appendage)}` : ""}: needs ${ed.need.map((f) => `${f}/${OPP[f]}`).join(", ")}`);
  renderEditor();
}

function renderPics() {
  const shown = ed.pictures.filter((p) => !ed.hiddenPics.has(p.url));
  $("edpics").innerHTML = shown.map((p) => `<figure><button class="px" data-hide="${esc(p.url)}" title="Remove this reference picture">×</button>` +
    `<img src="${p.url}" alt=""><figcaption>${esc(p.label)}</figcaption></figure>`).join("") +
    (ed.hiddenPics.size ? `<button class="ghost showpics" data-show="1">Show ${ed.hiddenPics.size} removed picture${ed.hiddenPics.size > 1 ? "s" : ""}</button>` : "");
}

$("edpics").onclick = (e) => {
  const hide = e.target.closest("[data-hide]")?.dataset.hide;
  if (hide) ed.hiddenPics.add(hide);
  else if (e.target.closest("[data-show]")) ed.hiddenPics.clear();
  else return;
  localStorage.setItem(`dotmesh.hidden.${ed.run}`, JSON.stringify([...ed.hiddenPics]));
  renderPics();
};

function edMsg(t, err = false) { $("edmsg").innerHTML = t; $("edmsg").className = err ? "err" : ""; }

function renderEditor() {
  $("facebar").innerHTML = ["front", "right", "top", "back", "left", "bottom"].map((f) =>
    `<button class="ghost${ed.faces[f] ? " has" : ""}${f === ed.selFace ? " on" : ""}${ed.need.includes(f) ? " req" : ""}" data-face="${f}">${f}` +
    (ed.faces[f] ? `<span class="fx" data-clear="${f}" title="Remove the drawing from the ${f} face">×</span>` : "") + `</button>`).join("");
  const d = ed.drawings.find((x) => x.src === ed.faces[ed.selFace]);
  $("faceinfo").innerHTML = `<div><b>${ed.selFace}</b> face → the ${FACE_VIEW[ed.selFace]} view` +
    (["back", "left", "bottom"].includes(ed.selFace) ? ` (mirrored onto it)` : "") + `</div>` +
    `<div>${d ? `Drawing: <b>${esc(d.label)}</b>${d.edited ? " (source edited)" : ""}` : "No drawing on this face."}</div>` +
    `<div class="links">${d ? `<button data-act="clear">Clear this face</button><button data-act="all">Copy to every face</button>` : ""}` +
    (Object.keys(ed.faces).length ? `<button data-act="clearall">Clear all faces</button>` : "") +
    (ed.faces[OPP[ed.selFace]] && ed.faces[OPP[ed.selFace]] !== ed.faces[ed.selFace]
      ? `<button data-act="copyopp">Copy the ${OPP[ed.selFace]} face's drawing here</button>` : "") + `</div>` +
    `<div class="gen"><input id="genNote" placeholder="optional note for Gemini, e.g. show all three legs" value="${esc(ed.note || "")}">` +
    `<button data-act="gen"${ed.genBusy ? " disabled" : ""}>${ed.genBusy ? `Generating the ${esc(ed.genBusy)} face…` : `Generate the ${ed.selFace} face with Gemini`}</button></div>` +
    `<div style="margin-top:8px">Drag the cube to turn it; click a face to pick it, right-click a face to empty it. Back, left and bottom are mirrored onto front, right and top. ` +
    `A face and its opposite can both have a drawing: the solid keeps only what both show. The same drawing can sit on any number of faces.</div>`;
  $("selFaceName").textContent = ed.selFace;
  $("drawings").innerHTML = ed.drawings.map((x) => {
    const on = Object.entries(ed.faces).filter(([, s]) => s === x.src).map(([f]) => f);
    return `<div class="dcard${x.src === ed.sel ? " sel" : ""}" data-src="${esc(x.src)}"><img src="${x.url}" alt="">` +
      `<div>${esc(x.label)}${x.edited ? " · edited" : ""}${x.drop.size ? ` · ${x.drop.size} part${x.drop.size > 1 ? "s" : ""} off` : ""}</div>` +
      (on.length ? `<div class="on">on: ${on.map((f) => `<span class="chipx">${f}<span class="fx" data-unface="${f}" title="Take it off the ${f} face">×</span></span>`).join(" ")}</div>` : "") + `</div>`;
  }).join("");
  renderParts();
  refreshCube();
}

function renderParts() {
  const d = ed.drawings.find((x) => x.src === ed.sel);
  $("partsTitle").textContent = d ? d.label : "–";
  if (!d) { $("partsvg").innerHTML = ""; $("partlist").innerHTML = ""; return; }
  let root;
  try { root = sanitize(d.text); } catch { $("partsvg").textContent = "This SVG does not parse."; return; }
  const parts = partsOf(root);
  for (const p of parts) root.querySelector(`g[id="${CSS.escape(p.id)}"]`).classList.toggle("off", d.drop.has(p.id));
  paint(root, d.colors);
  root.removeAttribute("width"); root.removeAttribute("height");
  $("partsvg").replaceChildren(root);
  const byRule = new Set(d.parts.filter((p) => p.dropped).map((p) => p.id));
  $("partlist").innerHTML = parts.length ? parts.map((p) =>
    `<li data-id="${esc(p.id)}" class="${d.drop.has(p.id) ? "off" : ""}"><input type="checkbox"${d.drop.has(p.id) ? "" : " checked"}>` +
    `${d.colors.has(p.id) ? `<i style="background:${d.colors.get(p.id)}"></i>` : `<i class="none"></i>`}` +
    `<span>${esc(p.name)}</span><small>${byRule.has(p.id) ? "dropped by name · " : ""}${esc(p.id)}</small></li>`).join("")
    : `<li>No named parts in this drawing: edit the source to remove shapes.</li>`;
  renderPaint(parts);
  if (!$("srcbox").open || $("svgsrc").dataset.src !== d.src) { $("svgsrc").value = d.text; $("svgsrc").dataset.src = d.src; }
}

function renderPaint() {
  $("paintbar").innerHTML = `<button class="ghost${ed.brush === null ? " on" : ""}" data-brush="">Remove / keep</button>` +
    PALETTE.map((c) => `<button class="sw${ed.brush === c ? " on" : ""}" data-brush="${c}" style="background:${c}" title="paint parts that are one object"></button>`).join("") +
    `<button class="ghost${ed.brush === "erase" ? " on" : ""}" data-brush="erase">Unpaint</button>`;
  $("brushHint").textContent = ed.brush === null ? "click a part to remove it or bring it back"
    : ed.brush === "erase" ? "click a painted part to unpaint it"
    : "click a part to paint it: one colour is one object in every view";
  // the objects: each colour and where it is painted, over the drawings on the cube's faces
  const uses = new Map();
  for (const [face, src] of Object.entries(ed.faces)) {
    const d = ed.drawings.find((x) => x.src === src);
    if (!d) continue;
    let names = null;
    for (const [id, c] of d.colors) {
      if (d.drop.has(id)) continue;
      names ??= new Map(partsOf(sanitize(d.text)).map((p) => [p.id, p.name]));
      if (!uses.has(c)) uses.set(c, new Map());
      const at = uses.get(c);
      at.set(face, [...(at.get(face) || []), names.get(id) || id]);
    }
  }
  const warns = uses.size ? placementWarnings() : {};
  $("objects").innerHTML = uses.size
    ? [...uses].map(([c, at]) => {
        const views = new Set([...at.keys()].map((f) => FACE_VIEW[f]));
        const off = warns[c] || [];
        return `<div class="${views.size < 2 || off.length ? "warn" : ""}"><i style="background:${c}"></i>` +
          [...at].map(([f, n]) => `${f}: ${esc([...new Set(n)].join(", "))}`).join(" · ") +
          (views.size < 2 ? " (paint it in another view too, to place it)" : "") +
          off.map((w) => `<div class="warnline">⚠ ${esc(w)}</div>`).join("") + `</div>`;
      }).join("")
    : "No objects painted. Paint the same part the same colour in each view (the seat red everywhere, each leg its own colour): views are then lined up on those parts, and each object is built on its own.";
}

// Where each painted part sits in its drawing, as fractions of the drawing's kept outline,
// on the cube's axes: x (left-right), y (front-back), z (up). Back, left and bottom are
// mirrored as the rebuild mirrors them.
const FACE_AXES = { front: ["x", "z", false], back: ["x", "z", true], right: ["y", "z", false], left: ["y", "z", true],
                    top: ["x", "y", false], bottom: ["x", "y", "v"] };
const measureBox = document.createElement("div");
measureBox.style.cssText = "position:absolute;left:-10000px;top:0;width:1024px;visibility:hidden";
document.body.appendChild(measureBox);

function placements(d, face) {
  let root;
  try { root = sanitize(d.text); } catch { return {}; }
  for (const id of d.drop) root.querySelector(`g[id="${CSS.escape(id)}"]`)?.remove();
  measureBox.replaceChildren(root);
  const groups = [...root.querySelectorAll('g[id^="component"]')];
  const boxes = new Map(groups.map((g) => [g.id, g.getBBox()]));
  const all = [...boxes.values()].filter((b) => b.width || b.height);
  if (!all.length) return {};
  const x0 = Math.min(...all.map((b) => b.x)), x1 = Math.max(...all.map((b) => b.x + b.width));
  const y0 = Math.min(...all.map((b) => b.y)), y1 = Math.max(...all.map((b) => b.y + b.height));
  const [ha, va, flip] = FACE_AXES[face];
  const out = {};
  for (const [id, c] of d.colors) {
    const b = boxes.get(id);
    if (!b || d.drop.has(id)) continue;
    let u = (b.x + b.width / 2 - x0) / (x1 - x0), w = (b.y + b.height / 2 - y0) / (y1 - y0);
    if (flip === true) u = 1 - u;
    const v = flip === "v" ? w : 1 - w; // image up is +z or +y; seen from below, image up is -y
    (out[c] ??= {})[ha] = [...(out[c][ha] || []), u];
    out[c][va] = [...(out[c][va] || []), v];
  }
  measureBox.replaceChildren();
  return out;
}

function placementWarnings() {
  const at = {}; // colour -> axis -> [{face, pos}]
  for (const [face, src] of Object.entries(ed.faces)) {
    const d = ed.drawings.find((x) => x.src === src);
    if (!d || !d.colors.size) continue;
    for (const [c, axes] of Object.entries(placements(d, face)))
      for (const [axis, ps] of Object.entries(axes))
        ((at[c] ??= {})[axis] ??= []).push({ face, pos: ps.reduce((a, b) => a + b, 0) / ps.length });
  }
  const warn = {};
  const word = { x: ["left", "right"], y: ["front", "back"], z: ["bottom", "top"] };
  for (const [c, axes] of Object.entries(at))
    for (const [axis, list] of Object.entries(axes))
      for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
        const a = list[i], b = list[j];
        if (Math.abs(a.pos - b.pos) > 0.2) {
          const where = (p) => (p < 0.4 ? word[axis][0] : p > 0.6 ? word[axis][1] : "middle");
          (warn[c] ??= []).push(`the ${a.face} face puts it ${where(a.pos)} (${Math.round(a.pos * 100)} %), ` +
            `the ${b.face} face ${where(b.pos)} (${Math.round(b.pos * 100)} %) along ${axis}: is it the same part?`);
        }
      }
  return warn;
}

$("paintbar").onclick = (e) => {
  const b = e.target.closest("button[data-brush]");
  if (!b) return;
  ed.brush = b.dataset.brush === "" ? null : b.dataset.brush;
  renderPaint();
};

function togglePart(id) {
  const d = ed.drawings.find((x) => x.src === ed.sel);
  if (!d) return;
  if (ed.brush === null) d.drop.has(id) ? d.drop.delete(id) : d.drop.add(id);
  else if (ed.brush === "erase" || d.colors.get(id) === ed.brush) d.colors.delete(id);
  else { d.colors.set(id, ed.brush); d.drop.delete(id); } // painting a part keeps it
  renderEditor();
}

function highlight(id, on) {
  $("partsvg").querySelector(`g[id="${CSS.escape(id)}"]`)?.classList.toggle("hl", on);
  $("partlist").querySelector(`li[data-id="${CSS.escape(id)}"]`)?.classList.toggle("hl", on);
}

$("editBtn").onclick = openEditor;
$("edClose").onclick = () => document.body.classList.remove("editing");
$("facebar").onclick = (e) => {
  const clear = e.target.closest("[data-clear]")?.dataset.clear;
  if (clear) { delete ed.faces[clear]; renderEditor(); return; }
  const f = e.target.closest("button[data-face]")?.dataset.face;
  if (f) { ed.selFace = f; if (ed.faces[f]) ed.sel = ed.faces[f]; aimCube(f); renderEditor(); }
};
$("faceinfo").addEventListener("input", (e) => { if (e.target.id === "genNote") ed.note = e.target.value; });
$("faceinfo").onclick = (e) => {
  const act = e.target.closest("button[data-act]")?.dataset.act;
  if (act === "clear") delete ed.faces[ed.selFace];
  if (act === "clearall") ed.faces = {};
  if (act === "copyopp") ed.faces[ed.selFace] = ed.faces[OPP[ed.selFace]];
  if (act === "all") for (const f of FACES) ed.faces[f] = ed.faces[ed.selFace];
  if (act === "gen") { generateFace(ed.selFace); return; }
  if (act) renderEditor();
};

// Gemini draws the object from one side, Espresso traces it; the drawing goes on that face
async function generateFace(face) {
  if (ed.genBusy) return;
  ed.genBusy = face;
  edMsg(`Gemini is drawing the ${face} face, then F13 traces it into an SVG (about a minute)…`);
  renderEditor();
  try {
    const r = await fetch(`/api/runs/${ed.run}/generate-face`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ face, note: ed.note || "" }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { edMsg(esc(typeof j.detail === "string" ? j.detail : r.statusText), true); return; }
    const text = await (await fetch(j.url)).text();
    ed.drawings.push({ ...j, text, original: text, drop: new Set(j.drop), colors: new Map(), rev: 0, edited: false });
    ed.faces[face] = j.src;
    if (ed.selFace === face) ed.sel = j.src;
    if (j.picture) { ed.pictures.push(j.picture); renderPics(); }
    edMsg(`New ${face} face drawn and traced: it is on the ${face} face now. Remove parts below if needed, then rebuild.`);
  } catch (err) {
    edMsg(esc(String(err)), true);
  } finally {
    ed.genBusy = null;
    renderEditor();
  }
}
$("drawings").onclick = (e) => {
  const unface = e.target.closest("[data-unface]")?.dataset.unface;
  if (unface) { delete ed.faces[unface]; renderEditor(); return; }
  const src = e.target.closest(".dcard")?.dataset.src;
  if (!src) return;
  if (ed.faces[ed.selFace] === src) delete ed.faces[ed.selFace]; // clicked again: off this face
  else ed.faces[ed.selFace] = src; // any drawing on any face, as many faces as wanted
  ed.sel = src;
  renderEditor();
};
$("partsvg").addEventListener("click", (e) => {
  const g = e.target.closest('g[id^="component"]');
  if (g) togglePart(g.id);
});
$("partsvg").addEventListener("pointerover", (e) => { const g = e.target.closest('g[id^="component"]'); if (g) highlight(g.id, true); });
$("partsvg").addEventListener("pointerout", (e) => { const g = e.target.closest('g[id^="component"]'); if (g) highlight(g.id, false); });
$("partlist").addEventListener("click", (e) => { const li = e.target.closest("li[data-id]"); if (li) togglePart(li.dataset.id); });
$("partlist").addEventListener("pointerover", (e) => { const li = e.target.closest("li[data-id]"); if (li) highlight(li.dataset.id, true); });
$("partlist").addEventListener("pointerout", (e) => { const li = e.target.closest("li[data-id]"); if (li) highlight(li.dataset.id, false); });
$("svgApply").onclick = () => {
  const d = ed.drawings.find((x) => x.src === ed.sel);
  if (!d) return;
  try { sanitize($("svgsrc").value); } catch { edMsg("That SVG does not parse; nothing changed.", true); return; }
  d.text = $("svgsrc").value; d.edited = d.text !== d.original; d.rev++;
  const ids = new Set(partsOf(sanitize(d.text)).map((p) => p.id));
  d.drop = new Set([...d.drop].filter((id) => ids.has(id)));
  d.colors = new Map([...d.colors].filter(([id]) => ids.has(id)));
  edMsg("SVG source applied.");
  renderEditor();
};
$("svgReset").onclick = () => {
  const d = ed.drawings.find((x) => x.src === ed.sel);
  if (!d) return;
  d.text = d.original; d.edited = false; d.rev++;
  $("svgsrc").value = d.text;
  renderEditor();
};

function faceUnder(e) {
  const r = cubeCanvas.getBoundingClientRect();
  const m = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  const rc = new THREE.Raycaster();
  rc.setFromCamera(m, cubeCam);
  const hit = rc.intersectObject(cube)[0];
  return hit ? FACES[hit.face.materialIndex] : null;
}
cubeCanvas.addEventListener("contextmenu", (e) => {
  const f = faceUnder(e);
  if (!f) return;
  e.preventDefault();
  delete ed.faces[f];
  ed.selFace = f;
  edMsg(`Removed the drawing from the ${f} face.`);
  renderEditor();
});

// a click (not a drag) on the cube picks the face under the pointer
let cubeDown = null;
cubeCanvas.addEventListener("pointerdown", (e) => { cubeDown = [e.clientX, e.clientY]; cubeAim = null; });
cubeCanvas.addEventListener("pointerup", (e) => {
  if (!cubeDown || Math.hypot(e.clientX - cubeDown[0], e.clientY - cubeDown[1]) > 4) return;
  const r = cubeCanvas.getBoundingClientRect();
  const m = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  const rc = new THREE.Raycaster();
  rc.setFromCamera(m, cubeCam);
  const hit = rc.intersectObject(cube)[0];
  if (!hit) return;
  ed.selFace = FACES[hit.face.materialIndex];
  if (ed.faces[ed.selFace]) ed.sel = ed.faces[ed.selFace];
  renderEditor();
});

$("rebuild").onclick = async () => {
  const faces = Object.entries(ed.faces).map(([face, src]) => {
    const d = ed.drawings.find((x) => x.src === src);
    const colors = Object.fromEntries(d.colors);
    return d.edited ? { face, svg: d.text, drop: [...d.drop], colors } : { face, src, drop: [...d.drop], colors };
  });
  $("rebuild").disabled = true;
  try {
    const r = await fetch(`/api/runs/${ed.run}/rebuild`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ faces }) });
    if (!r.ok) { const j = await r.json().catch(() => ({})); edMsg(esc(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || r.statusText)), true); return; }
    const { id } = await r.json();
    document.body.classList.remove("editing");
    $("log").innerHTML = "";
    log("rebuilding from your edited views");
    await follow(id, { reference: false });
  } catch (err) {
    edMsg(esc(String(err)), true);
  } finally {
    $("rebuild").disabled = false;
  }
};
addEventListener("resize", () => { if (document.body.classList.contains("editing")) sizeCube(); });

// ---------- loop ----------
function tick(now) {
  if (state.buildAnim) {
    const a = state.buildAnim;
    a.k = ((now - a.t0) / a.dur) * (state.plates.length + 1);
    const shown = Math.min(state.plates.length, Math.floor(a.k));
    $("build").value = shown;
    if (shown > 0) selectPlate(shown - 1);
    if (a.k >= state.plates.length + 1) { state.buildAnim = null; setBuild(state.plates.length); }
  }
  if (state.man) layoutPlates(now);
  controls.update();
  renderer.render(scene, camera);
  if (document.body.classList.contains("editing")) {
    if (cubeAim) {  // glide toward the picked face; a drag takes over
      // lerp cuts through the sphere; put the camera back on it so it never ends up inside the cube
      cubeCam.position.lerp(cubeAim, 0.12).setLength(CUBE_DIST);
      if (cubeCam.position.distanceTo(cubeAim) < 0.01) cubeAim = null;
    }
    cubeControls.update();
    cubeRenderer.render(cubeScene, cubeCam);
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

document.body.classList.toggle("dev", state.dev);
$("devmode").checked = state.dev;
refreshRuns().then((runs) => {
  const first = runs.find((r) => r.status === "ok" || r.status === "best_effort");
  if (first) loadRun(first.id);
});
