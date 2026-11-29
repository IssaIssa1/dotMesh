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
scene.background = new THREE.Color(0x24493f); // cutting-mat green
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 20000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.autoRotate = !matchMedia("(prefers-reduced-motion: reduce)").matches;
controls.autoRotateSpeed = 0.8;
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a4a40, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, 2, 1.5);
scene.add(sun);
const grid = new THREE.GridHelper(1, 20, 0x5c8a7b, 0x3d6a5d);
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

// birch ply, darker at the base; alternate sheets differ slightly so each layer reads
const BIRCH_LO = new THREE.Color(0xc39a63), BIRCH_HI = new THREE.Color(0xecd8b2);
function layerColor(t, i) {
  const c = BIRCH_LO.clone().lerp(BIRCH_HI, t);
  return i % 2 ? c.offsetHSL(0, 0, -0.035) : c;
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
  $("title").innerHTML = `<b>${esc(res.spec.object_phrase)}</b>${res.spec.bbox_mm.W.toFixed(0)} × ${res.spec.bbox_mm.D.toFixed(0)} × ${res.spec.bbox_mm.H.toFixed(0)} mm, ${man.layer_count} layers of ${man.layer_height_mm} mm<span class="badge ${res.status}">${res.status.replace("_", " ")}</span>`;
  document.querySelectorAll(".run").forEach((e) => e.classList.toggle("sel", e.dataset.id === id));
  fetch(`/runs/${id}/lineage.json`).then((r) => (r.ok ? r.json() : null)).then((l) => {
    if (l && state.id === id) $("title").insertAdjacentHTML("beforeend", `<span class="lineage">Changed by voice: ${esc(l.change || "new description")}</span>`);
  }).catch(() => {});
  $("talkChange").disabled = !!recording;
  renderPanels(res, man);

  const { W, D, H } = man.bbox_mm;
  const size = Math.max(W, D, H);
  grid.scale.setScalar(size * 2.2);
  controls.target.set(0, H * 0.75, 0);
  const back = Math.max(1, 1.3 / camera.aspect); // tall, narrow screens need the camera further out
  camera.position.set(size * 1.6 * back, H * 1.3 + size * 0.5 * back, size * 1.9 * back);
  camera.near = size / 200; camera.far = size * 50; camera.updateProjectionMatrix();

  // solid + ghost
  const gltf = await new GLTFLoader().loadAsync(`/runs/${id}/mesh.glb`);
  const geo = [];
  gltf.scene.traverse((o) => { if (o.isMesh) geo.push(o.geometry); });
  state.solid = new THREE.Mesh(geo[0], new THREE.MeshStandardMaterial({ color: 0xd8b47f, roughness: 0.7, metalness: 0 }));
  state.ghost = new THREE.Mesh(geo[0], new THREE.MeshBasicMaterial({ color: 0xd9e6df, wireframe: true, transparent: true, opacity: 0.07 }));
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
    const mat = new THREE.MeshStandardMaterial({ color: layerColor(i / Math.max(1, shown.length - 1), i), roughness: 0.7 });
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
  p.material.emissive.setHex(0x9a1810); // laser-cut red marks the layer in hand
  const l = p.userData.layer;
  $("layersvg").innerHTML = state.layerSvgs[p.userData.svgIndex].replace(/width="[^"]*mm" height="[^"]*mm"/, "");
  $("layerinfo").innerHTML = `<b>Layer ${l.index + 1} of ${state.man.layer_count}</b>, ${l.z_mm.toFixed(2)} mm up. ` +
    `${(l.area_mm2 / 100).toFixed(1)} cm² in ${l.regions} region${l.regions === 1 ? "" : "s"}, ` +
    `cut from a ${state.man.bbox_mm.W.toFixed(1)} × ${state.man.bbox_mm.D.toFixed(1)} mm sheet.`;
}

// ---------- panels ----------
function renderPanels(res, man) {
  const figs = [];
  if (res.reference_image) figs.push(`<figure><img src="/runs/${res.id}/${res.reference_image}" alt="your photo"><figcaption>your photo</figcaption></figure>`);
  figs.push(...Object.entries(res.views).map(([v, info]) =>
    `<figure><img src="/runs/${res.id}/${info.png}" alt="${v} view"><figcaption>${v} view (${info.from_image ? "traced from your photo, " : ""}used for the shape)</figcaption></figure>`));
  if (res.reference) figs.push(`<figure><img src="/runs/${res.id}/${res.reference}" alt="reference"><figcaption>${res.reference_image ? "Espresso's labelled drawing of your photo" : "reference picture"}</figcaption></figure>`);
  $("pics").innerHTML = figs.join("");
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

async function generate(lineage = null) {
  const description = $("desc").value.trim();
  if (!description && !state.image) return;
  $("go").disabled = true;
  $("log").innerHTML = "";
  if (lineage) log(`Change by voice: ${lineage.change || "new description"}`);
  log(state.image ? (description ? `“${description}” + your photo` : "your photo") : `“${description}”`);
  const body = { description };
  if (lineage) Object.assign(body, lineage);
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

async function follow(id) {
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
      if (s.reference) return;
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
    `<div class="run${r.id === state.id || r.id === state.devRun ? " sel" : ""}" role="button" tabindex="0" data-id="${r.id}" data-model="${hasModel(r) ? 1 : 0}">` +
    (r.thumb ? `<img src="/runs/${r.id}/${r.thumb}" alt="">` : `<img alt="" src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='4' height='3'/%3E">`) +
    `<div>${state.dev ? `<span class="st ${r.status}">${esc(r.status || "")}</span> ` : ""}${esc(r.description || r.id)}</div></div>`).join("");
  document.querySelectorAll(".run").forEach((e) => {
    e.onclick = () => (e.dataset.model === "1" ? loadRun(e.dataset.id) : setDevRun(e.dataset.id));
    e.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); e.onclick(); } };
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

$("go").onclick = () => generate();
$("desc").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate(); });
$("ideas").innerHTML = IDEAS.map((i) => `<button type="button" class="chip">${i}</button>`).join("");
$("ideas").querySelectorAll(".chip").forEach((c) => { c.onclick = () => { $("desc").value = c.textContent; $("desc").focus(); }; });

// ---------- voice: Gradium speech to text, through /api/speech ----------
// Recorded with MediaRecorder, then decoded and resampled here to 24 kHz mono WAV: Gradium
// takes WAV, PCM or Ogg Opus, not the WebM most browsers record.
const WAV_RATE = 24000;
let recording = null;

async function startRecording(btn) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  const rec = new MediaRecorder(stream);
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  const done = new Promise((res) => { rec.onstop = () => res(new Blob(chunks, { type: rec.mimeType })); });
  const ctx = new AudioContext();
  const an = ctx.createAnalyser();
  an.fftSize = 512;
  ctx.createMediaStreamSource(stream).connect(an);
  const buf = new Uint8Array(an.fftSize);
  let raf = 0;
  const meter = () => {
    an.getByteTimeDomainData(buf);
    let peak = 0;
    for (const v of buf) peak = Math.max(peak, Math.abs(v - 128));
    btn.style.setProperty("--lvl", Math.min(1, peak / 48).toFixed(2));
    raf = requestAnimationFrame(meter);
  };
  meter();
  const limit = setTimeout(finishRecording, 60000); // one minute is plenty for one object
  rec.start();
  return {
    btn,
    async stop() {
      clearTimeout(limit);
      cancelAnimationFrame(raf);
      btn.style.removeProperty("--lvl");
      rec.stop();
      const blob = await done;
      stream.getTracks().forEach((t) => t.stop());
      ctx.close();
      return blob;
    },
  };
}

async function toWav(blob) {
  const ac = new AudioContext();
  const decoded = await ac.decodeAudioData(await blob.arrayBuffer());
  ac.close();
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * WAV_RATE)), WAV_RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination); // a mono destination downmixes stereo microphones
  src.start();
  const pcm = (await off.startRendering()).getChannelData(0);
  const v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const tag = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  tag(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); tag(8, "WAVE");
  tag(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, WAV_RATE, true); v.setUint32(28, WAV_RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  tag(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 0x7fff, true);
  return new Blob([v], { type: "audio/wav" });
}

function setTalk(btn, text, cls = "") {
  btn.classList.remove("rec", "busy");
  if (cls) btn.classList.add(cls);
  btn.querySelector(".lbl").textContent = text;
}

async function toggleTalk(btn, mode) {
  if (recording) { if (recording.btn === btn) finishRecording(); return; }
  if (mode === "change" && !state.id) return;
  try {
    recording = await startRecording(btn);
  } catch (e) {
    log(e.name === "NotAllowedError" ? "The microphone is blocked. Allow it for this site in the browser, then try again."
      : e.name === "NotFoundError" ? "No microphone found. Plug one in, then try again." : `Microphone: ${e.message}`, "err");
    return;
  }
  Object.assign(recording, { mode, base: state.id, baseH: state.res?.spec?.bbox_mm?.H });
  setTalk(btn, "Stop and use it", "rec");
  (mode === "change" ? $("talkDescribe") : $("talkChange")).disabled = true;
}

async function finishRecording() {
  const r = recording;
  if (!r) return;
  recording = null;
  setTalk(r.btn, "Reading what you said", "busy");
  r.btn.disabled = true;
  try {
    const wav = await toWav(await r.stop());
    const q = r.mode === "change" ? `?base=${encodeURIComponent(r.base)}` : "";
    const resp = await fetch(`/api/speech${q}`, { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav });
    if (!resp.ok) throw new Error((await resp.json().catch(() => null))?.detail || `${resp.status} ${resp.statusText}`);
    const v = await resp.json();
    if (v.transcript) log(`You said: “${v.transcript}”`);
    if (!v.understood) { log(v.reply || "Say what the object is and its shape.", "q"); return; }
    $("desc").value = v.description;
    if (v.height_mm) $("height").value = Math.round(v.height_mm);
    if (r.mode === "change") {
      // keep the size unless the change was about size, so only what was asked for changes
      if (!v.height_mm && r.baseH) $("height").value = Math.round(r.baseH);
      generate({ parent: r.base, change: v.change || "" });
    } else {
      log("Description filled in. Check it, then Generate.");
      $("desc").focus();
    }
  } catch (e) {
    log(`Voice input failed: ${e.message}`, "err");
  } finally {
    setTalk(r.btn, r.btn.dataset.label);
    $("talkDescribe").disabled = false;
    $("talkChange").disabled = !state.id;
  }
}

$("talkDescribe").onclick = () => toggleTalk($("talkDescribe"), "describe");
$("talkChange").onclick = () => toggleTalk($("talkChange"), "change");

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
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

document.body.classList.toggle("dev", state.dev);
$("devmode").checked = state.dev;
refreshRuns().then((runs) => {
  const first = runs.find((r) => r.status === "ok" || r.status === "best_effort");
  if (first) loadRun(first.id);
});
