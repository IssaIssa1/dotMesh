import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const $ = (id) => document.getElementById(id);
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
new ResizeObserver(() => { resize(); frameCompare(); }).observe(canvas.parentElement);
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
// A run has one F13 solid and any number of Gemini variants (runs/<id>/variants/<vid>/), each
// with the same files (slices/manifest.json, mesh.glb, mesh.stl): showModel draws one of them.
async function loadRun(id) {
  setDevRun(id);
  const res = await (await fetch(`/runs/${id}/result.json`)).json();
  if (res.status === "failed") { log(`That run failed: ${res.error}`, "err"); return; }
  Object.assign(state, { id, res, variants: [], model: null });
  document.querySelector("aside.right").classList.remove("nomodel");
  clearTimeout(state.varTimer);
  $("empty").style.display = "none";
  document.querySelectorAll(".run").forEach((e) => e.classList.toggle("sel", e.dataset.id === id));
  state.lineage = await fetch(`/api/runs/${id}/lineage`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  $("talkChange").disabled = !!recording;
  $("gemRun").disabled = !hasModel(res);
  renderPanels(res);
  renderCompare();
  await showModel(null);
  refreshVariants();
}

const routeName = (v) => (v ? `Gemini route from ${v.inputs.length ? v.inputs.join(" + ") : "words only"}` : "F13 route");

async function showModel(vid) {
  const id = state.id, res = state.res;
  const v = vid ? state.variants.find((x) => x.id === vid) : null;
  if (vid && (!v || v.status !== "done")) return;
  const base = vid ? `/runs/${id}/variants/${vid}` : `/runs/${id}`;
  const man = await (await fetch(`${base}/slices/manifest.json`)).json();
  if (id !== state.id) return; // another run was picked meanwhile
  clearScene();
  Object.assign(state, { man, model: vid, base, selected: -1, hovered: -1 });
  const b = man.bbox_mm;
  $("title").innerHTML = `<b>${esc(res.spec.object_phrase)}</b>${routeName(v)}, ${b.W.toFixed(0)} × ${b.D.toFixed(0)} × ${b.H.toFixed(0)} mm, ` +
    `${man.layer_count} layers of ${man.layer_height_mm} mm` +
    (v ? "" : `<span class="badge ${res.status}">${res.status.replace("_", " ")}</span>`) +
    (state.lineage ? `<span class="lineage">Changed by voice: ${esc(state.lineage.change || "new description")}</span>` : "");
  renderDownloads();
  renderNotes();
  renderCompare();

  const { W, D, H } = b;
  if (state.mode !== "compare") frameModel(b);

  // solid + ghost
  const geom = await loadGeometry(`${base}/mesh.glb`);
  if (id !== state.id || state.model !== vid) return;
  state.solid = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: vid ? GEM_COLORS[0] : F13_COLOR, roughness: 0.7, metalness: 0 }));
  state.ghost = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({ color: 0xd9e6df, wireframe: true, transparent: true, opacity: 0.07 }));
  state.group.add(state.solid, state.ghost);

  // plates
  const step = Math.max(1, Math.ceil(man.layers.length / MAX_PLATES));
  const shown = man.layers.filter((_, i) => i % step === 0);
  const texts = await Promise.all(shown.map((l) => fetch(`${base}/slices/${l.file}`).then((r) => r.text())));
  if (id !== state.id || state.model !== vid) return;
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
  setMode(state.mode === "compare" ? "layers" : state.mode);
  selectPlate(Math.floor(state.plates.length * 0.5));
}

// The GLBs carry no normals, and a lit material without them renders black: creased
// normals keep curves smooth and the hull's edges sharp.
async function loadGeometry(url) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const geo = [];
  gltf.scene.traverse((o) => { if (o.isMesh) geo.push(o.geometry); });
  const g = geo[0];
  if (!g || g.attributes.normal) return g;
  const creased = toCreasedNormals(g, Math.PI / 6);
  g.dispose();
  return creased;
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
  state.cmp.visible = state.mode === "compare";
  if (state.ghost) {
    state.ghost.visible = state.mode === "layers";
    state.ghost.scale.y = e; // the ghost stretches with the explode factor
  }
}

function setMode(m) {
  const was = state.mode;
  state.mode = m;
  $("mLayers").classList.toggle("on", m === "layers");
  $("mSolid").classList.toggle("on", m === "solid");
  $("mCompare").classList.toggle("on", m === "compare");
  // Explode and Build move the layer stack: off in Solid and Compare, where they did nothing
  $("explode").disabled = $("build").disabled = m !== "layers";
  if (m !== "layers") setPlaying(false);
  if (m === "compare") buildCompare();
  else {
    $("cmplabels").innerHTML = "";
    if (was === "compare" && state.man) frameModel(state.man.bbox_mm);
  }
}
function setBuild(k) { state.build = k; $("build").value = k; }

function frameModel({ W, D, H }) {
  const size = Math.max(W, D, H);
  grid.scale.setScalar(size * 2.2);
  controls.target.set(0, H * 0.75, 0);
  const back = Math.max(1, 1.3 / camera.aspect); // tall, narrow screens need the camera further out
  camera.position.set(size * 1.6 * back, H * 1.3 + size * 0.5 * back, size * 1.9 * back);
  camera.near = size / 200; camera.far = size * 50; camera.updateProjectionMatrix();
}

$("mLayers").onclick = () => setMode("layers");
$("mSolid").onclick = () => setMode("solid");
$("mCompare").onclick = () => setMode("compare");
$("explode").oninput = (e) => { state.explode = +e.target.value; };
$("build").oninput = (e) => { setPlaying(false); setBuild(+e.target.value); selectPlate(Math.max(0, +e.target.value - 1)); };
// Play drops the layers in one by one; pressing it again stops on the full stack
function setPlaying(on) {
  if (on) {
    setMode("layers");
    state.buildAnim = { k: 0, t0: performance.now(), dur: Math.min(9000, 2500 + state.plates.length * 25) };
  } else if (state.buildAnim) {
    state.buildAnim = null;
    setBuild(state.plates.length);
  }
  $("play").textContent = on ? "Stop" : "Play";
  $("play").classList.toggle("on", on);
}
$("play").onclick = () => setPlaying(!state.buildAnim);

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
function renderPanels(res) {
  const figs = [];
  const assets = res.assets_from || res.id; // an edit run points at its parent's pictures
  const photos = res.reference_images || (res.reference_image ? [res.reference_image] : []);
  photos.forEach((name, k) => {
    const v = (res.spec.photo_views || [])[k];
    const traced = v && res.views[v]?.from_image;
    figs.push(`<figure><img src="/runs/${assets}/${name}" alt="your photo"><figcaption>your photo` +
      (traced ? ` (traced for the ${v} view)` : photos.length > 1 ? " (shaped the plan)" : "") + `</figcaption></figure>`);
  });
  for (const [v, rel] of Object.entries(res.generated_views || {}))
    figs.push(`<figure><img src="/runs/${assets}/${rel}" alt="generated ${v} view"><figcaption>${v} view generated from your photo</figcaption></figure>`);
  figs.push(...Object.entries(res.views).map(([v, info]) =>
    `<figure><img src="/runs/${res.id}/${info.png}" alt="${v} view"><figcaption>${v} view (${info.face ? `your edit, ${info.face} face, ` : info.from_image ? "traced from a picture, " : ""}used for the shape)</figcaption></figure>`));
  const fromParts = res.volume?.method?.startsWith("parts");
  if (res.reference) figs.push(`<figure><img src="/runs/${res.id}/${res.reference}" alt="reference"><figcaption>${res.reference_image ? `Espresso's labelled drawing of your photo${fromParts ? " (the shape is built from it)" : ""}` : "reference picture"}</figcaption></figure>`);
  const rt = res.volume?.files?.round_trip;
  if (rt) figs.push(`<figure><img src="/runs/${res.id}/${rt}" alt="Espresso's drawing of the 3D model"><figcaption>Espresso's drawing of the 3D model: it should match the one of your photo</figcaption></figure>`);
  $("pics").innerHTML = figs.join("");
  $("editBtn").hidden = false;
}

// downloads and notes follow the model on screen: the F13 solid or a Gemini variant
function renderDownloads() {
  const id = state.id, vid = state.model, base = state.base;
  const qv = vid ? `?variant=${encodeURIComponent(vid)}` : "";
  $("dl").innerHTML = [
    [`${base}/mesh.stl`, "STL (print)"],
    [`${base}/mesh.glb`, "GLB (3D)"], [`/api/runs/${id}/slices.zip${qv}`, "Slices ZIP"],
    vid ? [`${base}/sections.json`, "Sections"] : [`/api/runs/${id}/report.pdf`, "Report (PDF)"],
  ].map(([h, t]) => `<a href="${h}" download>${t}</a>`).join("");
  renderBambu();
}

// ---------- Bambu Studio slicer handoff (live launch + mock preview) ----------
const BAMBU_KEY = "dotmesh.bambu";
const BAMBU_PRINTERS = [
  { id: "p1s", name: "Bambu Lab P1S / X1C", bed_mm: [256, 256, 256] },
  { id: "a1", name: "Bambu Lab A1", bed_mm: [256, 256, 256] },
  { id: "a1_mini", name: "Bambu Lab A1 mini", bed_mm: [180, 180, 180] },
  { id: "h2d", name: "Bambu Lab H2D", bed_mm: [325, 320, 325] },
];
const bambuSaved = (() => { try { return JSON.parse(localStorage.getItem(BAMBU_KEY)) || {}; } catch { return {}; } })();
state.bambu = { installed: false, app_name: null, printers: BAMBU_PRINTERS, printer: bambuSaved.printer || "p1s",
  fit: bambuSaved.fit ?? true, busy: false, msg: null };

fetch("/api/bambu/status").then((r) => (r.ok ? r.json() : null)).then((info) => {
  if (!info) return;
  Object.assign(state.bambu, { installed: info.installed, app_name: info.app_name, printers: info.printers || BAMBU_PRINTERS });
  if (state.id) renderBambu();
}).catch(() => {});

function renderBambu() {
  if (!state.id || !state.man || !state.res) return;
  const bm = state.bambu;
  const pr = bm.printers.find((p) => p.id === bm.printer) || bm.printers[0];
  const [bx, by, bz] = pr.bed_mm;
  const { W, D, H } = state.man.bbox_mm;
  const fits = W <= bx && D <= by && H <= bz;
  const fitScale = fits ? 1 : Math.floor(Math.min(bx / Math.max(W, 1e-6), by / Math.max(D, 1e-6), bz / Math.max(H, 1e-6)) * 1000) / 1000;
  const scale = !fits && bm.fit ? fitScale : 1;
  const v = state.model ? state.variants.find((x) => x.id === state.model) : null;
  const volMm3 = (v ? v.mesh?.volume_mm3 : state.res.mesh?.volume_mm3) || 0;
  const spec = state.res.spec || {};
  const hollow = spec.interior?.type === "hollow";
  const vase = spec.symmetry === "axisymmetric" && spec.interior?.open_top && !spec.interior?.open_bottom;
  const grams = Math.max(1, Math.round(((volMm3 * scale ** 3) / 1000) * (hollow ? 0.68 : 0.28) * 1.24));

  $("bambu").innerHTML =
    `<div class="bambu-head"><span><span class="bambu-dot${bm.installed ? " live" : ""}"></span>` +
      `<b>${bm.installed ? esc(bm.app_name || "BambuStudio.app") : "Bambu Studio not found"}</b></span>` +
      `<span class="pill ${fits || bm.fit ? "ok" : "warn"}">${fits ? "Fits plate" : bm.fit ? `Scaled ${Math.round(fitScale * 100)}%` : "Oversized"}</span></div>` +
    (bm.installed ? "" : `<div class="bambu-note">You get a 3MF file with the printer and preset set, ready to open in Bambu Studio.</div>`) +
    `<select id="bambuPrinter" aria-label="Bambu printer model">${bm.printers.map((p) =>
      `<option value="${esc(p.id)}"${p.id === pr.id ? " selected" : ""}>${esc(p.name.replace(/^Bambu Lab /, ""))} · ${p.bed_mm.join("×")} mm</option>`).join("")}</select>` +
    (!fits ? `<label class="bambu-fit"><input type="checkbox" id="bambuFit"${bm.fit ? " checked" : ""}>` +
      `Auto-scale to ${Math.round(fitScale * 100)}% so ${W.toFixed(0)}×${D.toFixed(0)}×${H.toFixed(0)} mm fits bed</label>` : "") +
    `<div class="bambu-meta">` +
      `<div>Part on plate: <b>${(W * scale).toFixed(0)} × ${(D * scale).toFixed(0)} × ${(H * scale).toFixed(0)} mm</b> · <b>~${grams} g PLA</b></div>` +
      `<div>Preset: <b>${vase ? "0.20mm Standard · Spiral Vase" : "0.20mm Standard (2 walls, 15% infill)"}</b></div>` +
    `</div>` +
    `<div class="bambu-btns">` +
      `<button type="button" class="bambu-go" id="bambuOpen"${bm.busy ? " disabled" : ""}>` +
        `${bm.busy ? "Preparing…" : bm.installed ? "Open in Bambu Studio" : "Prepare 3MF for Bambu Studio"}</button>` +
      (bm.installed ? `<button type="button" class="ghost bambu-mock" id="bambuMock"${bm.busy ? " disabled" : ""} title="Make the 3MF to download, without opening Bambu Studio">3MF only</button>` : "") +
    `</div>` +
    (bm.msg ? `<div class="bambu-msg ${bm.msg.cls}">${bm.msg.html}</div>` : "");

  $("bambuPrinter").onchange = (e) => {
    bm.printer = e.target.value;
    bm.msg = null;
    localStorage.setItem(BAMBU_KEY, JSON.stringify({ printer: bm.printer, fit: bm.fit }));
    renderBambu();
  };
  const fitBox = $("bambuFit");
  if (fitBox) fitBox.onchange = (e) => {
    bm.fit = e.target.checked;
    bm.msg = null;
    localStorage.setItem(BAMBU_KEY, JSON.stringify({ printer: bm.printer, fit: bm.fit }));
    renderBambu();
  };
  $("bambuOpen").onclick = () => sendToBambu(false);
  const mockBtn = $("bambuMock");
  if (mockBtn) mockBtn.onclick = () => sendToBambu(true);
}

async function sendToBambu(mock) {
  if (!state.id || state.bambu.busy) return;
  const bm = state.bambu;
  bm.busy = true;
  bm.msg = null;
  renderBambu();
  try {
    const r = await fetch(`/api/runs/${state.id}/bambu`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variant: state.model || null, printer: bm.printer, fit_to_bed: bm.fit, mock }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || r.statusText);
    const s = j.summary;
    if (j.launched) {
      bm.msg = { cls: "ok", html: `Opened <b>${esc(j.file)}</b> in ${esc(j.app_name)} · ${esc(s.printer.name)} · ~${s.filament_pla_g} g PLA` };
      log(`Opened ${j.file} in ${j.app_name}`);
    } else {
      bm.msg = { cls: "ok", html: `Ready for <b>${esc(s.printer.name)}</b> (${esc(s.preset)}, ~${s.filament_pla_g} g PLA) · <a href="${esc(j.download_url)}" download>Download ${esc(j.file)}</a>` };
      log(`Bambu 3MF ready: ${j.file} (${s.printer.name})`);
    }
  } catch (e) {
    bm.msg = { cls: "err", html: esc(e.message || String(e)) };
    log(`Bambu export failed: ${e.message || e}`, "err");
  } finally {
    bm.busy = false;
    renderBambu();
  }
}

function renderNotes() {
  const v = state.model && state.variants.find((x) => x.id === state.model);
  const notes = v ? [v.gemini_notes ? `Gemini: ${v.gemini_notes}` : "", ...(v.notes || [])].filter(Boolean)
    : [...(state.res.notes || []), ...(state.res.best_effort || [])];
  $("meta").innerHTML = notes.length ? `<details class="adv"><summary>Notes (${notes.length})</summary>` +
    `<ul class="notes">${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : "";
}

// ---------- Gemini route: variants, the compare table, side by side ----------
// F13 is birch; Gemini variants are acrylic tints that read on the green mat (no greens)
const F13_COLOR = 0xd8b47f;
const GEM_COLORS = [0x9cc6e4, 0xc0a8f0, 0xf2d36b, 0xf0a8cc, 0xf4f6f2, 0x86dcd0];
const gemColor = (i) => GEM_COLORS[i % GEM_COLORS.length];
const hex = (c) => `#${c.toString(16).padStart(6, "0")}`;
const doneVariants = () => state.variants.filter((v) => v.status === "done");
state.variants = [];
state.cmp = new THREE.Group();
scene.add(state.cmp);
state.cmpKey = "";

async function refreshVariants() {
  const id = state.id;
  clearTimeout(state.varTimer);
  if (!id) return;
  let list;
  try { list = await (await fetch(`/api/runs/${id}/gemini`)).json(); } catch { list = state.variants; }
  if (id !== state.id) return;
  const before = JSON.stringify(state.variants.map((v) => [v.id, v.status, v.message]));
  state.variants = list;
  if (JSON.stringify(list.map((v) => [v.id, v.status, v.message])) !== before) {
    for (const v of list) {
      const old = state.seenVariants?.[v.id];
      if (old && old !== v.status && v.status === "done") log(`Gemini (${v.inputs.join(" + ") || "words only"}) finished in ${v.seconds} s`);
      if (old && old !== v.status && v.status === "failed") log(`Gemini (${v.inputs.join(" + ") || "words only"}) failed: ${v.message}`, "err");
    }
    state.seenVariants = Object.fromEntries(list.map((v) => [v.id, v.status]));
    renderCompare();
    if (state.mode === "compare") buildCompare();
  }
  // keep polling while one runs, or while a variant asked for at Generate has not started yet
  const waiting = state.expect && state.expect.id === id && Date.now() < state.expect.until && !list.length;
  if (list.some((v) => v.status === "running") || waiting) state.varTimer = setTimeout(refreshVariants, 2500);
}

function renderCompare() {
  const res = state.res;
  if (!res) return;
  const sz = (b) => b ? `${b.W.toFixed(0)}×${b.D.toFixed(0)}×${b.H.toFixed(0)}` : "–";
  const vol = (m) => (m ? `${(m.volume_mm3 / 1000).toFixed(1)} cm³` : "–");
  const f13 = { bbox: res.spec?.bbox_mm, mesh: res.mesh };
  const stats = (b, m, iou, sec, iouTitle = "") => `<div class="rs"><b>${sz(b)}</b> mm · ${vol(m)} · ` +
    `<span title="${iouTitle || "volume overlap with the F13 solid"}">IoU ${iou}</span> · ${sec ?? "–"} s</div>`;
  const rows = [`<div class="route pick${state.model ? "" : " on"}" data-v="">
      <div class="rh"><span class="sw" style="background:#d8b47f"></span><b>F13</b><span class="src">F13 drawings → solid</span></div>
      ${stats(f13.bbox, f13.mesh, "1.00", res.seconds)}</div>`];
  let k = 0;
  for (const v of state.variants) {
    const color = v.status === "done" ? hex(gemColor(k++)) : "transparent";
    const src = `${v.inputs.length ? v.inputs.join(" + ") : "words only"}${v.missing?.length ? ` (not in run: ${v.missing.join(", ")})` : ""}`;
    const head = `<div class="rh"><span class="sw" style="background:${color}"></span><b>Gemini</b><span class="src" title="${esc(src)}">${esc(src)}</span></div>`;
    if (v.status !== "done") {
      rows.push(`<div class="route">${head}<div class="rs ${v.status === "failed" ? "err" : "wait"}">` +
        `${esc(v.status === "failed" ? v.message || "failed" : `${v.message || "running"}…`)}</div></div>`);
      continue;
    }
    const ag = v.agreement;
    rows.push(`<div class="route pick${state.model === v.id ? " on" : ""}" data-v="${esc(v.id)}">${head}` +
      stats(v.bbox_mm, v.mesh, ag ? ag.iou.toFixed(2) : "–", v.seconds,
        ag ? `volume overlap with the F13 solid (${esc(ag.orientation)}); volume ${ag.volume_ratio}× F13's` : "") + `</div>`);
  }
  $("cmp").innerHTML = rows.join("") +
    `<div class="cmpbar"><button class="ghost${state.mode === "compare" ? " on" : ""}" id="cmpShow" ${doneVariants().length ? "" : "disabled"}>Side by side</button></div>` +
    (state.variants.length ? "" : `<div class="gemhint">No Gemini variant yet: open “Gemini route” on the left, tick pictures and press “Run on this object”.</div>`);
  $("cmp").querySelectorAll(".route.pick").forEach((el) => { el.onclick = () => showModel(el.dataset.v || null); });
  $("cmpShow").onclick = () => setMode("compare");
}

// the F13 solid and every finished variant in a row, same scale, one label each
async function buildCompare() {
  const id = state.id, res = state.res;
  if (!id) return;
  const items = [{ key: "f13", url: `/runs/${id}/mesh.glb`, color: F13_COLOR, name: "F13", sub: `${res.seconds ?? "?"} s` }];
  doneVariants().forEach((v, i) => items.push({ key: v.id, url: `/runs/${id}/variants/${v.id}/mesh.glb`, color: gemColor(i),
    name: `Gemini · ${v.inputs.join(" + ") || "words only"}`, sub: v.agreement ? `IoU with F13 ${v.agreement.iou.toFixed(2)}` : "" }));
  const key = id + "|" + items.map((it) => it.key).join(",");
  if (key === state.cmpKey) { frameCompare(); return; }
  state.cmpKey = key;
  const geoms = await Promise.all(items.map((it) => loadGeometry(it.url).catch(() => null)));
  if (state.cmpKey !== key) return;
  for (const o of [...state.cmp.children]) { state.cmp.remove(o); o.geometry?.dispose?.(); o.material?.dispose?.(); }
  const boxes = geoms.map((g) => { if (!g) return null; g.computeBoundingBox(); return g.boundingBox; });
  const widest = Math.max(...boxes.filter(Boolean).map((b) => b.max.x - b.min.x), 1);
  const gap = widest * 0.35;
  let x = 0;
  state.cmpItems = [];
  items.forEach((it, i) => {
    const b = boxes[i];
    if (!b) return;
    const w = b.max.x - b.min.x;
    const m = new THREE.Mesh(geoms[i], new THREE.MeshStandardMaterial({ color: it.color, roughness: 0.55, metalness: 0.05 }));
    m.position.set(x + w / 2 - (b.min.x + b.max.x) / 2, -b.min.y, -(b.min.z + b.max.z) / 2);
    state.cmp.add(m);
    state.cmpItems.push({ ...it, mesh: m, top: b.max.y - b.min.y, cx: x + w / 2, depth: b.max.z - b.min.z });
    x += w + gap;
  });
  const total = x - gap;
  state.cmp.children.forEach((m) => { m.position.x -= total / 2; });
  state.cmpItems.forEach((c) => { c.cx -= total / 2; });
  state.cmpSpan = { total, H: Math.max(...state.cmpItems.map((c) => c.top), 1), D: Math.max(...state.cmpItems.map((c) => c.depth), 1) };
  $("cmplabels").innerHTML = state.cmpItems.map((c, i) =>
    `<div class="cmplabel" id="cl${i}" style="border-color:${hex(c.color)}">${esc(c.name)}${c.sub ? `<span>${esc(c.sub)}</span>` : ""}</div>`).join("");
  frameCompare();
}

function frameCompare() {
  if (!state.cmpSpan || state.mode !== "compare") return;
  const { total, H, D } = state.cmpSpan;
  const size = Math.max(total, H);
  grid.scale.setScalar(size * 1.6);
  controls.target.set(0, H * 0.4, 0);
  // far enough back that the whole row fits across the view, and the tallest model up and down
  const vf = THREE.MathUtils.degToRad(camera.fov) / 2;
  const hf = Math.atan(Math.tan(vf) * camera.aspect);
  const dist = D / 2 + Math.max(((total + D) / 2) * 1.12 / Math.tan(hf), H * 0.85 / Math.tan(vf));
  camera.position.set(0, H * 0.4 + dist * 0.38, dist);
  camera.near = size / 400; camera.far = size * 50; camera.updateProjectionMatrix();
  controls.autoRotate = false;
}

const _v = new THREE.Vector3();
function placeCompareLabels() {
  if (state.mode !== "compare" || !state.cmpItems) return;
  const r = canvas.getBoundingClientRect();
  state.cmpItems.forEach((c, i) => {
    const el = $(`cl${i}`);
    if (!el) return;
    _v.set(c.cx, 0, c.depth / 2 + 1).project(camera); // under the front edge of its base
    el.style.left = `${((_v.x + 1) / 2) * r.width}px`;
    el.style.top = `${((1 - _v.y) / 2) * r.height + 8}px`;
  });
}

// ---------- Gemini controls ----------
const GEM_KEY = "dotmesh.gemini";
const gemSaved = (() => { try { return JSON.parse(localStorage.getItem(GEM_KEY)) || {}; } catch { return {}; } })();
const gemBoxes = [...$("gemInputs").querySelectorAll("input")];
gemBoxes.forEach((b) => { b.checked = (gemSaved.inputs || ["photo", "front", "side", "top"]).includes(b.value); });
$("gemAuto").checked = gemSaved.auto ?? true;
const gemInputs = () => gemBoxes.filter((b) => b.checked).map((b) => b.value);
const saveGem = () => localStorage.setItem(GEM_KEY, JSON.stringify({ inputs: gemInputs(), auto: $("gemAuto").checked }));
gemBoxes.forEach((b) => { b.onchange = saveGem; });
$("gemAuto").onchange = saveGem;

$("gemRun").onclick = async () => {
  if (!state.id) return;
  const inputs = gemInputs();
  $("gemRun").disabled = true;
  try {
    const r = await fetch(`/api/runs/${state.id}/gemini`, { method: "POST", headers: { "Content-Type": "application/json" },
                                                           body: JSON.stringify({ inputs }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    log(`Gemini (${inputs.join(" + ") || "words only"}): asking for cross-sections; this takes a minute or two`);
    await refreshVariants();
  } catch (e) {
    log(`Gemini could not start: ${e.message}`, "err");
  } finally {
    setTimeout(() => { $("gemRun").disabled = !state.res || !hasModel(state.res); }, 1200);
  }
};

// ---------- generate + progress ----------
function log(text, cls = "") {
  const li = document.createElement("li");
  li.textContent = text;
  li.className = cls;
  $("log").querySelectorAll("li").forEach((e) => e.classList.remove("last"));
  if (!cls) li.classList.add("last");
  $("log").prepend(li);
  $("log").hidden = $("progressHead").hidden = false;
}

// ---------- reference photo ----------
// Resized in the browser (long side 1600 px, JPEG on white) so a 12 MP phone photo uploads
// fast and always lands under Espresso's 5 MB limit; the server checks it again. A picture
// the browser cannot decode (an iPhone's HEIC, outside Safari) is converted by the server.
const PHOTO_HINT = $("photoHint").textContent;
const PHOTO_NOTE = $("photoNote").textContent;
const HEIC_NAME = /\.(heic|heif)$/i;
const MAX_PHOTOS = 3;
// each { src: JPEG data URL, name, view: "" (the planner decides) | "front" | "side" | "top" }
state.images = [];

// Chrome can leave a HEIC file's type blank, so the name counts too.
const isPicture = (file) => file.type.startsWith("image/") || HEIC_NAME.test(file.name || "");

async function jpegInBrowser(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const k = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * k);
  c.height = Math.round(bmp.height * k);
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; // a transparent product shot becomes white, not black
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}

const readAsDataURL = (file) => new Promise((ok, fail) => {
  const r = new FileReader();
  r.onload = () => ok(r.result);
  r.onerror = () => fail(r.error);
  r.readAsDataURL(file);
});

async function jpegOnServer(file) {
  const r = await fetch("/api/photo", { method: "POST", headers: { "Content-Type": "application/json" },
                                        body: JSON.stringify({ image: await readAsDataURL(file) }) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return (await r.json()).image;
}

async function addPhoto(file) {
  if (!file) return;
  if (!isPicture(file)) { log("That file is not a picture.", "err"); return; }
  if (state.images.length >= MAX_PHOTOS) { log(`Up to ${MAX_PHOTOS} photos: one per side.`, "err"); return; }
  let src;
  try {
    src = await jpegInBrowser(file);
  } catch {
    try {
      log(`Converting ${file.name || "the photo"}: this browser cannot open it`);
      src = await jpegOnServer(file);
    } catch (e) {
      log(`That picture could not be read (${e.message}); try a PNG, JPEG, WebP or HEIC.`, "err");
      return;
    }
  }
  state.images.push({ src, name: file.name || "pasted photo", view: "" });
  renderPhotos();
}

const addPhotos = async (files) => { for (const f of [...(files || [])]) await addPhoto(f); };

// Espresso draws a photo from the photo's own viewpoint, so a straight-on photo of a side it
// cannot draw (a mouse from the front, a stool level from the side) is how that view is made.
function renderPhotos() {
  const opts = [["", "which side? (auto)"], ["front", "front"], ["side", "side (from the right)"], ["top", "top (from above)"]];
  $("photoList").innerHTML = state.images.map((p, i) =>
    `<div class="ph"><img src="${p.src}" alt="photo ${i + 1}"><span title="${esc(p.name)}">Photo ${i + 1}</span>` +
    `<select data-i="${i}">${opts.map(([v, t]) => `<option value="${v}"${p.view === v ? " selected" : ""}>${t}</option>`).join("")}</select>` +
    `<button type="button" class="ghost" data-i="${i}">Remove</button></div>`).join("");
  $("photoList").querySelectorAll("select").forEach((e) => { e.onchange = () => { state.images[+e.dataset.i].view = e.value; }; });
  $("photoList").querySelectorAll("button").forEach((e) => { e.onclick = () => { state.images.splice(+e.dataset.i, 1); renderPhotos(); }; });
  $("photoHint").textContent = state.images.length ? `+ Photo (${state.images.length}/${MAX_PHOTOS})` : PHOTO_HINT;
  $("photoNote").textContent = state.images.length ? "The solid copies this object; words are optional now." : PHOTO_NOTE;
  $("photo").value = "";
}

$("photo").onchange = (e) => addPhotos(e.target.files);
$("photoBox").addEventListener("dragover", (e) => { e.preventDefault(); $("photoBox").classList.add("drag"); });
$("photoBox").addEventListener("dragleave", () => $("photoBox").classList.remove("drag"));
$("photoBox").addEventListener("drop", (e) => {
  e.preventDefault();
  $("photoBox").classList.remove("drag");
  addPhotos(e.dataTransfer.files);
});
document.addEventListener("paste", (e) => {
  const fs = [...(e.clipboardData?.files || [])].filter((x) => x.type.startsWith("image/"));
  if (fs.length) { e.preventDefault(); addPhotos(fs); }
});

async function generate(lineage = null) {
  const description = $("desc").value.trim();
  const n = state.images.length;
  if (!description && !n) return;
  $("go").disabled = true;
  $("log").innerHTML = "";
  if (lineage) log(`Change by voice: ${lineage.change || "new description"}`);
  const photos = n === 1 ? "your photo" : `${n} photos`;
  log(n ? (description ? `“${description}” + ${photos}` : photos) : `“${description}”`);
  const body = { description };
  if (lineage) Object.assign(body, lineage);
  if (n) body.images = state.images.map((p) => ({ image: p.src, view: p.view || null }));
  if (+$("height").value) body.height_mm = +$("height").value;
  if (+$("layerh").value) body.layer_mm = +$("layerh").value;
  if ($("gemAuto").checked) body.gemini_inputs = gemInputs();
  try {
    const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(await r.text());
    const { id } = await r.json();
    if (body.gemini_inputs) state.expect = { id, until: Date.now() + 15 * 60 * 1000 };
    await follow(id);
  } catch (e) {
    log(String(e), "err");
  } finally {
    $("go").disabled = false;
  }
}

// The run pauses at "choose": one drawing per view is offered, and the user picks which one
// the solid is built from. The default (the first drawing that passes every check) is outlined.
function renderChoices(id, ev) {
  const { offers, auto } = ev;
  const more = new Set(ev.more || []);
  const picks = Object.fromEntries(Object.entries(auto).filter(([, i]) => i !== null && i !== undefined));
  const caption = (o) => `${o.from_image ? "traced from your photo" : esc(o.label)} · ` +
    (o.usable ? "passes the checks" : `fails ${esc(o.failed.join(", ") || "the visual check")}` +
      (o.shows && !o.usable ? ` (shows: ${esc(o.shows)})` : ""));
  const views = Object.keys(offers);
  const ready = () => views.every((v) => v in picks) && Object.values(picks).filter((i) => i === -1).length <= 1;
  $("pics").innerHTML = `<p class="pick-intro">Click the drawing each view should be built from. ` +
    `Drawings that failed a check can be picked, but the solid may come out wrong.</p>` +
    views.map((v) => `<div class="pick-view"><h3>${esc(v)} view</h3>` +
      offers[v].map((o) => `<figure class="pick ${o.index === auto[v] ? "on" : ""}" data-view="${esc(v)}" data-index="${o.index}">` +
        (o.png ? `<img src="/runs/${id}/${o.png}" alt="${esc(v)} drawing">` : `<div class="nopic">no picture</div>`) +
        `<figcaption>${caption(o)}</figcaption></figure>`).join("") +
      (ev.leave_out ? `<figure class="pick" data-view="${esc(v)}" data-index="-1">` +
        `<div class="nopic">leave it out: build from the other two views</div></figure>` : "") +
      (more.has(v) ? `<button class="ghost more" data-view="${esc(v)}">Draw another ${esc(v)} view</button>` : "") +
      `</div>`).join("") +
    `<button id="buildPick">Build the solid from these</button>`;
  const sync = () => { $("buildPick").disabled = !ready(); };
  $("pics").querySelectorAll("figure.pick").forEach((f) => f.onclick = () => {
    picks[f.dataset.view] = +f.dataset.index;
    $("pics").querySelectorAll(`figure.pick[data-view="${f.dataset.view}"]`).forEach((x) => x.classList.toggle("on", x === f));
    sync();
  });
  $("pics").querySelectorAll("button.more").forEach((b) => b.onclick = async () => {
    b.disabled = true;
    b.textContent = "Drawing…";
    const r = await fetch(`/api/runs/${id}/more`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ view: b.dataset.view }) });
    if (!r.ok) { log(await r.text(), "err"); b.disabled = false; }
  });
  sync();
  $("buildPick").onclick = async (e) => {
    e.target.disabled = true;
    e.target.textContent = "Building…";
    const r = await fetch(`/api/runs/${id}/choose`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ views: picks }) });
    if (!r.ok) {
      log(await r.text(), "err");
      e.target.disabled = false;
      e.target.textContent = "Build the solid from these";
    }
  };
}

state.following = new Set();
async function follow(id, opts) {
  state.following.add(id);
  try { return await followRun(id, opts); } finally { state.following.delete(id); }
}

async function followRun(id, { reference = true } = {}) {
  setDevRun(id);
  let seen = 0, loaded = false, waits = 0, shownChoice = null;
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
    const last = ev[ev.length - 1];
    if (s.stage === "choose" && last?.offers && last.ts !== shownChoice) {
      shownChoice = last.ts;
      renderChoices(id, last);
    }
    if (s.done && !loaded) {
      loaded = true;
      await refreshRuns();
      await loadRun(id);
      $("play").click();
      if (s.reference || !reference) return;
    } else if (s.done && s.reference) {
      if (state.id === id) { state.res = await (await fetch(`/runs/${id}/result.json`)).json(); renderPanels(state.res); }
      await refreshRuns();
      return;
    }
  }
}

const hasModel = (r) => r.status === "ok" || r.status === "best_effort";

// a run still going (or paused for you to pick drawings) can be picked up again after a reload
const isLive = (r) => r.status === "waiting" || r.status === "running";
const NOTHUMB = { waiting: "Pick drawings", running: "Drawing…", failed: "Failed", interrupted: "Stopped" };

async function refreshRuns() {
  const runs = await (await fetch("/api/runs")).json();
  // dev mode also lists failed and interrupted runs, so their F13 calls can be inspected
  $("runs").innerHTML = runs.filter((r) => state.dev || hasModel(r) || isLive(r)).map((r) => {
    const name = r.description || r.id;
    return `<div class="run${r.id === state.id || r.id === state.devRun ? " sel" : ""}" role="button" tabindex="0" data-id="${r.id}" title="${esc(name)}">` +
      (r.thumb ? `<img src="/runs/${r.id}/${r.thumb}" alt="">`
        : `<div class="nothumb ${esc(r.status || "")}">${NOTHUMB[r.status] || esc(r.status || "No picture")}</div>`) +
      `<div>${state.dev ? `<span class="st ${r.status}">${esc(r.status || "")}</span> ` : ""}${esc(name)}</div></div>`;
  }).join("");
  document.querySelectorAll(".run").forEach((e) => {
    const r = runs.find((x) => x.id === e.dataset.id);
    e.onclick = () => (hasModel(r) ? loadRun(r.id) : isLive(r) ? resumeRun(r) : (showNoModel(r), setDevRun(r.id)));
    e.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); e.onclick(); } };
  });
  return runs;
}

// A run without a model (failed, stopped, or still drawing): clear the last object's panels so
// nothing on screen (downloads, Bambu, layers) belongs to a different run.
function showNoModel(r) {
  clearTimeout(state.varTimer);
  setPlaying(false);
  clearScene();
  state.cmp.visible = false;
  $("cmplabels").innerHTML = "";
  Object.assign(state, { id: null, res: null, man: null, model: null, variants: [], cmpKey: "" });
  document.querySelector("aside.right").classList.add("nomodel");
  const what = { waiting: "Waiting for you to pick drawings", running: "Still drawing", failed: "Failed: no model",
    interrupted: "Stopped before it finished: no model" }[r.status] || "No model";
  $("title").innerHTML = `<b>${esc(r.description || r.id)}</b>${what}`;
  $("empty").style.display = "";
  $("empty").textContent = r.status === "waiting" ? "Pick the drawing for each view on the right, then build the solid."
    : r.status === "running" ? "The solid appears here when the drawings are done."
    : "This run has no model. Its F13 calls are in dev mode.";
  for (const k of ["pics", "dl", "bambu", "cmp", "meta"]) $(k).innerHTML = "";
  $("layersvg").innerHTML = "";
  $("layerinfo").textContent = "No layers yet.";
  $("editBtn").hidden = true;
  $("talkChange").disabled = $("gemRun").disabled = true;
  document.querySelectorAll(".run").forEach((e) => e.classList.toggle("sel", e.dataset.id === r.id));
}

async function resumeRun(r) {
  showNoModel(r);
  if (!state.following.has(r.id)) { follow(r.id); return; }
  // already followed (this tab started it): put its choice back on screen
  const s = await (await fetch(`/api/runs/${r.id}/status`)).json();
  const last = (s.events || []).at(-1);
  if (s.stage === "choose" && last?.offers) renderChoices(r.id, last);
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
    const fromParts = state.res?.volume?.method?.startsWith("parts");
    const unchecked = c.tag?.startsWith("round trip")
      ? `<div class="kv">Espresso's drawing of the 3D model, compared with its drawing of your photo (gate G15).</div>`
      : !ev && c.state === "done" && c.tag && !c.tag.startsWith("reference")
      ? `<div class="kv">Not checked: another wording for this view was accepted first.</div>`
      : c.tag?.startsWith("reference") ? `<div class="kv">${fromParts ? "The shape was built from this drawing: parts fitted to its faces." : "Shown in the viewer only; never used for the shape."}</div>` : "";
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
  setTalk(btn, "Stop and use", "rec");
  (mode === "change" ? $("talkDescribe") : $("talkChange")).disabled = true;
}

async function finishRecording() {
  const r = recording;
  if (!r) return;
  recording = null;
  setTalk(r.btn, "Reading…", "busy");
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


// ---------- view editor: the view cube, the drawings on its faces, their parts ----------
// Faces in BoxGeometry material order (+x, -x, +y, -y, +z, -z). The cube's front (+z) faces
// the viewer, so each face shows its drawing as seen from outside: the right face's image
// right is the back, the top face's image up is the back, as in the pipeline's frames.
const FACES = ["right", "left", "top", "bottom", "front", "back"];
const FACE_VIEW = { front: "front", back: "front", right: "side", left: "side", top: "top", bottom: "top" };
const OPP = { front: "back", back: "front", right: "left", left: "right", top: "bottom", bottom: "top" };
const ed = { run: null, drawings: [], faces: {}, rot: {}, selFace: "front", sel: null, imgCache: new Map(), need: [] };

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
cubeScene.add(new THREE.LineSegments(new THREE.EdgesGeometry(cube.geometry), new THREE.LineBasicMaterial({ color: 0x3d6a5d })));  // mat line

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
  const vb = (root.getAttribute("viewBox") || "0 0 1024 1024").split(/[ ,]+/).map(Number);
  root.setAttribute("width", vb[2]); root.setAttribute("height", vb[3]);
  return new XMLSerializer().serializeToString(root);
}

function drawingImage(d) {
  const key = d.src + "|" + d.rev + "|" + [...d.drop].sort().join(",");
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
  g.fillStyle = d ? "#ffffff" : "#24493f"; // an empty face is bare cutting mat
  g.fillRect(0, 0, 512, 512);
  if (d) {
    try {
      const img = await drawingImage(d);
      const turn = ed.rot[face] || 0; // clockwise, a quarter turn at a time
      const [iw, ih] = turn % 180 ? [img.height, img.width] : [img.width, img.height];
      const k = Math.min(440 / iw, 400 / ih);
      g.save();
      g.translate(256, 276); // the middle of the drawing's box below the face's name
      g.rotate(turn * Math.PI / 180);
      g.drawImage(img, -img.width * k / 2, -img.height * k / 2, img.width * k, img.height * k);
      g.restore();
    } catch { /* a broken drawing leaves the face white */ }
  }
  g.font = "600 40px Archivo, system-ui, sans-serif";
  g.fillStyle = d ? "#56635d" : "#b9cfc6";
  g.fillText(face.toUpperCase(), 24, 56);
  if (!d) {
    g.font = "28px Archivo, system-ui, sans-serif";
    g.fillText(ed.need.includes(face) || ed.need.includes(OPP[face]) ? "needs a drawing" : "empty", 24, 280);
  }
  if (face === ed.selFace) {
    g.strokeStyle = "#e0241b"; g.lineWidth = 22; g.strokeRect(11, 11, 490, 490); // laser-cut red, as for the layer in hand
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
  ed.drawings = data.drawings.map((d, i) => ({ ...d, text: texts[i], original: texts[i], drop: new Set(d.drop), rev: 0, edited: false }));
  ed.faces = { ...data.faces };
  ed.rot = { ...(data.rotations || {}) }; // face -> clockwise degrees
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
    (ed.faces[f] && ed.rot[f] ? `<small class="turn"> ⟳${ed.rot[f]}°</small>` : "") +
    (ed.faces[f] ? `<span class="fx" data-clear="${f}" title="Remove the drawing from the ${f} face">×</span>` : "") + `</button>`).join("");
  const d = ed.drawings.find((x) => x.src === ed.faces[ed.selFace]);
  $("faceinfo").innerHTML = `<div><b>${ed.selFace}</b> face → the ${FACE_VIEW[ed.selFace]} view` +
    (["back", "left", "bottom"].includes(ed.selFace) ? ` (mirrored onto it)` : "") + `</div>` +
    `<div>${d ? `Drawing: <b>${esc(d.label)}</b>${d.edited ? " (source edited)" : ""}` : "No drawing on this face."}</div>` +
    (d ? `<div class="turnbar"><button data-act="rotl" title="Turn the drawing on this face a quarter turn to the left">⟲ Turn left</button>` +
      `<button data-act="rotr" title="Turn the drawing on this face a quarter turn to the right">⟳ Turn right</button>` +
      `<span>${ed.rot[ed.selFace] ? `turned ${ed.rot[ed.selFace]}° clockwise` : "as drawn"}</span>` +
      (ed.rot[ed.selFace] ? `<button data-act="rot0">Reset</button>` : "") + `</div>` : "") +
    `<div class="links">${d ? `<button data-act="clear">Clear this face</button><button data-act="all">Copy to every face</button>` : ""}` +
    (Object.keys(ed.faces).length ? `<button data-act="clearall">Clear all faces</button>` : "") +
    (ed.faces[OPP[ed.selFace]] && ed.faces[OPP[ed.selFace]] !== ed.faces[ed.selFace]
      ? `<button data-act="copyopp">Copy the ${OPP[ed.selFace]} face's drawing here</button>` : "") + `</div>` +
    `<div class="gen"><input id="genNote" placeholder="optional note for Gemini, e.g. show all three legs" value="${esc(ed.note || "")}">` +
    `<button data-act="gen"${ed.genBusy ? " disabled" : ""}>${ed.genBusy ? `Generating the ${esc(ed.genBusy)} face…` : `Generate the ${ed.selFace} face with Gemini`}</button></div>` +
    `<div style="margin-top:8px">Drag the cube to turn it; click a face to pick it, right-click a face to empty it. Turn a face's drawing with ⟲ and ⟳ when it lies on its side. Back, left and bottom are mirrored onto front, right and top. ` +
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
  root.removeAttribute("width"); root.removeAttribute("height");
  $("partsvg").replaceChildren(root);
  const byRule = new Set(d.parts.filter((p) => p.dropped).map((p) => p.id));
  $("partlist").innerHTML = parts.length ? parts.map((p) =>
    `<li data-id="${esc(p.id)}" class="${d.drop.has(p.id) ? "off" : ""}"><input type="checkbox"${d.drop.has(p.id) ? "" : " checked"}>` +
    `<span>${esc(p.name)}</span><small>${byRule.has(p.id) ? "dropped by name · " : ""}${esc(p.id)}</small></li>`).join("")
    : `<li>No named parts in this drawing: edit the source to remove shapes.</li>`;
  if (!$("srcbox").open || $("svgsrc").dataset.src !== d.src) { $("svgsrc").value = d.text; $("svgsrc").dataset.src = d.src; }
}

function togglePart(id) {
  const d = ed.drawings.find((x) => x.src === ed.sel);
  if (!d) return;
  d.drop.has(id) ? d.drop.delete(id) : d.drop.add(id);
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
  if (clear) { delete ed.faces[clear]; delete ed.rot[clear]; renderEditor(); return; }
  const f = e.target.closest("button[data-face]")?.dataset.face;
  if (f) { ed.selFace = f; if (ed.faces[f]) ed.sel = ed.faces[f]; aimCube(f); renderEditor(); }
};
$("faceinfo").addEventListener("input", (e) => { if (e.target.id === "genNote") ed.note = e.target.value; });
$("faceinfo").onclick = (e) => {
  const act = e.target.closest("button[data-act]")?.dataset.act;
  const f0 = ed.selFace;
  if (act === "rotl" || act === "rotr") ed.rot[f0] = ((ed.rot[f0] || 0) + (act === "rotr" ? 90 : 270)) % 360;
  if (act === "rot0") delete ed.rot[f0];
  if (act === "clear") { delete ed.faces[f0]; delete ed.rot[f0]; }
  if (act === "clearall") { ed.faces = {}; ed.rot = {}; }
  if (act === "copyopp") { ed.faces[f0] = ed.faces[OPP[f0]]; ed.rot[f0] = ed.rot[OPP[f0]] || 0; }
  if (act === "all") for (const f of FACES) { ed.faces[f] = ed.faces[f0]; ed.rot[f] = ed.rot[f0] || 0; }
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
    ed.drawings.push({ ...j, text, original: text, drop: new Set(j.drop), rev: 0, edited: false });
    ed.faces[face] = j.src;
    delete ed.rot[face];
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
  if (unface) { delete ed.faces[unface]; delete ed.rot[unface]; renderEditor(); return; }
  const src = e.target.closest(".dcard")?.dataset.src;
  if (!src) return;
  if (ed.faces[ed.selFace] === src) delete ed.faces[ed.selFace]; // clicked again: off this face
  else ed.faces[ed.selFace] = src; // any drawing on any face, as many faces as wanted
  delete ed.rot[ed.selFace];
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
  delete ed.rot[f];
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
    const rotate = ed.rot[face] || 0;
    return d.edited ? { face, svg: d.text, drop: [...d.drop], rotate } : { face, src, drop: [...d.drop], rotate };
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
    if (a.k >= state.plates.length + 1) setPlaying(false);
  }
  if (state.man) layoutPlates(now);
  placeCompareLabels();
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

// drawings open full size on click (not while picking views in the editor)
$("pics").addEventListener("click", (e) => {
  const f = e.target.closest("figure");
  if (!f || f.classList.contains("pick")) return;
  const img = f.querySelector("img");
  if (!img) return;
  const z = $("zoom");
  z.querySelector("img").src = img.src;
  z.querySelector("figcaption").textContent = f.querySelector("figcaption")?.textContent || "";
  z.hidden = false;
});
$("zoom").onclick = () => { $("zoom").hidden = true; };
addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!$("zoom").hidden) $("zoom").hidden = true;
  else if (document.body.classList.contains("editing") && e.target.tagName !== "TEXTAREA") $("edClose").click();
});
