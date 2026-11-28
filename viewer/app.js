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
  const figs = Object.entries(res.views).map(([v, info]) =>
    `<figure><img src="/runs/${res.id}/${info.png}" alt="${v} view"><figcaption>${v} view (used for the shape)</figcaption></figure>`);
  if (res.reference) figs.push(`<figure><img src="/runs/${res.id}/${res.reference}" alt="reference"><figcaption>reference picture</figcaption></figure>`);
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

async function generate() {
  const description = $("desc").value.trim();
  if (!description) return;
  $("go").disabled = true;
  $("log").innerHTML = "";
  log(`“${description}”`);
  const body = { description };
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

async function refreshRuns() {
  const runs = await (await fetch("/api/runs")).json();
  $("runs").innerHTML = runs.filter((r) => r.status === "ok" || r.status === "best_effort").map((r) =>
    `<div class="run" data-id="${r.id}">${r.thumb ? `<img src="/runs/${r.id}/${r.thumb}" alt="">` : ""}<div>${esc(r.description || r.id)}</div></div>`).join("");
  document.querySelectorAll(".run").forEach((e) => { e.onclick = () => loadRun(e.dataset.id); });
  return runs;
}

function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

$("go").onclick = generate;
$("desc").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate(); });
$("ideas").innerHTML = IDEAS.map((i) => `<span class="chip">${i}</span>`).join("");
$("ideas").querySelectorAll(".chip").forEach((c) => { c.onclick = () => { $("desc").value = c.textContent; }; });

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

refreshRuns().then((runs) => {
  const first = runs.find((r) => r.status === "ok" || r.status === "best_effort");
  if (first) loadRun(first.id);
});
