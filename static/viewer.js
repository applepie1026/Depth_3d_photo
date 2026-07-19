/**
 * 3D Photo Interactive Viewer — Three.js (MSAA + SSAA)
 *
 * 抗锯齿策略: MSAA (硬件) + 高倍 SSAA (超采样), 管线简单可靠
 */

import * as THREE from 'three';

let sc, cam, rdr, mesh;
let origFov = 53, origW = 1, origH = 1;
let tTx = 0, tTy = 0, cTx = 0, cTy = 0, tFov = 53, cFov = 53;
let drag = false, pmx = 0, pmy = 0;
let rdy = false;
let mcx = 0, mcy = 0, mcz = 0;
let planeW = 1, baseDist = 1, scrollTz = 0;

const MAX_T = 0.015, Z_SHIFT = 0.022;

function smoothclamp(v, limit) {
  const a = Math.abs(v);
  if (a < limit * 0.7) return v;
  return Math.sign(v) * limit * (0.7 + 0.3 * Math.tanh((a / limit - 0.7) / 0.3));
}

// DOM
const $frame = document.getElementById('frame');
const $wrap = document.getElementById('canvas-wrap');
const $pkr = document.getElementById('picker');
const $ld = document.getElementById('loading');
const $tb = document.getElementById('topbar');
const $bb = document.getElementById('bottombar');
const $btn = document.getElementById('obtn');
const $resetBtn = document.getElementById('resetBtn');
const $backBtn = document.getElementById('backBtn');

if ($resetBtn) $resetBtn.addEventListener('click', resetV);
if ($backBtn) $backBtn.addEventListener('click', () => location.reload());
if ($btn) $btn.addEventListener('click', loadPLY);

// ── PLY list ──
fetch('/api/list').then(r => r.json()).then(fs => {
  const s = document.getElementById('ps'); s.innerHTML = '';
  if (!fs.length) { s.innerHTML = '<option>No PLY</option>'; return; }
  fs.forEach(f => { const o = document.createElement('option'); o.value = f.id; o.textContent = f.name; s.appendChild(o); });
  $btn.disabled = false; $btn.textContent = 'Open';
}).catch(() => { document.getElementById('ps').innerHTML = '<option>Connection failed</option>'; });

// ── Init ──
function init3(W, H) {
  if (rdy) return;
  sc = new THREE.Scene();
  sc.background = new THREE.Color(0x181818);
  cam = new THREE.PerspectiveCamera(53, W / H, 0.1, 200);
  cam.position.set(0, 0, 0);

  // 高倍 SSAA: 1x屏=3x, 2x屏=3x, 3x屏=3x — 足够压制几何锯齿
  const dpr = Math.max(window.devicePixelRatio, 3);
  rdr = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  rdr.outputColorSpace = THREE.SRGBColorSpace;
  rdr.setPixelRatio(dpr);
  rdr.setSize(W, H, false);
  if ($wrap) $wrap.appendChild(rdr.domElement);

  // Events
  rdr.domElement.addEventListener('pointerdown', e => { drag = true; pmx = e.clientX; pmy = e.clientY; });
  rdr.domElement.addEventListener('pointermove', e => {
    if (!drag) return;
    tTx -= (e.clientX - pmx) * 0.00015; tTy += (e.clientY - pmy) * 0.00015;
    tTx = smoothclamp(tTx, MAX_T); tTy = smoothclamp(tTy, MAX_T);
    pmx = e.clientX; pmy = e.clientY;
  });
  window.addEventListener('pointerup', () => { drag = false; });
  rdr.domElement.addEventListener('wheel', e => {
    e.preventDefault();
    scrollTz -= e.deltaY * 0.0002;
    scrollTz = smoothclamp(scrollTz, Z_SHIFT);
    tFov = 2 * Math.atan(planeW / (baseDist - scrollTz)) * 180 / Math.PI;
  }, { passive: false });
  window.addEventListener('keydown', e => { if (e.key === 'r' || e.key === 'R') resetV(); });
  window.addEventListener('resize', () => {
    if (!rdr || !origW || !origH) return;
    const barH = 28 + 22;
    const fw = $frame.clientWidth, fh = $frame.clientHeight - barH;
    const plyAsp = origW / origH;
    let cw, ch;
    if (fw / fh > plyAsp) { ch = fh; cw = ch * plyAsp; } else { cw = fw; ch = cw / plyAsp; }
    rdr.setSize(cw, ch, false);
    cam.aspect = cw / ch; cam.updateProjectionMatrix();
    rdr.domElement.style.width = cw + 'px'; rdr.domElement.style.height = ch + 'px';
  });

  rdy = true; loop();
}

// ── Load PLY ──
function loadPLY() {
  const s = document.getElementById('ps'), id = s.value; if (!id) return;
  if (!$ld) return;
  $ld.style.display = 'block'; $ld.textContent = 'Loading model...';
  fetch('/api/ply?id=' + encodeURIComponent(id))
    .then(r => { if (!r.ok) throw Error('HTTP ' + r.status); return r.arrayBuffer(); })
    .then(buf => {
      build(buf);
      if ($pkr) $pkr.style.display = 'none'; if ($ld) $ld.style.display = 'none';
      if ($tb) $tb.style.display = 'flex'; if ($bb) $bb.style.display = 'flex';
      const pn = document.getElementById('pn'); if (pn) pn.textContent = s.options[s.selectedIndex].text;
      if (rdr && rdr.domElement) rdr.domElement.style.cursor = 'grab';
    })
    .catch(e => {
      console.error(e); if ($ld) $ld.style.display = 'none';
      alert('Load failed: ' + e.message);
    });
}

// ── Build mesh ──
function build(buf) {
  const hd = new Int32Array(buf, 0, 2); const H = hd[0], W = hd[1];
  const fv = new Float32Array(buf, 8, 2); const vFov = fv[1];
  const cn = new Int32Array(buf, 16, 2); const Nv = cn[0], Nf = cn[1];
  origFov = Math.round(vFov * 180 / Math.PI); origW = W; origH = H; tFov = origFov;

  const V = new Float32Array(buf, 24, Nv * 3);
  const C = new Uint8Array(buf, 24 + Nv * 12, Nv * 3);
  let fo = 24 + Nv * 12 + Nv * 3; fo = Math.ceil(fo / 4) * 4;
  const F = new Uint32Array(buf, fo, Nf * 3);

  mcx = 0; mcy = 0; mcz = 0;
  for (let i = 0; i < Nv; i++) { mcx += V[i*3]; mcy += V[i*3+1]; mcz += V[i*3+2]; }
  mcx /= Nv; mcy /= Nv; mcz /= Nv;
  baseDist = Math.abs(mcz);
  planeW = Math.tan(origFov * Math.PI / 360) * baseDist;

  init3(W, H);
  cam.fov = origFov; cam.aspect = W / H; cam.updateProjectionMatrix();

  const barH = 28 + 22;
  const fw = $frame.clientWidth, fh = $frame.clientHeight - barH;
  const plyAsp = W / Math.max(H, 1);
  let cw, ch;
  if (fw / fh > plyAsp) { ch = fh; cw = ch * plyAsp; } else { cw = fw; ch = cw / plyAsp; }
  rdr.setSize(cw, ch, false);
  cam.aspect = cw / ch; cam.updateProjectionMatrix();
  rdr.domElement.style.width = cw + 'px'; rdr.domElement.style.height = ch + 'px';
  rdr.domElement.style.display = 'block';

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(V, 3));
  g.setAttribute('color', new THREE.BufferAttribute(C, 3, true));
  g.setIndex(new THREE.BufferAttribute(F, 1));
  g.computeVertexNormals();

  if (mesh) { sc.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
  mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  sc.add(mesh);
  resetV();
  document.getElementById('fv').textContent = origFov;
}

function resetV() {
  tTx = 0; tTy = 0; cTx = 0; cTy = 0; scrollTz = 0; tFov = origFov; cFov = origFov;
  if (cam) { cam.fov = origFov; cam.updateProjectionMatrix(); cam.position.set(0, 0, 0); }
}

// ── Render loop ──
function loop() {
  requestAnimationFrame(loop);
  if (!mesh || !cam || !rdr) return;
  cTx += (tTx - cTx) * 0.10; cTy += (tTy - cTy) * 0.10; cFov += (tFov - cFov) * 0.12;
  cam.fov = cFov; cam.updateProjectionMatrix();
  cam.position.set(cTx, cTy, mcz + planeW / Math.tan(cFov * Math.PI / 360));
  cam.rotation.set(0, 0, 0);
  rdr.render(sc, cam);
  document.getElementById('txv').textContent = (cTx / MAX_T * 100).toFixed(0) + '%';
  document.getElementById('tyv').textContent = (cTy / MAX_T * 100).toFixed(0) + '%';
  document.getElementById('fv').textContent = Math.round(cam.fov);
}
