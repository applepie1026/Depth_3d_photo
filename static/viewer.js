/**
 * 3D Photo Interactive Viewer — Three.js
 *
 * Camera model (matching output_3d_photo):
 *   Camera at origin, mesh in front (z<0), x/y centered.
 *   Mouse drag → camera translation (depth parallax)
 *   Scroll → dolly zoom (FOV)
 */

let sc, cam, rdr, mesh;
let origFov=53, origW=1, origH=1;
let tTx=0,tTy=0, cTx=0,cTy=0, tFov=53, cFov=53;
let drag=false, pmx=0,pmy=0;
let rdy=false;
let mcx=0,mcy=0,mcz=0;   // mesh center
let planeW=1;            // dolly plane width
let baseDist=1;          // 基准距离 (camera → mesh center)
let scrollTz=0;          // 滚轮累积z位移
// 对齐 argument.yml 范围, 但用软钳位(smoothclamp)避免硬边界黑边
const MAX_T=0.012;       // 鼠标平移范围 (原0.015, 留余量防黑边)
const Z_SHIFT=0.022;     // 滚轮z范围   (原0.025, 留余量)
// 软钳位: 接近极限时渐变压缩, 永远不会突然超出
function smoothclamp(v,limit){const a=Math.abs(v);if(a<limit*0.7)return v;const r=a/limit;return Math.sign(v)*limit*(0.7+0.3*Math.tanh((r-0.7)/0.3));}

// DOM
const $frame=document.getElementById('frame');
const $wrap=document.getElementById('canvas-wrap');
const $pkr=document.getElementById('picker');
const $ld=document.getElementById('loading');
const $tb=document.getElementById('topbar');
const $bb=document.getElementById('bottombar');
const $btn=document.getElementById('obtn');

// ── PLY list ──
fetch('/api/list').then(r=>r.json()).then(fs=>{
  const s=document.getElementById('ps');s.innerHTML='';
  if(!fs.length){s.innerHTML='<option>No PLY</option>';return;}
  fs.forEach(f=>{const o=document.createElement('option');o.value=f.id;o.textContent=f.name;s.appendChild(o);});
  $btn.disabled=false;$btn.textContent='Open';
}).catch(()=>{document.getElementById('ps').innerHTML='<option>Connection failed</option>';});

// ── Init Three.js ──
function init3(W,H){
  if(rdy)return;
  sc=new THREE.Scene();sc.background=new THREE.Color(0x181818);
  cam=new THREE.PerspectiveCamera(53,W/H,0.1,200);
  cam.position.set(0,0,0);
  rdr=new THREE.WebGLRenderer({antialias:true});
  rdr.outputColorSpace=THREE.SRGBColorSpace;
  rdr.setPixelRatio(Math.max(window.devicePixelRatio,4));     // 4x超采样模拟视频管线
  rdr.setSize(W,H,false);
  if($wrap)$wrap.appendChild(rdr.domElement);

  // Events
  rdr.domElement.addEventListener('pointerdown',e=>{drag=true;pmx=e.clientX;pmy=e.clientY;});
  rdr.domElement.addEventListener('pointermove',e=>{
    if(!drag)return;
    tTx-=(e.clientX-pmx)*0.00015;tTy+=(e.clientY-pmy)*0.00015;
    tTx=smoothclamp(tTx,MAX_T);tTy=smoothclamp(tTy,MAX_T);
    pmx=e.clientX;pmy=e.clientY;
  });
  window.addEventListener('pointerup',()=>{drag=false;});
  // 滚轮 → 相机z位移 ±Z_SHIFT (对齐argument.yml), FOV自动dolly补偿
  rdr.domElement.addEventListener('wheel',e=>{e.preventDefault();
    scrollTz-=e.deltaY*0.0002;
    scrollTz=smoothclamp(scrollTz,Z_SHIFT);
    const dist=baseDist-scrollTz;
    tFov=2*Math.atan(planeW/dist)*180/Math.PI;
  },{passive:false});
  window.addEventListener('keydown',e=>{if(e.key==='r'||e.key==='R')resetV();});
  window.addEventListener('resize',()=>{
    if(!rdr||!origW||!origH)return;
    const barH=28+22;
    const fw=$frame.clientWidth,fh=$frame.clientHeight-barH;
    const plyAsp=origW/origH;
    let cw,ch;
    if(fw/fh>plyAsp){ch=fh;cw=ch*plyAsp;}else{cw=fw;ch=cw/plyAsp;}
    rdr.setSize(cw,ch,false);cam.aspect=cw/ch;cam.updateProjectionMatrix();
    rdr.domElement.style.width=cw+'px';rdr.domElement.style.height=ch+'px';
  });
  rdy=true;loop();
}

// ── Load PLY ──
function loadPLY(){
  const s=document.getElementById('ps'),id=s.value;if(!id)return;
  if(!$ld){alert('UI error: loading element not found');return;}
  $ld.style.display='block';$ld.textContent='Loading model...';
  console.log('Fetching:',id);
  const t0=performance.now();
  fetch('/api/ply?id='+encodeURIComponent(id))
    .then(r=>{if(!r.ok)throw Error('HTTP '+r.status);return r.arrayBuffer();})
    .then(buf=>{
      console.log(`Downloaded ${(buf.byteLength/1048576).toFixed(1)}MB in ${((performance.now()-t0)/1000).toFixed(1)}s`);
      build(buf);
      if($pkr)$pkr.style.display='none';
      if($ld)$ld.style.display='none';
      if($tb)$tb.style.display='flex';
      if($bb)$bb.style.display='flex';
      const pn=document.getElementById('pn');if(pn)pn.textContent=s.options[s.selectedIndex].text;
      if(rdr&&rdr.domElement)rdr.domElement.style.cursor='grab';
    })
    .catch(e=>{
      console.error(e);
      if($ld){$ld.style.display='none';$ld.textContent='Loading...';}
      alert('Load failed: '+e.message);
    });
}

// ── Build mesh ──
function build(buf){
  const hd=new Int32Array(buf,0,2);const H=hd[0],W=hd[1];
  const fv=new Float32Array(buf,8,2);const vFov=fv[1];
  const cn=new Int32Array(buf,16,2);const Nv=cn[0],Nf=cn[1];
  origFov=Math.round(vFov*180/Math.PI);origW=W;origH=H;tFov=origFov;

  const V=new Float32Array(buf,24,Nv*3);
  const C=new Uint8Array(buf,24+Nv*12,Nv*3);
  let fo=24+Nv*12+Nv*3;fo=Math.ceil(fo/4)*4;
  const F=new Uint32Array(buf,fo,Nf*3);

  // Compute mesh geometric center (for camera lookAt)
  mcx=0;mcy=0;mcz=0;
  for(let i=0;i<Nv;i++){mcx+=V[i*3];mcy+=V[i*3+1];mcz+=V[i*3+2];}
  mcx/=Nv;mcy/=Nv;mcz/=Nv;
  // Dolly zoom 参数 (对齐 argument.yml: planeW & z_shift)
  baseDist = Math.abs(mcz);  // 初始 camera→mesh 距离
  planeW = Math.tan(origFov * Math.PI / 360) * baseDist;
  console.log(`Mesh z=${mcz.toFixed(2)} dist=${baseDist.toFixed(2)} planeW=${planeW.toFixed(3)}`);

  init3(W,H);
  cam.fov=origFov;cam.aspect=W/H;cam.updateProjectionMatrix();

  // 固定手机框: canvas 在框内等比缩放, 留黑边
  const barH=28+22;
  const fw=$frame.clientWidth;
  const fh=$frame.clientHeight-barH;
  const plyAsp=W/Math.max(H,1);
  let cw,ch;
  if(fw/fh>plyAsp){ch=fh;cw=ch*plyAsp;}else{cw=fw;ch=cw/plyAsp;}
  rdr.setSize(cw,ch,false);
  cam.aspect=cw/ch;cam.updateProjectionMatrix();
  rdr.domElement.style.width=cw+'px';rdr.domElement.style.height=ch+'px';
  rdr.domElement.style.display='block';

  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(V,3));
  g.setAttribute('color',new THREE.BufferAttribute(C,3,true));
  g.setIndex(new THREE.BufferAttribute(F,1));
  g.computeVertexNormals();

  if(mesh){sc.remove(mesh);mesh.geometry.dispose();mesh.material.dispose();}
  mesh=new THREE.Mesh(g,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide}));
  sc.add(mesh);

  resetV();
  document.getElementById('fv').textContent=origFov;
}

// ── Reset ──
function resetV(){tTx=0;tTy=0;cTx=0;cTy=0;scrollTz=0;tFov=origFov;cFov=origFov;
  if(cam){cam.fov=origFov;cam.updateProjectionMatrix();cam.position.set(0,0,0);}}

// ── Render loop ──
function loop(){
  requestAnimationFrame(loop);
  if(!mesh||!cam||!rdr)return;
  cTx+=(tTx-cTx)*0.10;cTy+=(tTy-cTy)*0.10;cFov+=(tFov-cFov)*0.12;
  cam.fov=cFov;cam.updateProjectionMatrix();
  // z由FOV+dolly公式决定: distance = planeW/tan(FOV/2), cameraZ = mcz + distance
  const dist=planeW/Math.tan(cFov*Math.PI/360);
  cam.position.set(cTx, cTy, mcz+dist);
  cam.rotation.set(0, 0, 0);
  document.getElementById('txv').textContent=(cTx/MAX_T*100).toFixed(0)+'%';
  document.getElementById('tyv').textContent=(cTy/MAX_T*100).toFixed(0)+'%';
  document.getElementById('fv').textContent=Math.round(cam.fov);
  rdr.render(sc,cam);
}
