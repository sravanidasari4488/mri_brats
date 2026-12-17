// Landing-page hero: a real brain surface, not an illustration.
// The meshes come from the app's own pipeline: SegResNet tumor mask and SynthSeg cortex of the public
// BraTS 2020 case BraTS20_Training_002, decimated to a small file (hero_brain.glb).
// Falls back to the static screenshot if WebGL or the file is unavailable.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const host = document.getElementById("brain");
const MM = 100; // the file stores metres * 0.01; scale back to millimetres

async function start(el) {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.2;
  renderer.localClippingEnabled = true;
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 2000);
  camera.position.set(0, 18, 430);
  scene.add(new THREE.HemisphereLight(0xcfe9ff, 0x2b2466, 1.0));
  const key = new THREE.DirectionalLight(0xeaf6ff, 2.3);
  key.position.set(-160, 220, 220);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x8b7bff, 2.2);
  rim.position.set(200, 60, -240);
  scene.add(rim);

  const gltf = await new GLTFLoader().loadAsync("/static/hero_brain.glb");
  const brain = gltf.scene;
  brain.scale.setScalar(MM);

  // A plane that sweeps bottom to top: the scan reveals the brain.
  const sweep = new THREE.Plane(new THREE.Vector3(0, -1, 0), -80);
  // Holographic tissue: translucent body, bright rim on every fold, reveal sweep by world height.
  const holoMats = [];
  const holo = (low, high, rimColor, strength, opacity) => {
    const m = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.FrontSide,
      uniforms: {
        uLow: { value: new THREE.Color(low) }, uHigh: { value: new THREE.Color(high) }, uRim: { value: new THREE.Color(rimColor) },
        uStrength: { value: strength }, uOpacity: { value: opacity }, uClip: { value: -80 },
      },
      vertexShader: `
        varying vec3 vN; varying vec3 vV; varying float vH; varying float vWY;
        void main(){
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vN = normalize(normalMatrix * normal);
          vV = normalize(-mv.xyz);
          vWY = (modelMatrix * vec4(position, 1.0)).y;
          vH = clamp((vWY + 58.0) / 116.0, 0.0, 1.0);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        varying vec3 vN; varying vec3 vV; varying float vH; varying float vWY;
        uniform vec3 uLow; uniform vec3 uHigh; uniform vec3 uRim;
        uniform float uStrength; uniform float uOpacity; uniform float uClip;
        void main(){
          if (vWY > uClip) discard;
          vec3 n = normalize(vN);
          float ndv = abs(dot(n, normalize(vV)));
          float fres = pow(1.0 - ndv, 2.0);
          float edge = pow(1.0 - ndv, 5.0);
          float lit = 0.22 + 0.34 * max(dot(n, normalize(vec3(-0.4, 0.8, 0.6))), 0.0);
          vec3 body = mix(uLow, uHigh, vH);
          vec3 col = body * (lit + fres * uStrength) + uRim * edge * 1.5;
          gl_FragColor = vec4(col, uOpacity * (0.22 + 0.78 * fres + lit * 0.35));
        }`,
    });
    holoMats.push(m);
    return m;
  };
  const materials = {
    cortex_l: holo(0x4a34e0, 0x6fb0ff, 0xbfeaff, 1.9, 0.95),
    cortex_r: holo(0x4a34e0, 0x6fb0ff, 0xbfeaff, 1.9, 0.95),
    cereb_l: holo(0x3a2fd0, 0x4aa8ff, 0xa9d8ff, 1.6, 0.8),
    cereb_r: holo(0x3a2fd0, 0x4aa8ff, 0xa9d8ff, 1.6, 0.8),
    edema: new THREE.MeshBasicMaterial({ color: 0xb58cff, transparent: true, opacity: 0.34, depthWrite: false, blending: THREE.AdditiveBlending, clippingPlanes: [sweep] }),
    necrosis: new THREE.MeshStandardMaterial({ color: 0x2a1060, emissive: 0x6a3cff, emissiveIntensity: 0.9, roughness: 0.4, clippingPlanes: [sweep] }),
    enhancing: new THREE.MeshStandardMaterial({ color: 0xff4fa0, emissive: 0xff3d94, emissiveIntensity: 1.1, roughness: 0.35, transparent: true, opacity: 0.92, clippingPlanes: [sweep] }),
  };
  const order = { cortex_l: 1, cortex_r: 1, cereb_l: 0, cereb_r: 0, edema: 4, necrosis: 2, enhancing: 3 };
  const tumorMats = [];
  let tumorCenter = null;
  brain.traverse((o) => {
    if (!o.isMesh) return;
    const name = o.name || o.parent?.name;
    const mat = materials[name];
    if (!mat) { o.visible = false; return; }
    o.material = mat;
    o.renderOrder = order[name] ?? 0;
    o.geometry.computeVertexNormals();
    if (name === "edema") {
      o.geometry.computeBoundingBox();
      tumorCenter = o.geometry.boundingBox.getCenter(new THREE.Vector3()).multiplyScalar(MM);
    }
    if (order[name] >= 2) tumorMats.push([mat, mat.opacity]);
  });

  const group = new THREE.Group();
  group.add(brain);
  const warm = new THREE.PointLight(0xff5fa8, 0, 400, 1.6);
  if (tumorCenter) warm.position.copy(tumorCenter);
  group.add(warm);
  scene.add(group);

  // drifting particles
  const n = 600, pts = new Float32Array(n * 3), col = new Float32Array(n * 3);
  const cs = [new THREE.Color(0x35e0c4), new THREE.Color(0x8b7bff), new THREE.Color(0xff5fa8)];
  for (let i = 0; i < n; i++) {
    const r = 170 + Math.random() * 280, a = Math.random() * Math.PI * 2, b = Math.acos(2 * Math.random() - 1);
    pts.set([r * Math.sin(b) * Math.cos(a), r * Math.cos(b) * 0.8, r * Math.sin(b) * Math.sin(a)], i * 3);
    const c = cs[Math.random() < 0.15 ? 2 : Math.random() < 0.5 ? 0 : 1];
    col.set([c.r, c.g, c.b], i * 3);
  }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(pts, 3));
  pg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const dust = new THREE.Points(pg, new THREE.PointsMaterial({ size: 2.2, vertexColors: true, transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(dust);

  const resize = () => { const w = el.clientWidth, h = el.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  resize();
  new ResizeObserver(resize).observe(el);

  let mx = 0, my = 0;
  window.addEventListener("pointermove", (e) => { mx = (e.clientX / innerWidth - 0.5) * 2; my = (e.clientY / innerHeight - 0.5) * 2; }, { passive: true });
  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(el);

  // Opening: scanned into view bottom-up while the camera pulls back, then the tumor ignites.
  const INTRO_DELAY = reduce ? 0 : 2.1, REVEAL = 2.4, IGNITE = 1.0;
  const ease = (x) => 1 - Math.pow(1 - Math.min(Math.max(x, 0), 1), 3);
  const clock = new THREE.Clock();
  let spin = 1.0;
  const frame = () => {
    requestAnimationFrame(frame);
    if (!visible) return;
    const dt = clock.getDelta(), t = clock.elapsedTime;
    const k = reduce ? 1 : ease((t - INTRO_DELAY) / REVEAL);
    sweep.constant = k >= 1 ? 200 : -62 + k * 124;   // keeps points with y < constant
    for (const m of holoMats) m.uniforms.uClip.value = sweep.constant;
    camera.position.z = 430 + (1 - k) * 170;
    const ig = reduce ? 1 : ease((t - INTRO_DELAY - REVEAL + 0.3) / IGNITE);
    for (const [m, o0] of tumorMats) m.opacity = o0 * ig;
    if (!reduce) spin += dt * 0.2;
    group.rotation.y = spin + mx * 0.25;
    group.rotation.x = my * 0.08;
    dust.rotation.y -= reduce ? 0 : dt * 0.03;
    warm.intensity = 5200 * (0.85 + 0.15 * Math.sin(t * 1.6)) * ig;
    renderer.render(scene, camera);
  };
  frame();
  el.classList.add("ready");
}

if (host) start(host).catch((err) => { console.warn("hero scene unavailable:", err); host.classList.add("no-webgl"); });
