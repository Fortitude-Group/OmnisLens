import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ParticleField } from './effects.js';

export { THREE };
export const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

// ---------------------------------------------------------------- three.js scene
export const canvas = $<HTMLCanvasElement>('scene');
export const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;

export const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x05060a, 0.01);

export const camera = new THREE.PerspectiveCamera(52, innerWidth / innerHeight, 0.1, 500);
camera.position.set(16, 13, 34);

export const CAM_HOME = new THREE.Vector3(16, 13, 34);
export const TARGET_HOME = new THREE.Vector3(0, 0.5, 0);
export const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.22;
controls.target.copy(TARGET_HOME);
controls.minDistance = 8;
controls.maxDistance = 110;
// Left-drag orbits by default; hold space to make left-drag pan the target instead,
// so you can zoom into a token and slide it back into frame.
controls.mouseButtons = {
  LEFT: THREE.MOUSE.ROTATE,
  MIDDLE: THREE.MOUSE.DOLLY,
  RIGHT: THREE.MOUSE.PAN,
};
// The idle spin is an attract-mode flourish; the moment you touch the view, stop it.
controls.addEventListener('start', () => {
  controls.autoRotate = false;
});

export const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
export const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.5, 0.5, 0.28);
composer.addPass(bloom);

export const world = new THREE.Group();
scene.add(world);

// Optional sparkle effects (off by default), driven by how much attention a token gets.
export const field = new ParticleField(1200);
scene.add(field.points);
export type EffectMode = 'off' | 'embers' | 'flow' | 'pulse';

export const grid = new THREE.GridHelper(240, 60, 0x11361f, 0x0c1a12);
(grid.material as THREE.Material).opacity = 0.22;
(grid.material as THREE.Material).transparent = true;
grid.position.y = -9;
scene.add(grid);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
});

// ---------------------------------------------------------------- render loop
const fpsEl = $('fps');
let fpsFrames = 0;
let fpsLast = performance.now();
// Count every draw, whether it comes from the idle loop or a per-token render during
// generation, so the readout stays honest even when a background tab throttles the RAF loop.
export function render(): void {
  controls.update();
  composer.render();
  fpsFrames++;
  const now = performance.now();
  if (now - fpsLast >= 500) {
    fpsEl.innerHTML = `<b>${Math.round((fpsFrames * 1000) / (now - fpsLast))}</b> fps`;
    fpsFrames = 0;
    fpsLast = now;
  }
}
