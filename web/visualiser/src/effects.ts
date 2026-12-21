import * as THREE from 'three';

// A soft round dot so particles read as sparks, not hard pixels.
function softDot(): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(16, 16, 0, 16, 16, 16);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.35, 'rgba(255,255,255,0.55)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 32, 32);
  const t = new THREE.CanvasTexture(c);
  t.minFilter = THREE.LinearFilter;
  return t;
}

interface Particle {
  alive: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  life: number;
  r: number;
  g: number;
  b: number;
}

/** A pooled additive-point particle system, one draw call. Fade is done by scaling each
 *  particle's colour toward black (additive blending, so black adds nothing). */
export class ParticleField {
  readonly points: THREE.Points;
  private readonly pos: Float32Array;
  private readonly col: Float32Array;
  private readonly geo: THREE.BufferGeometry;
  private readonly ps: Particle[];
  private readonly free: number[] = [];

  constructor(private readonly max = 1200) {
    this.pos = new Float32Array(max * 3);
    this.col = new Float32Array(max * 3);
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    this.geo.setAttribute('color', new THREE.BufferAttribute(this.col, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.6,
      map: softDot(),
      vertexColors: true,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    this.points = new THREE.Points(this.geo, mat);
    this.points.frustumCulled = false;
    this.points.renderOrder = 5; // beneath the label sprites (renderOrder 20)
    this.points.visible = false;
    this.ps = Array.from({ length: max }, () => ({
      alive: false,
      x: 0,
      y: 0,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      age: 0,
      life: 1,
      r: 0,
      g: 0,
      b: 0,
    }));
    for (let i = 0; i < max; i++) this.free.push(i);
  }

  get freeCount(): number {
    return this.free.length;
  }

  spawn(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    life: number,
    r: number,
    g: number,
    b: number,
  ): void {
    const i = this.free.pop();
    if (i === undefined) return; // pool exhausted, drop the spark
    const p = this.ps[i]!;
    p.alive = true;
    p.x = x;
    p.y = y;
    p.z = z;
    p.vx = vx;
    p.vy = vy;
    p.vz = vz;
    p.age = 0;
    p.life = life;
    p.r = r;
    p.g = g;
    p.b = b;
  }

  update(dt: number): void {
    for (let i = 0; i < this.max; i++) {
      const p = this.ps[i]!;
      if (!p.alive) continue;
      p.age += dt;
      if (p.age >= p.life) {
        p.alive = false;
        this.free.push(i);
        this.col[i * 3] = 0;
        this.col[i * 3 + 1] = 0;
        this.col[i * 3 + 2] = 0;
        continue;
      }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      const f = 1 - p.age / p.life;
      const ff = f * f; // ease the fade so sparks die softly at the far end
      this.pos[i * 3] = p.x;
      this.pos[i * 3 + 1] = p.y;
      this.pos[i * 3 + 2] = p.z;
      this.col[i * 3] = p.r * ff;
      this.col[i * 3 + 1] = p.g * ff;
      this.col[i * 3 + 2] = p.b * ff;
    }
    (this.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
  }

  clear(): void {
    for (let i = 0; i < this.max; i++) {
      const p = this.ps[i]!;
      if (p.alive) {
        p.alive = false;
        this.free.push(i);
      }
      this.col[i * 3] = 0;
      this.col[i * 3 + 1] = 0;
      this.col[i * 3 + 2] = 0;
    }
    (this.geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
  }

  setVisible(v: boolean): void {
    this.points.visible = v;
  }
}
