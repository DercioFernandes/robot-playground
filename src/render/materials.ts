/**
 * Material presets. Scene MJCF materials are matched by name prefix (e.g. a MuJoCo
 * material called "wood_floor" gets the procedural wood look). Textures are drawn on
 * a canvas at runtime, so the site ships no texture files and needs no attribution.
 */
import * as THREE from 'three';

export interface ScenePalette {
  /** Accent used for robot highlights and UI-visible markers. */
  accent: number;
}

const texCache = new Map<string, THREE.CanvasTexture>();

function canvasTexture(key: string, size: number, draw: (g: CanvasRenderingContext2D, s: number) => void, repeat = 1): THREE.CanvasTexture {
  const cacheKey = `${key}:${repeat}`;
  const hit = texCache.get(cacheKey);
  if (hit) return hit;
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d')!;
  draw(g, size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeat, repeat);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  texCache.set(cacheKey, t);
  return t;
}

// Deterministic pseudo-random so textures look the same on every load.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

function noise(g: CanvasRenderingContext2D, s: number, base: string, amount: number, seed: number, dots = 9000) {
  g.fillStyle = base;
  g.fillRect(0, 0, s, s);
  const r = rng(seed);
  for (let i = 0; i < dots; i++) {
    const v = Math.floor(r() * 255);
    g.fillStyle = `rgba(${v},${v},${v},${amount * r()})`;
    g.fillRect(r() * s, r() * s, 1 + r() * 2, 1 + r() * 2);
  }
}

const textures = {
  grid: () =>
    canvasTexture('grid', 512, (g, s) => {
      g.fillStyle = '#1b1f27';
      g.fillRect(0, 0, s, s);
      g.strokeStyle = 'rgba(148,163,184,0.18)';
      g.lineWidth = 2;
      for (let i = 0; i <= 8; i++) {
        const p = (i * s) / 8;
        g.beginPath(); g.moveTo(p, 0); g.lineTo(p, s); g.stroke();
        g.beginPath(); g.moveTo(0, p); g.lineTo(s, p); g.stroke();
      }
      g.strokeStyle = 'rgba(94,234,212,0.35)';
      g.lineWidth = 3;
      g.strokeRect(0, 0, s, s);
    }, 50),
  wood: () =>
    canvasTexture('wood', 512, (g, s) => {
      const r = rng(7);
      const plank = s / 6;
      for (let i = 0; i < 6; i++) {
        const tone = 120 + Math.floor(r() * 30);
        g.fillStyle = `rgb(${tone + 30},${tone - 5},${tone - 45})`;
        g.fillRect(0, i * plank, s, plank);
        for (let k = 0; k < 40; k++) {
          g.strokeStyle = `rgba(60,35,15,${0.08 + r() * 0.08})`;
          g.beginPath();
          const y = i * plank + r() * plank;
          g.moveTo(0, y);
          g.bezierCurveTo(s * 0.3, y + r() * 6 - 3, s * 0.6, y + r() * 6 - 3, s, y);
          g.stroke();
        }
        g.fillStyle = 'rgba(30,18,8,0.55)';
        g.fillRect(0, i * plank, s, 2);
        g.fillRect(((i * 0.37) % 1) * s, i * plank, 2, plank);
      }
    }, 1),
  tile: () =>
    canvasTexture('tile', 512, (g, s) => {
      noise(g, s, '#d9dde2', 0.05, 3, 4000);
      g.strokeStyle = 'rgba(90,96,105,0.55)';
      g.lineWidth = 3;
      for (let i = 0; i <= 4; i++) {
        const p = (i * s) / 4;
        g.beginPath(); g.moveTo(p, 0); g.lineTo(p, s); g.stroke();
        g.beginPath(); g.moveTo(0, p); g.lineTo(s, p); g.stroke();
      }
    }, 1),
  carpet: () => canvasTexture('carpet', 256, (g, s) => noise(g, s, '#4b5468', 0.12, 11, 12000), 1),
  concrete: () => canvasTexture('concrete', 512, (g, s) => noise(g, s, '#9a9ea3', 0.1, 5, 14000), 1),
  plaster: () => canvasTexture('plaster', 256, (g, s) => noise(g, s, '#e9e6df', 0.04, 9, 5000), 1),
  grass: () => canvasTexture('grass', 512, (g, s) => {
    noise(g, s, '#ffffff', 0.0, 1, 0);
    const r = rng(21);
    for (let i = 0; i < 26000; i++) {
      const v = 200 + Math.floor(r() * 55);
      g.fillStyle = `rgba(${v - 40},${v},${v - 60},${0.25 + r() * 0.3})`;
      g.fillRect(r() * s, r() * s, 1, 2 + r() * 3);
    }
  }, 1),
};

export interface MaterialQuery {
  color: number[];
  matName: string;
  geomName: string;
  isRobot: boolean;
  type: number;
  palette: ScenePalette;
  size: number[];
}

const matCache = new Map<string, THREE.Material>();

function cached(key: string, make: () => THREE.Material): THREE.Material {
  let m = matCache.get(key);
  if (!m) {
    m = make();
    matCache.set(key, m);
  }
  return m;
}

/** Per-geom texture repeat depends on size, so clone textured materials per size bucket. */
function textured(name: keyof typeof textures, color: THREE.Color, rough: number, worldRepeat: number, size: number[]) {
  const sx = Math.max(size[0], 0.01) * 2;
  const sy = Math.max(size[1], 0.01) * 2;
  const key = `${name}:${color.getHexString()}:${(sx / worldRepeat).toFixed(1)}:${(sy / worldRepeat).toFixed(1)}`;
  return cached(key, () => {
    const t = textures[name]().clone();
    t.repeat.set(sx / worldRepeat, sy / worldRepeat);
    t.needsUpdate = true;
    return new THREE.MeshStandardMaterial({ map: t, color, roughness: rough, metalness: 0 });
  });
}

export function materialFor(q: MaterialQuery): THREE.Material {
  const c = new THREE.Color().setRGB(q.color[0], q.color[1], q.color[2], THREE.SRGBColorSpace);
  const transparent = q.color[3] < 1;
  const n = q.matName.toLowerCase();

  if (q.isRobot) {
    // Keep the model's own colors; dark parts read as rubber/plastic, light parts as painted metal.
    const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    const dark = lum < 0.12;
    return cached(`robot:${c.getHexString()}`, () =>
      new THREE.MeshStandardMaterial({
        color: dark ? new THREE.Color(0x15181d) : c.clone().lerp(new THREE.Color(0xe2e6ec), 0.25),
        roughness: dark ? 0.6 : 0.35,
        metalness: dark ? 0.15 : 0.45,
      }),
    );
  }
  if (q.type === 1) {
    // heightfield: vertex colors (see SceneRenderer.hfieldGeometry) + grass detail
    return cached('hfield', () => {
      const t = textures.grass().clone();
      t.repeat.set(60, 60);
      t.needsUpdate = true;
      return new THREE.MeshStandardMaterial({ vertexColors: true, map: t, roughness: 0.95, metalness: 0 });
    });
  }
  if (n.startsWith('grid') || (q.type === 0 && !n)) {
    return cached('grid', () => new THREE.MeshStandardMaterial({ map: textures.grid(), roughness: 0.9, metalness: 0 }));
  }
  if (n.startsWith('wood')) return textured('wood', c, 0.6, 1.6, q.size);
  if (n.startsWith('tile')) return textured('tile', c, 0.35, 1.2, q.size);
  if (n.startsWith('carpet')) return textured('carpet', c, 1, 1.5, q.size);
  if (n.startsWith('concrete') || n.startsWith('stone')) return textured('concrete', c, 0.9, 2.5, q.size);
  if (n.startsWith('wall') || n.startsWith('plaster')) return textured('plaster', c, 0.95, 2.0, q.size);
  if (n.startsWith('grass')) return textured('grass', c, 0.95, 2.0, q.size);
  if (n.startsWith('glass')) {
    return cached(`glass:${c.getHexString()}`, () =>
      new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.05, metalness: 0, transmission: 0.6, transparent: true, opacity: 0.35 }),
    );
  }
  if (n.startsWith('metal')) {
    return cached(`metal:${c.getHexString()}`, () => new THREE.MeshStandardMaterial({ color: c, roughness: 0.35, metalness: 0.8 }));
  }
  if (n.startsWith('glow')) {
    return cached(`glow:${c.getHexString()}`, () => new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 1.2 }));
  }
  return cached(`plain:${c.getHexString()}:${q.color[3]}`, () =>
    new THREE.MeshStandardMaterial({ color: c, roughness: 0.75, metalness: 0.05, transparent, opacity: q.color[3] }),
  );
}
