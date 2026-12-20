/**
 * Foliage and bark textures painted on a canvas at load time (deterministic, no downloads, no
 * licensing). Leaf textures are alpha-tested cards: twigs with many individually shaded leaves.
 */
import * as THREE from 'three';
import { makeRng, type Rng } from './util';

type Ctx2D = CanvasRenderingContext2D;

function canvas(w: number, h: number): [HTMLCanvasElement, Ctx2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')!];
}

function toTexture(c: HTMLCanvasElement, repeat = false): THREE.CanvasTexture {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.needsUpdate = true;
  return t;
}

const hsl = (h: number, s: number, l: number, a = 1) => `hsla(${h.toFixed(1)},${(s * 100).toFixed(1)}%,${(l * 100).toFixed(1)}%,${a})`;

export interface LeafStyle {
  hue: [number, number];
  sat: [number, number];
  light: [number, number];
  /** leaf length in px (at 512) */
  size: [number, number];
  /** length / width */
  aspect: number;
  count: number;
  twig: string;
  seed: number;
}

export const LEAF_STYLES: Record<string, LeafStyle> = {
  broadleaf: { hue: [78, 104], sat: [0.38, 0.6], light: [0.2, 0.4], size: [34, 52], aspect: 1.9, count: 300, twig: '#3b2c1e', seed: 11 },
  birch: { hue: [70, 92], sat: [0.45, 0.65], light: [0.32, 0.5], size: [22, 34], aspect: 1.45, count: 380, twig: '#4a3a2c', seed: 23 },
  bush: { hue: [85, 120], sat: [0.32, 0.55], light: [0.16, 0.34], size: [20, 32], aspect: 1.8, count: 520, twig: '#2f2a1d', seed: 37 },
  hedge: { hue: [88, 118], sat: [0.35, 0.55], light: [0.15, 0.3], size: [14, 22], aspect: 1.6, count: 900, twig: '#2a2418', seed: 41 },
};

function drawLeaf(g: Ctx2D, rng: Rng, s: LeafStyle, x: number, y: number, ang: number, len: number): void {
  const w = len / s.aspect;
  const h = s.hue[0] + (s.hue[1] - s.hue[0]) * rng();
  const sat = s.sat[0] + (s.sat[1] - s.sat[0]) * rng();
  const l = s.light[0] + (s.light[1] - s.light[0]) * rng();
  g.save();
  g.translate(x, y);
  g.rotate(ang);
  const grad = g.createLinearGradient(0, -w / 2, 0, w / 2);
  grad.addColorStop(0, hsl(h, sat, l * 1.18));
  grad.addColorStop(0.5, hsl(h + 3, sat, l));
  grad.addColorStop(1, hsl(h + 6, sat * 0.9, l * 0.72));
  g.fillStyle = grad;
  g.beginPath();
  g.moveTo(0, 0);
  g.bezierCurveTo(len * 0.25, -w * 0.62, len * 0.7, -w * 0.5, len, 0);
  g.bezierCurveTo(len * 0.7, w * 0.5, len * 0.25, w * 0.62, 0, 0);
  g.fill();
  // midrib and a soft highlight on one half
  g.strokeStyle = hsl(h - 4, sat * 0.6, Math.min(0.75, l * 1.6), 0.55);
  g.lineWidth = Math.max(0.8, len / 40);
  g.beginPath();
  g.moveTo(len * 0.05, 0);
  g.lineTo(len * 0.9, 0);
  g.stroke();
  g.restore();
}

/** Twig spray with leaves, centred on the card; transparent background. */
export function leafTexture(kind: keyof typeof LEAF_STYLES, size = 512, twigs = true): THREE.CanvasTexture {
  const s = LEAF_STYLES[kind];
  const rng = makeRng(s.seed);
  const [c, g] = canvas(size, size);
  const k = size / 512;
  const cx = size / 2, cy = size / 2;
  const R = size * 0.46;
  // twigs: from the middle outward, leaves along each twig
  const nTwigs = kind === 'hedge' ? 14 : 9;
  const leavesPerTwig = Math.ceil(s.count / nTwigs);
  g.lineCap = 'round';
  for (let t = 0; t < nTwigs; t++) {
    const a0 = (t / nTwigs) * Math.PI * 2 + rng() * 0.5;
    const len = R * (0.75 + rng() * 0.25);
    const bend = (rng() - 0.5) * 0.9;
    const pts: [number, number, number][] = [];
    for (let i = 0; i <= 12; i++) {
      const u = i / 12;
      const a = a0 + bend * u * u;
      pts.push([cx + Math.cos(a) * len * u, cy + Math.sin(a) * len * u, a]);
    }
    g.strokeStyle = twigs ? s.twig : 'rgba(0,0,0,0)';
    g.lineWidth = 1.6 * k;
    g.beginPath();
    g.moveTo(pts[2][0], pts[2][1]);
    for (const p of pts) g.lineTo(p[0], p[1]);
    g.stroke();
    for (let i = 0; i < leavesPerTwig; i++) {
      const u = 0.2 + 0.8 * Math.sqrt(rng());
      const p = pts[Math.min(12, Math.round(u * 12))];
      const side = rng() < 0.5 ? -1 : 1;
      const ang = p[2] + side * (0.5 + rng() * 0.9);
      const L = (s.size[0] + (s.size[1] - s.size[0]) * rng()) * k * (1.1 - 0.35 * u);
      drawLeaf(g, rng, s, p[0] + (rng() - 0.5) * 6 * k, p[1] + (rng() - 0.5) * 6 * k, ang, L);
    }
  }
  return toTexture(c);
}

/** Conifer branch: a central twig with side twigs, densely covered in short needles. */
export function needleTexture(size = 512): THREE.CanvasTexture {
  const rng = makeRng(53);
  const [c, g] = canvas(size, size);
  const k = size / 512;
  g.lineCap = 'round';
  // The card's u axis runs along the branch (0 = trunk end), v across it.
  const main: [number, number][] = [];
  for (let i = 0; i <= 20; i++) main.push([size * (0.02 + 0.96 * (i / 20)), size * (0.5 + 0.03 * Math.sin(i * 0.7))]);
  const drawSpray = (x0: number, y0: number, a: number, len: number, needleLen: number, dens: number) => {
    const steps = Math.ceil(len / (2.2 * k));
    for (let i = 0; i < steps * dens; i++) {
      const u = rng();
      const x = x0 + Math.cos(a) * len * u, y = y0 + Math.sin(a) * len * u;
      const side = rng() < 0.5 ? -1 : 1;
      const na = a + side * (0.7 + rng() * 0.6) + (rng() - 0.5) * 0.3;
      const nl = needleLen * k * (0.7 + rng() * 0.5) * (1 - 0.45 * u);
      const l = 0.13 + rng() * 0.17;
      g.strokeStyle = hsl(128 + rng() * 26, 0.35 + rng() * 0.2, l);
      g.lineWidth = (1.4 + rng() * 0.9) * k;
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(x + Math.cos(na) * nl, y + Math.sin(na) * nl);
      g.stroke();
    }
  };
  // side twigs
  for (let i = 2; i < 19; i++) {
    for (const side of [-1, 1]) {
      if (rng() < 0.2) continue;
      const [x, y] = main[i];
      const a = side * (0.75 + rng() * 0.35);
      const len = size * (0.1 + 0.24 * Math.sin((i / 20) * Math.PI)) * (0.7 + rng() * 0.4);
      g.strokeStyle = '#3b2e20';
      g.lineWidth = 1.6 * k;
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(x + Math.cos(a) * len, y + Math.sin(a) * len);
      g.stroke();
      drawSpray(x, y, a, len, 22, 2.4);
    }
  }
  g.strokeStyle = '#3a2b1d';
  g.lineWidth = 4 * k;
  g.beginPath();
  g.moveTo(main[0][0], main[0][1]);
  for (const p of main) g.lineTo(p[0], p[1]);
  g.stroke();
  drawSpray(main[0][0], main[0][1], 0, size * 0.96, 26, 3);
  return toTexture(c);
}

/** Tileable bark: `brown` (fissured) or `birch` (white with black lenticels). */
export function barkTexture(kind: 'brown' | 'birch' | 'pine'): THREE.CanvasTexture {
  const rng = makeRng(kind === 'birch' ? 71 : kind === 'pine' ? 83 : 67);
  const W = 256, H = 512;
  const [c, g] = canvas(W, H);
  // Draw each mark three times shifted by ±W so it wraps horizontally.
  const wrapX = (fn: (dx: number) => void) => {
    for (const dx of [-W, 0, W]) fn(dx);
  };
  if (kind === 'birch') {
    g.fillStyle = '#e6e2d8';
    g.fillRect(0, 0, W, H);
    for (let i = 0; i < 260; i++) {
      const x = rng() * W, y = rng() * H, w = 6 + rng() * 40, h = 1 + rng() * 3.5;
      const dark = rng() < 0.55;
      g.fillStyle = dark ? `rgba(30,28,26,${0.55 + rng() * 0.4})` : `rgba(170,160,150,${0.3 + rng() * 0.3})`;
      wrapX((dx) => g.fillRect(x + dx, y, w, h));
    }
    for (let i = 0; i < 9; i++) {
      const x = rng() * W, y = rng() * H, w = 18 + rng() * 50, h = 10 + rng() * 26;
      g.fillStyle = `rgba(25,22,20,${0.6 + rng() * 0.3})`;
      wrapX((dx) => {
        g.beginPath();
        g.ellipse(x + dx, y, w / 2, h / 2, 0, 0, Math.PI * 2);
        g.fill();
      });
    }
  } else {
    const base = kind === 'pine' ? [92, 64, 46] : [88, 72, 58];
    g.fillStyle = `rgb(${base.join(',')})`;
    g.fillRect(0, 0, W, H);
    // vertical ridges and dark fissures
    for (let i = 0; i < 140; i++) {
      const x = rng() * W;
      const dark = rng() < 0.6;
      const w = dark ? 2 + rng() * 5 : 3 + rng() * 9;
      const l = dark ? 0.35 + rng() * 0.25 : 1.15 + rng() * 0.3;
      g.strokeStyle = `rgba(${Math.round(base[0] * l)},${Math.round(base[1] * l)},${Math.round(base[2] * l)},${0.5 + rng() * 0.5})`;
      g.lineWidth = w;
      const y0 = rng() * H, len = 60 + rng() * 260, wob = 3 + rng() * 6, ph = rng() * 6;
      wrapX((dx) => {
        g.beginPath();
        for (let y = 0; y <= len; y += 8) {
          const px = x + dx + Math.sin(y * 0.03 + ph) * wob;
          const py = (y0 + y) % H;
          if (y === 0 || py < 8) g.moveTo(px, py);
          else g.lineTo(px, py);
        }
        g.stroke();
      });
    }
    if (kind === 'pine') {
      // plate-like flakes
      for (let i = 0; i < 70; i++) {
        const x = rng() * W, y = rng() * H;
        g.fillStyle = `rgba(150,96,62,${0.25 + rng() * 0.3})`;
        wrapX((dx) => g.fillRect(x + dx, y, 10 + rng() * 22, 6 + rng() * 14));
      }
    }
  }
  return toTexture(c, true);
}

/** Speckled stone albedo for rocks (tileable noise). */
export function stoneTexture(): THREE.CanvasTexture {
  const rng = makeRng(97);
  const S = 256;
  const [c, g] = canvas(S, S);
  g.fillStyle = '#8d8983';
  g.fillRect(0, 0, S, S);
  for (let i = 0; i < 2600; i++) {
    const x = rng() * S, y = rng() * S, r = 0.6 + rng() * 2.6;
    const l = 70 + rng() * 110;
    g.fillStyle = `rgba(${l},${l * 0.98},${l * 0.94},${0.25 + rng() * 0.35})`;
    g.fillRect(x, y, r, r);
  }
  for (let i = 0; i < 40; i++) {
    const x = rng() * S, y = rng() * S, r = 6 + rng() * 20;
    g.fillStyle = rng() < 0.5 ? `rgba(90,98,70,${0.12 + rng() * 0.15})` : `rgba(60,58,55,${0.1 + rng() * 0.12})`;
    g.beginPath();
    g.ellipse(x, y, r, r * 0.6, rng() * 3, 0, Math.PI * 2);
    g.fill();
  }
  return toTexture(c, true);
}
