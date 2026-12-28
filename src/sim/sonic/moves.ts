/**
 * Recorded moves (dances, gestures) SONIC can track. The clips are NVIDIA's example
 * references; the browser fetches them from NVIDIA's repository when first played,
 * so they are not redistributed here. Every clip listed was checked in simulation.
 */
import { clipFromCsv, type Motion } from './core';

const REVISION = '1e1ec4f5f27e6c3e03048f693bd7c60cce04afda';
// media.githubusercontent.com serves Git LFS files, with CORS open.
const BASE = `https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/${REVISION}/gear_sonic_deploy/reference/example`;
const CACHE = 'sonic-moves-v1';

export interface Move {
  id: string;
  label: string;
  /** What it looks like, for the agent. */
  about: string;
  seconds: number;
  /** Free radius it needs around the robot (m): how far it wanders plus arms and legs. */
  space: number;
  clip: string;
}

export const SONIC_MOVES: readonly Move[] = [
  { id: 'macarena', label: 'Macarena', about: 'the full Macarena, arms and hips', seconds: 27.5, space: 0.7, clip: 'macarena_001__A545' },
  { id: 'party_dance', label: 'Party dance', about: 'a short, lively party dance that wanders a metre or two', seconds: 9.9, space: 1.0, clip: 'dance_in_da_party_001__A464' },
  { id: 'kick', label: 'Kick', about: 'one quick kick with the right leg', seconds: 3.3, space: 0.9, clip: 'neutral_kick_R_001__A543' },
  { id: 'squat', label: 'Squat', about: 'a deep squat and back up', seconds: 8.5, space: 0.6, clip: 'squat_001__A359' },
  { id: 'lunge', label: 'Lunge', about: 'a forward lunge, like warming up', seconds: 8, space: 0.9, clip: 'forward_lunge_R_001__A359_M' },
  { id: 'hop', label: 'One-leg hops', about: 'tired hopping on one leg', seconds: 10, space: 0.9, clip: 'tired_one_leg_jumping_R_001__A359' },
];

const loaded = new Map<string, Promise<Motion>>();

async function text(url: string): Promise<string> {
  const cache = await globalThis.caches?.open(CACHE).catch(() => undefined);
  const hit = await cache?.match(url);
  if (hit) return hit.text();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the move (HTTP ${res.status})`);
  await cache?.put(url, res.clone()).catch(() => undefined); // no storage: download again next visit
  return res.text();
}

export function loadMove(move: Move): Promise<Motion> {
  let p = loaded.get(move.id);
  if (!p) {
    p = Promise.all(['joint_pos', 'body_pos', 'body_quat'].map((f) => text(`${BASE}/${move.clip}/${f}.csv`))).then(([q, pos, quat]) => clipFromCsv(q, pos, quat));
    p.catch(() => loaded.delete(move.id));
    loaded.set(move.id, p);
  }
  return p;
}
