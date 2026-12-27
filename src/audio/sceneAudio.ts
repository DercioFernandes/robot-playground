/**
 * What each scene sounds like. Positions are MuJoCo world metres (z up).
 * `ambience`: a looped recorded bed (CC0, see attribution/audio.md) under public/sim/scenes/<id>/audio/.
 * `sources`: synthesized positional loops. `global`: synthesized non-positional loops.
 */
export type SourceKind = 'hum' | 'water' | 'machine';
export type GlobalKind = 'birds' | 'crossing' | 'train';

export interface SceneAudio {
  ambience?: { file: string; gain: number };
  sources?: { kind: SourceKind; pos: [number, number, number]; level?: number; base?: number }[];
  global?: { kind: GlobalKind; level?: number }[];
  /** Region ids: entering `to` from any of `from` rings the door chime. */
  chime?: { from: string[]; to: string[]; pos: [number, number, number] };
}

export const SCENE_AUDIO: Record<string, SceneAudio> = {
  house: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.35 },
    sources: [{ kind: 'hum', pos: [-5.2, 3.6, 1.0], level: 0.6 }], // kitchen fridge
    global: [{ kind: 'birds', level: 0.5 }],
  },
  hotel_room: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.3 },
    sources: [{ kind: 'hum', pos: [0.0, 1.5, 2.6], level: 0.35, base: 60 }], // HVAC grille
  },
  conbini: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.35 },
    sources: [
      { kind: 'hum', pos: [0.7, 4.0, 1.0], level: 1.4 }, // drinks cooler wall
      { kind: 'hum', pos: [-4.6, 0.6, 1.0], level: 0.9, base: 60 }, // chilled cases
      { kind: 'hum', pos: [5.0, -3.7, 1.0], level: 0.4 }, // coffee machine
    ],
    chime: { from: ['parking', 'storefront'], to: ['entrance', 'magazines', 'register', 'coffee_atm'], pos: [2.5, -4.6, 2.2] },
  },
  tokyo_apartment: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.4 },
    sources: [{ kind: 'hum', pos: [2.1, -0.9, 0.9], level: 0.5 }], // kitchen fridge
    global: [
      { kind: 'crossing', level: 1 },
      { kind: 'train', level: 0.8 },
    ],
  },
  factory: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.4 },
    sources: [
      { kind: 'machine', pos: [-6.5, -2.4, 1.0], level: 1.2 }, // assembly line
      { kind: 'machine', pos: [-15.5, 7.5, 1.2], level: 0.9 }, // robot cell 1
      { kind: 'machine', pos: [-7.5, 7.5, 1.2], level: 0.9 }, // robot cell 2
      { kind: 'machine', pos: [10.0, -2.4, 1.0], level: 0.8 }, // packing
    ],
  },
  city_park: {
    ambience: { file: 'audio/ambience.mp3', gain: 0.45 },
    sources: [{ kind: 'water', pos: [0.0, 2.0, 0.6], level: 1.6 }], // fountain
    global: [{ kind: 'birds', level: 0.6 }],
  },
  park: { global: [{ kind: 'birds', level: 0.5 }] },
};
