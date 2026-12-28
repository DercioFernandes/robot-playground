import type { ReactNode } from 'react';
import { Gauge, Layers, Pause, Play, RotateCcw } from 'lucide-react';
import { IconButton, Kbd, Panel, SectionLabel } from './primitives';

interface Props {
  speed: number;
  onSpeed: (v: number) => void;
  paused: boolean;
  onPause: () => void;
  onReset: () => void;
  floors: { id: string; label: string }[];
  currentFloor: string | null;
  onTeleport: (floorId: string) => void;
  device: 'keyboard' | 'gamepad' | 'touch' | null;
  touch: boolean;
  /** Free camera is on: W A S D Q E fly the camera, arrow keys drive. */
  freeCam?: boolean;
  /** Navigation mode switch and room picker. */
  children?: ReactNode;
}

export function Controls(p: Props) {
  return (
    <Panel className="pointer-events-auto w-[min(19rem,calc(100vw-1.5rem))] space-y-3 p-3.5" role="region" aria-label="Controls">
      <div className="flex items-center justify-between">
        <SectionLabel>Drive</SectionLabel>
        <div className="flex gap-1.5">
          <IconButton label={p.paused ? 'Resume simulation' : 'Pause simulation'} onClick={p.onPause} className="h-8 w-8">
            {p.paused ? <Play size={15} /> : <Pause size={15} />}
          </IconButton>
          <IconButton label="Reset robot (R)" onClick={p.onReset} className="h-8 w-8">
            <RotateCcw size={15} />
          </IconButton>
        </div>
      </div>

      {p.children}

      <label className="block">
        <span className="mb-1.5 flex items-center justify-between text-xs text-slate-300">
          <span className="flex items-center gap-1.5">
            <Gauge size={14} className="text-slate-300" /> Speed
          </span>
          <span className="font-mono tabular-nums text-slate-300">{Math.round(p.speed * 100)}%</span>
        </span>
        <input
          type="range"
          min={0.1}
          max={1}
          step={0.05}
          value={p.speed}
          onChange={(e) => p.onSpeed(Number(e.target.value))}
          className="w-full accent-teal-300"
          aria-valuetext={`${Math.round(p.speed * 100)} percent`}
        />
      </label>

      {!p.touch && (
        <div className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1.5 text-[11px] text-slate-300">
          <span className="flex gap-1">
            <Kbd>W</Kbd>
            <Kbd>S</Kbd>
          </span>
          <span>forward / back</span>
          <span className="flex gap-1">
            <Kbd>A</Kbd>
            <Kbd>D</Kbd>
          </span>
          <span>turn</span>
          <span className="flex gap-1">
            <Kbd>Q</Kbd>
            <Kbd>E</Kbd>
          </span>
          <span>side-step</span>
          <span className="flex gap-1">
            <Kbd>R</Kbd>
            <Kbd>C</Kbd>
          </span>
          <span>reset · camera</span>
        </div>
      )}
      <p className="text-[11px] leading-snug text-slate-300">
        {p.freeCam && !p.touch
          ? 'Free camera: W A S D fly, Q / E down / up, Shift faster, drag to look. Arrow keys drive the robot.'
          : p.device === 'gamepad'
          ? 'Gamepad: left stick moves, right stick turns, Y resets.'
          : p.touch
            ? 'Use the joystick to walk. Drag the robot to push it.'
            : 'Arrow keys and gamepads work too. Drag the robot with the mouse to push it.'}
      </p>

      {p.floors.length > 1 && (
        <div className="space-y-1.5 border-t border-white/5 pt-3">
          <div className="flex items-center gap-1.5 text-xs text-slate-300">
            <Layers size={14} className="text-slate-300" /> Teleport to floor
            <span className="ml-auto rounded bg-amber-300/10 px-1.5 py-0.5 text-[10px] text-amber-200">temporary</span>
          </div>
          <div className="flex gap-1.5">
            {p.floors.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => p.onTeleport(f.id)}
                aria-current={p.currentFloor === f.id}
                className="flex-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-xs text-slate-200 hover:bg-white/10 aria-[current=true]:border-teal-300/40 aria-[current=true]:text-teal-200"
              >
                {f.label}
              </button>
            ))}
          </div>
          <p className="text-[10px] leading-snug text-slate-300">The placeholder policy can't climb stairs yet.</p>
        </div>
      )}
    </Panel>
  );
}
