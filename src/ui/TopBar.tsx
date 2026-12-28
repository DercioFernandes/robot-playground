import { Activity, Crosshair, Eye, Info, Map as MapIcon, Move3d, Orbit, Radar, Volume2, VolumeX } from 'lucide-react';
import { ROBOTS, SCENES } from '../config/catalog';
import type { CameraMode } from '../render/SceneRenderer';
import { IconButton, Panel, cx } from './primitives';

interface Props {
  robotId: string;
  sceneId: string;
  loading: boolean;
  camera: CameraMode;
  telemetryOpen: boolean;
  lidarOn: boolean;
  onToggleLidar: () => void;
  onRobot: (id: string) => void;
  onScene: (id: string) => void;
  onCamera: (m: CameraMode) => void;
  onToggleTelemetry: () => void;
  onInfo: () => void;
  soundOn: boolean;
  volume: number;
  onToggleSound: () => void;
  onVolume: (v: number) => void;
}

const CAMERAS: { id: CameraMode; label: string; icon: typeof Orbit }[] = [
  { id: 'follow', label: 'Follow robot', icon: Crosshair },
  { id: 'orbit', label: 'Free orbit', icon: Orbit },
  { id: 'free', label: 'Free camera (drag to look, W A S D to fly, Q / E down / up, Shift faster; arrow keys still drive)', icon: Move3d },
  { id: 'map', label: 'Top-down map', icon: MapIcon },
  { id: 'eye', label: 'Robot eye (onboard camera)', icon: Eye },
];

export function TopBar(p: Props) {
  const robot = ROBOTS[p.robotId];
  return (
    <header className="pointer-events-none absolute inset-x-0 top-0 z-20 flex flex-wrap items-start justify-between gap-3 p-3 sm:p-4">
      <Panel className="pointer-events-auto flex max-w-full flex-wrap items-center gap-3 p-2 pr-3">
        <div className="sr-only sm:not-sr-only sm:pl-2">
          <h1 className="text-sm font-semibold tracking-tight text-white">Physical AI Playground</h1>
          <p className="text-[11px] text-slate-300">MuJoCo + ONNX policies, running in your browser</p>
        </div>
        <div role="group" aria-label="Robot" className="flex rounded-xl border border-white/10 bg-black/30 p-1">
          {Object.values(ROBOTS).map((r) => (
            <button
              key={r.id}
              type="button"
              aria-pressed={p.robotId === r.id}
              aria-disabled={p.loading || undefined}
              onClick={() => !p.loading && p.robotId !== r.id && p.onRobot(r.id)}
              className={cx(
                'rounded-lg px-3 py-1.5 text-left transition-colors aria-disabled:cursor-wait',
                p.robotId === r.id ? 'bg-teal-300 text-slate-950 focus-visible:outline-white' : 'text-slate-300 hover:bg-white/10',
              )}
            >
              <span className="block text-xs font-semibold leading-tight">{r.name.replace('Unitree ', '')}</span>
              <span className={cx('block text-[10px] leading-tight', p.robotId === r.id ? 'text-slate-800' : 'text-slate-300')}>
                {r.tagline}
              </span>
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-300">
          <span className="sr-only sm:not-sr-only">Scene</span>
          <select
            value={p.sceneId}
            aria-disabled={p.loading || undefined}
            onChange={(e) => !p.loading && p.onScene(e.target.value)}
            className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1.5 text-xs text-slate-100 aria-disabled:cursor-wait"
          >
            {robot.scenes.map((s) => (
              <option key={s} value={s}>
                {SCENES[s].name}
              </option>
            ))}
          </select>
        </label>
      </Panel>

      <Panel className="pointer-events-auto flex items-center gap-1.5 p-1.5">
        <div role="group" aria-label="Camera mode" className="flex gap-1.5">
          {CAMERAS.map(({ id, label, icon: Icon }) => (
            <IconButton key={id} label={label} active={p.camera === id} onClick={() => p.onCamera(id)}>
              <Icon size={18} />
            </IconButton>
          ))}
        </div>
        <div className="mx-0.5 h-6 w-px bg-white/10" />
        <IconButton label="Robot perception: LiDAR + odometry" active={p.lidarOn} onClick={p.onToggleLidar}>
          <Radar size={18} />
        </IconButton>
        <IconButton label="Telemetry" active={p.telemetryOpen} onClick={p.onToggleTelemetry}>
          <Activity size={18} />
        </IconButton>
        <IconButton label={p.soundOn ? 'Sound on (mute)' : 'Sound off (unmute)'} active={p.soundOn} onClick={p.onToggleSound}>
          {p.soundOn ? <Volume2 size={18} /> : <VolumeX size={18} />}
        </IconButton>
        {p.soundOn && (
          <label className="hidden items-center px-1 sm:flex">
            <span className="sr-only">Volume</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={p.volume}
              onChange={(e) => p.onVolume(Number(e.target.value))}
              className="w-20 accent-teal-300"
            />
          </label>
        )}
        <IconButton label="How it works" onClick={p.onInfo}>
          <Info size={18} />
        </IconButton>
      </Panel>
    </header>
  );
}
