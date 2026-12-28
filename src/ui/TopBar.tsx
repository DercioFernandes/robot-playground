import { Activity, Check, ChevronDown, Crosshair, Eye, Gamepad2, Info, Map as MapIcon, Move3d, Orbit, Radar, Volume2, VolumeX } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ROBOTS, SCENES } from '../config/catalog';
import type { CameraMode } from '../render/SceneRenderer';
import { cx } from './primitives';

export type PanelId = 'map' | 'drive' | 'telemetry';

interface Props {
  robotId: string;
  sceneId: string;
  loading: boolean;
  camera: CameraMode;
  /** Panels on screen. */
  panels: PanelId[];
  onPanel: (id: PanelId) => void;
  lidarOn: boolean;
  onToggleLidar: () => void;
  onRobot: (id: string) => void;
  onScene: (id: string) => void;
  onCamera: (m: CameraMode) => void;
  onInfo: () => void;
  soundOn: boolean;
  volume: number;
  onToggleSound: () => void;
  onVolume: (v: number) => void;
  /** Room for text labels next to the icons. */
  labels: boolean;
}

const CAMERAS: { id: CameraMode; label: string; note: string; icon: typeof Orbit }[] = [
  { id: 'follow', label: 'Follow robot', note: 'Stays behind it', icon: Crosshair },
  { id: 'orbit', label: 'Free orbit', note: 'Drag to turn around the robot', icon: Orbit },
  { id: 'free', label: 'Free camera', note: 'W A S D to fly; arrow keys drive', icon: Move3d },
  { id: 'map', label: 'Top-down', note: 'The floor from above', icon: MapIcon },
  { id: 'eye', label: 'Robot eye', note: 'Its onboard camera', icon: Eye },
];

const PANELS: { id: PanelId; label: string; icon: typeof Orbit }[] = [
  { id: 'map', label: 'Map', icon: MapIcon },
  { id: 'drive', label: 'Drive', icon: Gamepad2 },
  { id: 'telemetry', label: 'Telemetry', icon: Activity },
];

const item = 'flex min-h-11 w-full items-center gap-3 rounded-lg px-3 py-1.5 text-left hover:bg-white/10 aria-disabled:cursor-wait';
const barBtn = 'flex h-11 min-w-11 items-center justify-center gap-2 rounded-full text-[15px] font-medium';

/** Button with a popover; closes on Escape, an outside press, or when the content calls `close`. */
function Menu({ label, button, align, className, children }: { label: string; button: ReactNode; align: 'left' | 'right'; className?: string; children: (close: () => void) => ReactNode }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation(); // only this menu, not the panel behind it
      setOpen(false);
      btn.current?.focus();
    };
    document.addEventListener('pointerdown', down, true);
    document.addEventListener('keydown', key, true);
    return () => {
      document.removeEventListener('pointerdown', down, true);
      document.removeEventListener('keydown', key, true);
    };
  }, [open]);
  return (
    <div ref={root} className={cx('pointer-events-auto relative', align === 'right' && 'max-sm:static', className)}>
      <button ref={btn} type="button" aria-label={label} aria-expanded={open} title={label} onClick={() => setOpen((o) => !o)} className={cx(barBtn, 'max-w-full px-3 text-white hover:bg-white/15', open && 'bg-white/15')}>
        {button}
      </button>
      {open && (
        <div className={cx('absolute top-12 max-h-[calc(100dvh-5rem)] w-[min(21rem,calc(100vw-1.5rem))] overflow-y-auto rounded-2xl bg-slate-950 p-2 shadow-[0_12px_32px_rgba(10,7,4,0.5)] [scrollbar-width:thin]', align === 'left' ? 'left-0' : 'right-0 max-sm:right-3 max-sm:top-14')}>
          {children(() => {
            setOpen(false);
            btn.current?.focus();
          })}
        </div>
      )}
    </div>
  );
}

export function TopBar(p: Props) {
  const robot = ROBOTS[p.robotId];
  const short = robot.name.replace('Unitree ', '');
  const scene = SCENES[p.sceneId];
  const sound = (
    <button type="button" onClick={p.onToggleSound} aria-pressed={p.soundOn} className={item}>
      {p.soundOn ? <Volume2 size={18} aria-hidden="true" /> : <VolumeX size={18} aria-hidden="true" />} {p.soundOn ? 'Sound on' : 'Sound off'}
    </button>
  );
  return (
    <header className="pointer-events-none absolute inset-x-0 top-0 z-20">
      <div aria-hidden="true" className="absolute inset-x-0 top-0 h-32 bg-linear-to-b from-[#100d09]/90 via-[#100d09]/50 to-transparent" />
      <h1 className="sr-only">Physical AI Playground</h1>
      <div className="relative flex items-center justify-between gap-1 p-2 sm:p-4">
        <Menu
          label={`Robot and scene: ${short}, ${scene?.name ?? p.sceneId}`}
          align="left"
          className="min-w-0"
          button={
            <>
              <span className="truncate text-base font-semibold sm:text-[17px]">
                {short}
                <span className="font-medium text-slate-200"> · {scene?.name ?? p.sceneId}</span>
              </span>
              <ChevronDown size={18} className="shrink-0" aria-hidden="true" />
            </>
          }
        >
          {(close) => (
            <>
              <div role="group" aria-label="Robot" className="grid grid-cols-2 gap-1.5 p-1">
                {Object.values(ROBOTS).map((r) => (
                  <button
                    key={r.id}
                    type="button"
                    aria-pressed={p.robotId === r.id}
                    aria-disabled={p.loading || undefined}
                    onClick={() => !p.loading && p.robotId !== r.id && p.onRobot(r.id)}
                    className={cx('rounded-lg px-3 py-2.5 text-left aria-disabled:cursor-wait', p.robotId === r.id ? 'bg-accent-400 text-slate-950' : 'bg-white/5 text-white hover:bg-white/10')}
                  >
                    <span className="block text-[15px] font-semibold leading-tight">{r.name}</span>
                    <span className="mt-0.5 block text-xs">{r.tagline}</span>
                  </button>
                ))}
              </div>
              <div role="group" aria-label="Scene" className="mt-1">
                {robot.scenes.map((s) => (
                  <button
                    key={s}
                    type="button"
                    aria-pressed={p.sceneId === s}
                    aria-disabled={p.loading || undefined}
                    onClick={() => {
                      if (p.loading) return;
                      if (s !== p.sceneId) p.onScene(s);
                      close();
                    }}
                    className={cx(item, 'text-[15px]', p.sceneId === s ? 'font-semibold text-white' : 'text-slate-200')}
                  >
                    <span className="flex-1">{SCENES[s].name}</span>
                    {p.sceneId === s && <Check size={18} className="text-accent-400" aria-hidden="true" />}
                  </button>
                ))}
              </div>
              <div className="mt-1 border-t border-white/10 pt-1 text-[15px] text-slate-200 sm:hidden">
                {sound}
                <button type="button" onClick={p.onInfo} className={item}>
                  <Info size={18} aria-hidden="true" /> How it works
                </button>
              </div>
            </>
          )}
        </Menu>

        <div className="flex shrink-0 items-center sm:gap-1">
          <Menu label="Camera" align="right" button={<><Eye size={20} aria-hidden="true" /> {p.labels && 'Camera'}</>}>
            {(close) => (
              <>
                <div role="group" aria-label="Camera mode">
                  {CAMERAS.map(({ id, label, note, icon: Icon }) => (
                    <button
                      key={id}
                      type="button"
                      aria-pressed={p.camera === id}
                      onClick={() => {
                        p.onCamera(id);
                        close();
                      }}
                      className={item}
                    >
                      <Icon size={18} aria-hidden="true" className="shrink-0 text-slate-200" />
                      <span className="min-w-0 flex-1">
                        <span className={cx('block text-[15px] leading-tight text-white', p.camera === id && 'font-semibold')}>{label}</span>
                        <span className="block text-[13px] text-slate-300">{note}</span>
                      </span>
                      {p.camera === id && <Check size={18} className="text-accent-400" aria-hidden="true" />}
                    </button>
                  ))}
                </div>
                <div className="mt-1 border-t border-white/10 pt-1">
                  <button type="button" role="switch" aria-checked={p.lidarOn} onClick={p.onToggleLidar} className={item}>
                    <Radar size={18} aria-hidden="true" className="shrink-0 text-slate-200" />
                    <span className="flex-1 text-[15px] text-white">Show what LiDAR sees</span>
                    <span className={cx('text-sm', p.lidarOn ? 'font-semibold text-accent-300' : 'text-slate-300')}>{p.lidarOn ? 'On' : 'Off'}</span>
                  </button>
                </div>
              </>
            )}
          </Menu>
          {PANELS.map(({ id, label, icon: Icon }) => {
            const on = p.panels.includes(id);
            return (
              <button key={id} type="button" aria-label={label} title={label} aria-pressed={on} onClick={() => p.onPanel(id)} className={cx(barBtn, 'pointer-events-auto', p.labels && 'px-3', on ? 'bg-white text-slate-950' : 'text-white hover:bg-white/15')}>
                <Icon size={20} aria-hidden="true" /> {p.labels && label}
              </button>
            );
          })}
          <div className="hidden items-center sm:flex">
            {p.soundOn && p.labels && (
              <label className="pointer-events-auto flex items-center px-1">
                <span className="sr-only">Volume</span>
                <input type="range" min={0} max={1} step={0.05} value={p.volume} onChange={(e) => p.onVolume(Number(e.target.value))} className="w-20 accent-accent-400" />
              </label>
            )}
            <button type="button" aria-label={p.soundOn ? 'Sound on (mute)' : 'Sound off (unmute)'} title={p.soundOn ? 'Mute' : 'Turn sound on'} aria-pressed={p.soundOn} onClick={p.onToggleSound} className={cx(barBtn, 'pointer-events-auto text-white hover:bg-white/15')}>
              {p.soundOn ? <Volume2 size={20} /> : <VolumeX size={20} />}
            </button>
            <button type="button" aria-label="How it works" title="How it works" onClick={p.onInfo} className={cx(barBtn, 'pointer-events-auto text-white hover:bg-white/15')}>
              <Info size={20} />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
