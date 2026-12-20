import { useEffect, useRef } from 'react';
import type { RobotState, SimTelemetry } from '../sim/types';
import { Panel, SectionLabel, cx } from './primitives';

interface Props {
  state: RobotState | null;
  telemetry: SimTelemetry;
  policyLabel: string;
  regionLabel: string | null;
}

const HISTORY = 240;

/** Commanded (amber) vs measured (teal) forward speed over the last few seconds. */
function Sparkline({ cmd, est, act }: { cmd: number[]; est: number[]; act: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = Math.min(devicePixelRatio, 2);
    const w = c.clientWidth, h = c.clientHeight;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext('2d')!;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    const all = [...cmd, ...est, ...act, 0.2, -0.2];
    const lo = Math.min(...all), hi = Math.max(...all);
    const y = (v: number) => h - 4 - ((v - lo) / (hi - lo || 1)) * (h - 8);
    g.strokeStyle = 'rgba(148,163,184,0.25)';
    g.setLineDash([3, 4]);
    g.beginPath();
    g.moveTo(0, y(0));
    g.lineTo(w, y(0));
    g.stroke();
    g.setLineDash([]);
    const line = (vals: number[], color: string) => {
      g.strokeStyle = color;
      g.lineWidth = 1.75;
      g.beginPath();
      vals.forEach((v, i) => {
        const x = (i / (HISTORY - 1)) * w;
        if (i === 0) g.moveTo(x, y(v));
        else g.lineTo(x, y(v));
      });
      g.stroke();
    };
    line(cmd, '#fbbf24');
    line(act, '#5eead4');
    line(est, '#f9a8d4');
  });
  return <canvas ref={ref} className="h-16 w-full" aria-hidden="true" />;
}

function Row({ label, cmd, est, act, unit }: { label: string; cmd: number; est?: number; act: number; unit: string }) {
  return (
    <div className="grid grid-cols-[2.5rem_1fr_1fr_1fr] items-baseline gap-2 font-mono text-xs tabular-nums">
      <span className="font-sans text-slate-300">
        {label} <span className="text-[10px] text-slate-400">{unit}</span>
      </span>
      <span className="text-amber-300">{cmd.toFixed(2)}</span>
      <span className="text-pink-300">{est === undefined ? '—' : est.toFixed(2)}</span>
      <span className="text-teal-200">{act.toFixed(2)}</span>
    </div>
  );
}

function Stat({ label, value, warn }: { label: string; value: string; warn?: boolean }) {
  return (
    <div className="rounded-lg border border-white/5 bg-white/[0.03] px-2.5 py-1.5">
      <div className="text-[10px] uppercase tracking-wider text-slate-300">{label}</div>
      <div className={cx('font-mono text-sm tabular-nums', warn ? 'text-amber-300' : 'text-slate-100')}>{value}</div>
    </div>
  );
}

/** `compact` (small screens) keeps the cmd/actual table and three key stats so the robot stays visible. */
export function Telemetry({ state, telemetry, policyLabel, regionLabel, compact = false, paused = false }: Props & { compact?: boolean; paused?: boolean }) {
  const hist = useRef<{ cmd: number[]; est: number[]; act: number[] }>({
    cmd: Array(HISTORY).fill(0),
    est: Array(HISTORY).fill(0),
    act: Array(HISTORY).fill(0),
  });
  if (state) {
    const h = hist.current;
    h.est ??= Array(HISTORY).fill(0); // history kept across a hot reload predates the est series
    h.cmd.push(state.command.vx);
    h.est.push(state.estimate?.linearVelocity[0] ?? state.linearVelocityBase[0]);
    h.act.push(state.linearVelocityBase[0]);
    for (const k of ['cmd', 'est', 'act'] as const) if (h[k].length > HISTORY) h[k].shift();
  }
  const v = state?.linearVelocityBase ?? [0, 0, 0];
  const w = state?.angularVelocityBase ?? [0, 0, 0];
  const c = state?.command ?? { vx: 0, vy: 0, yawRate: 0 };
  const p = state?.pose.position ?? [0, 0, 0];
  const est = state?.estimate;
  return (
    <Panel className="pointer-events-auto w-[min(19rem,calc(100vw-1.5rem))] space-y-3 p-3.5" aria-label="Telemetry" role="region">
      <div className="flex items-center justify-between">
        <SectionLabel>Telemetry</SectionLabel>
        <span className="flex items-center gap-2 text-[10px] text-slate-300">
          <span className="inline-block h-0.5 w-3 bg-amber-300" /> cmd
          <span className="inline-block h-0.5 w-3 bg-pink-300" /> est.
          <span className="inline-block h-0.5 w-3 bg-teal-300" /> true
        </span>
      </div>
      {!compact && <Sparkline cmd={hist.current.cmd} est={hist.current.est} act={hist.current.act} />}
      <div className="space-y-1">
        <div className="grid grid-cols-[2.5rem_1fr_1fr_1fr] gap-2 text-[10px] uppercase tracking-wider text-slate-300">
          <span />
          <span>cmd</span>
          <span title="What the robot believes, from its own sensors">robot est.</span>
          <span title="Simulator ground truth">true</span>
        </div>
        <Row label="vx" cmd={c.vx} est={est?.linearVelocity[0]} act={v[0]} unit="m/s" />
        {!compact && <Row label="vy" cmd={c.vy} est={est?.linearVelocity[1]} act={v[1]} unit="m/s" />}
        <Row label="yaw" cmd={c.yawRate} est={est?.angularVelocity[2]} act={w[2]} unit="rad/s" />
      </div>
      <div className={cx('grid gap-1.5', compact ? 'grid-cols-3' : 'grid-cols-2')}>
        <Stat label="Policy" value={paused ? 'paused' : `${telemetry.policyHz.toFixed(0)} Hz`} />
        <Stat label="Inference" value={`${telemetry.inferenceMs.toFixed(2)} ms`} warn={telemetry.inferenceMs > 5} />
        {!compact && <Stat label="Physics" value={paused ? '—' : `${telemetry.simFps.toFixed(0)} Hz`} />}
        <Stat
          label="Real-time"
          value={paused ? '—' : `${(telemetry.realtimeFactor * 100).toFixed(0)}%`}
          warn={!paused && telemetry.realtimeFactor < 0.9}
        />
        {!compact && <Stat label="Render" value={`${telemetry.renderFps.toFixed(0)} fps`} warn={telemetry.renderFps < 30} />}
        {!compact && <Stat label="Base z" value={`${p[2].toFixed(2)} m`} />}
      </div>
      {!compact && <div className="space-y-0.5 border-t border-white/5 pt-2 text-[11px] text-slate-300">
        <div>
          Region: <span className="text-slate-200">{regionLabel ?? '—'}</span>
        </div>
        <div>
          Position (true): <span className="font-mono text-slate-200">{p[0].toFixed(2)}, {p[1].toFixed(2)}</span>
        </div>

        <div className="truncate">
          Policy: <span className="text-slate-200">{policyLabel}</span>
        </div>
      </div>}
      {est && (
        <div className={cx('text-[11px] text-slate-300', compact ? '' : '-mt-2')}>
          Odometry drift:{' '}
          <span className="font-mono text-pink-300">
            {est.odomError.xy.toFixed(2)} m · {est.odomError.yawDeg.toFixed(1)}°
          </span>{' '}
          <span className="text-slate-400">over {est.odomDistance.toFixed(1)} m</span>
        </div>
      )}
    </Panel>
  );
}
