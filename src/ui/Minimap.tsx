import { ChevronDown, Compass, Eye, Map as MapIcon, Maximize2, Minimize2, ScanLine, Square, Undo2 } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { OccupancyGrid } from '../nav/grid';
import { navSummary, type ClassicalNavigator, type NavStatus } from '../nav/NavigationService';
import type { NavMode } from './NavControls';
import type { RobotPerception } from '../nav/perception';
import { pointInPolygon, type Region, type RegionsDoc } from '../nav/regions';
import type { Pose2D } from '../nav/scan2d';
import type { SimRuntime } from '../sim/SimRuntime';
import { Panel, cx } from './primitives';

interface Props {
  runtime: SimRuntime | null;
  regions: RegionsDoc | null;
  open: boolean;
  onOpen: (open: boolean) => void;
  small: boolean;
  /** Enlarging is offered only on wide screens (below that it would cover the telemetry panel). */
  wide: boolean;
  /** Reports the panel's top edge (px from the viewport top), or null when hidden, so the 3D view can keep the robot above it. */
  onOcclude?: (top: number | null) => void;
  nav?: ClassicalNavigator | null;
  navMode?: NavMode;
  navStatus?: NavStatus;
  /** Tap on the map in Classical mode: drive to this map-frame point. */
  onGoal?: (x: number, y: number) => void;
  onCancelNav?: () => void;
}

const NAV_ACTIVE = new Set(['following', 'turning', 'blocked', 'recovering', 'waiting']);

/** View options survive the remount when the layout moves the map (wide <-> narrow). */
const viewPrefs = { expanded: false, headingUp: false, ghost: false };

interface MapLayer {
  grid: OccupancyGrid;
  stamp: number;
  canvas: HTMLCanvasElement;
  origin: [number, number];
  height: number;
}

/** Grid to a coloured image: walls light, free space dark, unknown transparent. */
function renderGrid(grid: OccupancyGrid, stamp: number): MapLayer {
  const img = grid.toImage(6);
  const src = img.pixels;
  const px = new Uint8ClampedArray(src.length);
  const W = img.width, H = img.height;
  const wall = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H && src[(y * W + x) * 4] < 100;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const g = src[i];
      // walls are drawn one cell thicker so they survive downscaling
      if (g < 100 || wall(x + 1, y) || wall(x, y + 1) || wall(x + 1, y + 1)) {
        px[i] = 240; px[i + 1] = 230; px[i + 2] = 214; px[i + 3] = 255;
      } else if (g > 230) {
        px[i] = 78; px[i + 1] = 68; px[i + 2] = 58; px[i + 3] = 240; // free
      } else px[i + 3] = 0; // unknown
    }
  const canvas = document.createElement('canvas');
  canvas.width = img.width;
  canvas.height = img.height;
  canvas.getContext('2d')!.putImageData(new ImageData(px, img.width, img.height), 0, 0);
  return { grid, stamp, canvas, origin: img.origin, height: img.height };
}

function regionOf(doc: RegionsDoc | null, floor: string | null, pose: Pose2D | null): Region | null {
  if (!doc || !pose) return null;
  return doc.regions.find((r) => (!floor || r.floor === floor) && pointInPolygon(pose.x, pose.y, r.polygon)) ?? null;
}

function statusText(p: RobotPerception, small: boolean): string {
  if (p.mode === 'localizing') {
    const u = p.uncertainty();
    return `${small ? 'Localized' : 'Localized (LiDAR)'}${u !== null ? ` · ±${Math.max(0.01, u).toFixed(2)} m` : ''}`;
  }
  if (p.mode === 'mapping') {
    const n = p.slam?.stats.scans ?? 0;
    if (p.slam && p.slam.inserted < 6) return small ? 'SLAM · drive to map' : 'Mapping · drive around';
    return small ? `SLAM · ${n}` : `Mapping (SLAM) · ${n} sweeps`;
  }
  return small ? 'Odometry only' : 'Odometry only · no map';
}

/**
 * HUD minimap: what the robot believes. Its map (saved, or being built), its
 * current LiDAR scan, the particle cloud and its pose estimate. The true pose
 * can be overlaid for comparison (debug, off by default).
 */
export function Minimap({ runtime, regions, open, onOpen, small, wide, onOcclude, nav, navMode, navStatus, onGoal, onCancelNav }: Props) {
  const view = useRef<{ cx: number; cy: number; s: number; rot: number; x: number; y: number } | null>(null);
  const navRef = useRef(nav);
  navRef.current = nav;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const pillRef = useRef<HTMLButtonElement>(null);
  const hideRef = useRef<HTMLButtonElement>(null);
  const toggled = useRef(false);
  const [expandedPref, setExpanded] = useState(viewPrefs.expanded);
  const [headingUp, setHeadingUp] = useState(viewPrefs.headingUp);
  const [ghost, setGhost] = useState(viewPrefs.ghost);
  const expanded = expandedPref && wide;
  // When navigation ends, Re-map appears where Stop was: hold it back briefly so a
  // double click on Stop can't start a re-map, and keep the outcome on the pill.
  const navActiveNow = !!navStatus && NAV_ACTIVE.has(navStatus.state);
  const [remapHold, setRemapHold] = useState(false);
  const [recentEnd, setRecentEnd] = useState(false);
  const wasNav = useRef(false);
  useEffect(() => {
    const ended = wasNav.current && !navActiveNow;
    wasNav.current = navActiveNow;
    if (!ended) return;
    setRemapHold(true);
    setRecentEnd(true);
    const a = setTimeout(() => setRemapHold(false), 1500);
    const b = setTimeout(() => setRecentEnd(false), 6000);
    return () => {
      clearTimeout(a);
      clearTimeout(b);
      setRemapHold(false);
      setRecentEnd(false);
    };
  }, [navActiveNow]);
  useEffect(() => {
    Object.assign(viewPrefs, { expanded: expandedPref, headingUp, ghost });
  }, [expandedPref, headingUp, ghost]);

  // Keyboard focus follows the open/close toggle.
  useEffect(() => {
    if (!toggled.current) return;
    toggled.current = false;
    (open ? hideRef.current : pillRef.current)?.focus();
  }, [open]);
  const toggle = (v: boolean) => {
    toggled.current = true;
    onOpen(v);
  };

  // Tell the 3D view how much of the screen bottom the panel covers.
  useLayoutEffect(() => {
    if (!onOcclude) return;
    const el = panelRef.current;
    if (!open || !el) {
      onOcclude(null);
      return;
    }
    const report = () => onOcclude(el.getBoundingClientRect().top);
    report();
    const ro = new ResizeObserver(report);
    ro.observe(el);
    addEventListener('resize', report);
    return () => {
      ro.disconnect();
      removeEventListener('resize', report);
      onOcclude(null);
    };
  }, [open, expanded, onOcclude]);
  const [info, setInfo] = useState<{ status: string; region: string | null; mode: string; note: string | null }>({
    status: '',
    region: null,
    mode: 'off',
    note: null,
  });
  const layer = useRef<MapLayer | null>(null);

  // Header text at 4 Hz.
  useEffect(() => {
    const id = setInterval(() => {
      const p = runtime?.perception;
      if (!p) return;
      const pose = p.pose() ?? p.odomPose();
      const r = regionOf(regions, p.floor, pose);
      setInfo((old) => {
        const next = { status: statusText(p, small), region: r?.label ?? null, mode: p.mode, note: p.note };
        return JSON.stringify(old) === JSON.stringify(next) ? old : next;
      });
    }, 250);
    return () => clearInterval(id);
  }, [runtime, regions, small]);

  // Canvas at ~15 Hz.
  useEffect(() => {
    if (!open) return;
    let raf = 0, last = 0;
    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      if (now - last < 66) return;
      last = now;
      const c = canvasRef.current;
      const p = runtime?.perception;
      if (!c || !p) return;
      const dpr = Math.min(devicePixelRatio, 2);
      const w = c.clientWidth, h = c.clientHeight;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const g = c.getContext('2d')!;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      g.fillStyle = 'rgba(22,19,15,0.6)';
      g.fillRect(0, 0, w, h);

      const pose = p.pose() ?? p.odomPose();
      const grid = p.grid();
      if (grid) {
        // live SLAM map: re-render every ~1 s; saved map: once
        const stamp = p.mode === 'mapping' ? Math.floor((p.slam?.stats.scans ?? 0) / 10) : -1;
        if (!layer.current || layer.current.grid !== grid || layer.current.stamp !== stamp) layer.current = renderGrid(grid, stamp);
      } else layer.current = null;

      const s = (expanded ? 26 : 22) * (w / 224); // px per metre
      const rot = headingUp ? Math.PI / 2 - pose.theta : 0;
      const cxp = w / 2, cyp = h / 2 + (headingUp ? h * 0.15 : 0);
      const cr = Math.cos(rot), sr = Math.sin(rot);
      view.current = { cx: cxp, cy: cyp, s, rot, x: pose.x, y: pose.y };
      const toScreen = (x: number, y: number): [number, number] => {
        const dx = x - pose.x, dy = y - pose.y;
        return [cxp + s * (cr * dx - sr * dy), cyp - s * (sr * dx + cr * dy)];
      };

      // world transform (y up)
      g.save();
      g.translate(cxp, cyp);
      g.scale(s, -s);
      g.rotate(rot);
      g.translate(-pose.x, -pose.y);
      // faint 2 m grid, so motion shows even without a map
      {
        const span = Math.hypot(w, h) / s / 2 + 2;
        g.strokeStyle = 'rgba(148,163,184,0.12)';
        g.lineWidth = 1 / s;
        g.beginPath();
        for (let k = Math.floor((pose.x - span) / 2) * 2; k <= pose.x + span; k += 2) {
          g.moveTo(k, pose.y - span);
          g.lineTo(k, pose.y + span);
        }
        for (let k = Math.floor((pose.y - span) / 2) * 2; k <= pose.y + span; k += 2) {
          g.moveTo(pose.x - span, k);
          g.lineTo(pose.x + span, k);
        }
        g.stroke();
      }
      const L = layer.current;
      if (L) {
        g.save();
        g.translate(L.origin[0], L.origin[1] + L.height * L.grid.res);
        g.scale(L.grid.res, -L.grid.res);
        g.imageSmoothingEnabled = false;
        g.drawImage(L.canvas, 0, 0);
        g.restore();
      }
      // particles
      const a = p.mode === 'localizing' ? p.amcl : null;
      if (a) {
        g.fillStyle = 'rgba(244,114,182,0.55)';
        const r = 0.6 / s;
        for (let i = 0; i < a.x.length; i += 2) g.fillRect(a.x[i] - r, a.y[i] - r, 2 * r, 2 * r);
      }
      // classical navigation: live obstacles the map didn't have, the path and the goal
      const nv = navRef.current;
      const cm = nv?.costmap;
      if (cm && cm.liveObstacles > 0) {
        g.fillStyle = 'rgba(250,204,21,0.95)';
        const span = Math.hypot(w, h) / s / 2 + 0.5;
        const x0 = Math.max(0, cm.cellX(pose.x - span)), x1 = Math.min(cm.width - 1, cm.cellX(pose.x + span));
        const y0 = Math.max(0, cm.cellY(pose.y - span)), y1 = Math.min(cm.height - 1, cm.cellY(pose.y + span));
        for (let cy = y0; cy <= y1; cy++)
          for (let cx = x0; cx <= x1; cx++)
            if (cm.isLive(cy * cm.width + cx)) g.fillRect(cm.ox + cx * cm.res - cm.res / 2, cm.oy + cy * cm.res - cm.res / 2, cm.res * 2, cm.res * 2);
      }
      const ns = nv?.getStatus();
      if (ns && ns.path.length > 1 && NAV_ACTIVE.has(ns.state)) {
        g.strokeStyle = 'rgba(255,106,71,0.95)';
        g.lineWidth = 2.5 / s;
        g.lineJoin = 'round';
        g.lineCap = 'round';
        g.beginPath();
        g.moveTo(ns.path[0][0], ns.path[0][1]);
        for (let i = 1; i < ns.path.length; i++) g.lineTo(ns.path[i][0], ns.path[i][1]);
        g.stroke();
      }
      g.restore();
      if (ns?.goal && (NAV_ACTIVE.has(ns.state) || ns.state === 'arrived')) {
        const [gu, gv] = toScreen(ns.goal.x, ns.goal.y);
        g.strokeStyle = ns.state === 'arrived' ? 'rgba(110,231,183,0.95)' : 'rgba(255,106,71,0.95)';
        g.fillStyle = 'rgba(22,19,15,0.6)';
        g.lineWidth = 2;
        g.beginPath();
        g.arc(gu, gv, 6, 0, 2 * Math.PI);
        g.fill();
        g.stroke();
        g.beginPath();
        g.arc(gu, gv, 2, 0, 2 * Math.PI);
        g.fillStyle = g.strokeStyle;
        g.fill();
      }

      // current scan (robot frame, placed at the estimate)
      const sc = p.lastScan;
      if (sc) {
        g.fillStyle = 'rgba(56,189,248,0.9)';
        const c0 = Math.cos(pose.theta), s0 = Math.sin(pose.theta);
        const step = Math.max(1, Math.floor(sc.count / 500));
        for (let i = 0; i < sc.count; i += step) {
          const x = sc.xy[i * 2], y = sc.xy[i * 2 + 1];
          const [u, v] = toScreen(pose.x + c0 * x - s0 * y, pose.y + s0 * x + c0 * y);
          g.fillRect(u - 0.9, v - 0.9, 1.8, 1.8);
        }
      }

      // room labels on this floor
      if (regions) {
        g.font = '500 10px ui-sans-serif, system-ui, sans-serif';
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        g.lineWidth = 3;
        g.strokeStyle = 'rgba(22,19,15,0.85)';
        g.fillStyle = 'rgba(226,232,240,0.9)';
        const boxes: number[][] = [[cxp - 12, cyp - 12, cxp + 12, cyp + 12]]; // keep the robot clear
        if (headingUp) boxes.push([w - 28, 0, w, 28]); // and the north marker
        for (const r of regions.regions) {
          if (p.floor && r.floor !== p.floor) continue;
          const [u, v] = toScreen(r.waypoint.x, r.waypoint.y);
          const half = g.measureText(r.label).width / 2 + 3;
          if (u - half < 2 || v < 8 || u + half > w - 2 || v > h - 8) continue;
          // skip labels that would overlap one already drawn
          if (boxes.some(([a, b, c, d]) => u - half < c && u + half > a && v - 7 < d && v + 7 > b)) continue;
          boxes.push([u - half, v - 7, u + half, v + 7]);
          g.strokeText(r.label, u, v);
          g.fillText(r.label, u, v);
        }
      }

      // the robot: estimate + uncertainty
      const u = p.uncertainty();
      if (u !== null) {
        g.strokeStyle = 'rgba(244,114,182,0.6)';
        g.lineWidth = 1;
        g.beginPath();
        g.arc(cxp, cyp, Math.max(13, u * 2 * s), 0, 2 * Math.PI); // 2-sigma, at least clear of the arrow
        g.stroke();
      }
      drawArrow(g, cxp, cyp, -(pose.theta + rot), p.mode === 'off' ? '#f59e0b' : '#f472b6', false);

      // truth ghost (debug only), on top as an outline with a line to the estimate
      if (ghost && runtime?.controller?.sensors) {
        const t = runtime.controller.sensors.trueImuPose();
        const [tu, tv] = toScreen(t.x, t.y);
        g.strokeStyle = 'rgba(74,222,128,0.9)';
        g.lineWidth = 1.5;
        g.setLineDash([3, 2]);
        g.beginPath();
        g.moveTo(cxp, cyp);
        g.lineTo(tu, tv);
        g.stroke();
        g.setLineDash([]);
        drawArrow(g, tu, tv, -(t.yaw + rot), 'rgba(74,222,128,0.95)', true);
      }

      if (headingUp) {
        // north marker
        const [nx, ny] = [w - 14 - 9 * Math.sin(rot), 14 - 9 * Math.cos(rot)];
        g.fillStyle = 'rgba(226,232,240,0.85)';
        g.font = '600 9px ui-sans-serif, system-ui, sans-serif';
        g.fillText('N', nx, ny);
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [open, runtime, regions, expanded, headingUp, ghost]);

  const p = runtime?.perception;
  if (!p) return null;
  const navActive = !!navStatus && NAV_ACTIVE.has(navStatus.state);
  const navLine = navStatus && navStatus.state !== 'idle' ? navSummary(navStatus) : null;
  // the collapsed pill: live status while navigating, then the outcome for a few seconds
  const pillNav = navActive ? navLine : recentEnd && navStatus?.message ? navStatus.message : recentEnd ? navLine : null;
  const tapToGo = navMode === 'classical' && !!onGoal;
  const onCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const v = view.current;
    if (!tapToGo || !v) return;
    const r = e.currentTarget.getBoundingClientRect();
    const a = (e.clientX - r.left - v.cx) / v.s, b = (v.cy - (e.clientY - r.top)) / v.s;
    const c = Math.cos(v.rot), sn = Math.sin(v.rot);
    onGoal!(v.x + c * a + sn * b, v.y - sn * a + c * b);
  };

  if (!open) {
    return (
      <button
        ref={pillRef}
        type="button"
        onClick={() => toggle(true)}
        aria-expanded={false}
        aria-controls="robot-map-panel"
        aria-label={`Robot map: ${pillNav ?? info.region ?? 'show'}`}
        className={cx(
          'pointer-events-auto flex max-w-[calc(100vw-1.5rem)] items-center gap-2 rounded-full border bg-slate-950/85 px-3.5 py-2 text-xs shadow-lg backdrop-blur-md hover:bg-slate-900/80',
          pillNav ? 'border-accent-300/40 text-accent-100' : 'border-white/10 text-slate-200',
        )}
      >
        <MapIcon size={15} className="shrink-0 text-pink-300" />
        <span className="truncate">{pillNav ?? info.region ?? 'Robot map'}</span>
      </button>
    );
  }

  const btn = 'grid h-8 w-8 place-items-center rounded-lg text-slate-300 hover:bg-white/10 hover:text-white';
  return (
    <Panel
      className={cx('pointer-events-auto flex flex-col p-2', expanded ? 'w-[min(24rem,calc(100vw-1.5rem))]' : small ? 'w-[11.5rem]' : 'w-[15rem]')}
      role="region"
      aria-label="Robot map"
      id="robot-map-panel"
      ref={panelRef}
      tabIndex={-1}
      style={{ outline: 'none' }}
    >
      <div className="flex items-center gap-1 px-1 pb-1.5">
        <div className="min-w-0 flex-1">
          <p className="truncate text-xs font-semibold text-white">{info.region ?? (info.mode === 'off' ? 'Robot map' : 'Unlabelled area')}</p>
          <p className={cx('truncate text-[11px]', navLine ? 'text-accent-200' : 'text-slate-300')} title={navLine ?? info.note ?? info.status}>
            {navLine ?? info.status}
          </p>
        </div>
        {wide && (
          <button type="button" className={btn} aria-label={expanded ? 'Shrink map' : 'Enlarge map'} title={expanded ? 'Shrink map' : 'Enlarge map'} onClick={() => setExpanded((e) => !e)}>
            {expanded ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
          </button>
        )}
        <button ref={hideRef} type="button" className={btn} aria-label="Hide map" title="Hide map" aria-expanded={true} onClick={() => toggle(false)}>
          <ChevronDown size={16} />
        </button>
      </div>
      <canvas
        ref={canvasRef}
        onClick={onCanvasClick}
        className={cx('aspect-square w-full rounded-xl', tapToGo && 'cursor-crosshair')}
        aria-label={`Robot's map with its position, LiDAR scan and particle cloud${tapToGo ? '. Tap a spot to send the robot there (or use the room picker in Controls).' : ''}`}
        role="img"
      />
      <div className="flex items-center gap-1 pt-1.5">
        <button type="button" className={cx(btn, headingUp && 'bg-accent-300/15 text-accent-200')} aria-pressed={headingUp} aria-label="Heading up" title="Heading up" onClick={() => setHeadingUp((v) => !v)}>
          <Compass size={15} />
        </button>
        <button type="button" className={cx(btn, ghost && 'bg-emerald-300/15 text-emerald-200')} aria-pressed={ghost} aria-label="Show true pose (debug)" title="Show true pose (debug)" onClick={() => setGhost((v) => !v)}>
          <Eye size={15} />
        </button>
        <div className="flex-1" />
        {navActive && onCancelNav ? (
          <button
            type="button"
            onClick={() => {
              onCancelNav();
              panelRef.current?.focus(); // not onto Re-map, which takes this slot
            }}
            className="flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg bg-white/10 px-2 text-[11px] text-slate-100 hover:bg-white/15"
            title="Stop navigating"
            aria-label="Stop navigation"
          >
            <Square size={12} aria-hidden="true" /> Stop
          </button>
        ) : info.mode === 'mapping' ? (
          <button type="button" onClick={() => void p.localizeOnSavedMap()} className="flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[11px] text-slate-200 hover:bg-white/10" title="Stop mapping and go back to the saved map">
            <Undo2 size={14} /> {small ? 'Stop' : 'Stop mapping'}
          </button>
        ) : (
          <button type="button" disabled={remapHold} onClick={() => p.startMapping()} className="flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[11px] text-slate-200 hover:bg-white/10 disabled:opacity-40" title="Build a new map from here with SLAM as you drive">
            <ScanLine size={14} /> Re-map
          </button>
        )}
      </div>
      {ghost && <p className="px-1 pt-1 text-[11px] text-emerald-200/90">Green: true pose (debug only, not used by the robot)</p>}
    </Panel>
  );
}

function drawArrow(g: CanvasRenderingContext2D, x: number, y: number, angle: number, color: string, dashed: boolean) {
  g.save();
  g.translate(x, y);
  g.rotate(angle);
  g.beginPath();
  g.moveTo(9, 0);
  g.lineTo(-6, 5.5);
  g.lineTo(-3, 0);
  g.lineTo(-6, -5.5);
  g.closePath();
  if (dashed) {
    g.setLineDash([2, 2]);
    g.strokeStyle = color;
    g.lineWidth = 1.5;
    g.stroke();
  } else {
    g.fillStyle = color;
    g.strokeStyle = 'rgba(22,19,15,0.9)';
    g.lineWidth = 1.5;
    g.fill();
    g.stroke();
  }
  g.restore();
}
