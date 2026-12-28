import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';

const STACK = [
  { k: 'Physics', v: 'MuJoCo 4.2 compiled to WebAssembly steps the robot at 200 Hz in this tab.' },
  { k: 'Policy', v: 'A neural network trained with reinforcement learning (mjlab) runs at 50 Hz through ONNX Runtime Web, in about 0.2 ms per step.' },
  { k: 'Control', v: 'Your keys set a velocity command. The policy reads it with the robot\u2019s sensor readings, then outputs joint targets for PD motors, 5 ms later as on hardware.' },
  { k: 'Sensors', v: 'No ground truth reaches the robot: a noisy, biased IMU, an attitude filter, quantized encoders, a leg-odometry velocity estimate and a LiDAR (Livox MID-360 on G1, Unitree L1 on Go2) at the mounts in Unitree\u2019s robot descriptions.' },
  { k: 'Maps', v: 'Each robot mapped the house with its own LiDAR (scan-matching SLAM) and now localizes on that map with a particle filter. The minimap shows what it believes: its map, live scan, particles and pose.' },
  { k: 'Rendering', v: 'three.js draws the exact geometry MuJoCo simulates. Furniture is decoration, and simple boxes do the colliding.' },
  { k: 'Agent', v: 'Tell the robot what to do and Claude drives it from its own camera, LiDAR and map, one small move at a time. The mission log shows every step and camera frame.' },
];

export function InfoDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement as HTMLElement | null;
    // everything behind the drawer becomes inert: no focus, no clicks, hidden from AT
    const app = document.getElementById('app-shell');
    app?.setAttribute('inert', '');
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      else if (e.key === 'Tab') {
        const items = panelRef.current?.querySelectorAll<HTMLElement>('button, a[href], [tabindex]:not([tabindex="-1"])');
        if (!items?.length) return;
        const first = items[0], last = items[items.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      app?.removeAttribute('inert');
      opener?.focus?.();
    };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/40 backdrop-blur-[2px]" onClick={onClose}>
      <aside
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="info-title"
        onClick={(e) => e.stopPropagation()}
        className="h-full w-[min(26rem,100vw)] overflow-y-auto border-l border-white/10 bg-slate-950/95 p-6 shadow-2xl motion-safe:animate-[slidein_0.25s_ease-out]"
      >
        <div className="mb-6 flex items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-300">How it works</p>
            <h2 id="info-title" className="mt-1 text-xl font-semibold text-white">
              A robot simulation with no server
            </h2>
          </div>
          <button ref={closeRef} type="button" aria-label="Close" onClick={onClose} className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 hover:text-white">
            <X size={18} />
          </button>
        </div>
        <ol className="space-y-4">
          {STACK.map((s, i) => (
            <li key={s.k} className="grid grid-cols-[2rem_1fr] gap-3">
              <span className="grid h-7 w-7 place-items-center rounded-full border border-accent-300/30 font-mono text-xs text-accent-200">{i + 1}</span>
              <div>
                <h3 className="text-sm font-semibold text-slate-100">{s.k}</h3>
                <p className="mt-0.5 text-sm leading-relaxed text-slate-300">{s.v}</p>
              </div>
            </li>
          ))}
        </ol>
        <div className="mt-8 rounded-xl border border-white/10 bg-white/[0.03] p-4 text-xs leading-relaxed text-slate-300">
          <p className="font-semibold text-slate-300">Layers</p>
          <p className="mt-1 font-mono text-xs text-slate-300">UI → AgentBridge → Navigation / Localization → RobotController → ONNX policy → MuJoCo</p>
          <p className="mt-3">
            Robots: Unitree G1 and Go2 models (BSD-3-Clause), set up for mjlab. Placeholder policies: mjlab G1 velocity (Apache-2.0) and a community
            Go2 velocity policy trained with unitree_rl_mjlab. House plan: Sears “The Magnolia” (1921, public domain). Furniture, textures and sky: Poly Haven and ambientCG (CC0). Full credits are in ATTRIBUTION.md.
          </p>
        </div>
      </aside>
    </div>
  );
}
