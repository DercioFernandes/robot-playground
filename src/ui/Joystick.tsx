import { useEffect, useRef, useState } from 'react';

/** On-screen joystick: up/down = forward/back, left/right = turn. Calls onChange with values in [-1, 1]. */
export function Joystick({ onChange }: { onChange: (forward: number, turn: number) => void }) {
  const base = useRef<HTMLDivElement>(null);
  const [knob, setKnob] = useState({ x: 0, y: 0, active: false });
  const R = 52;
  // Removed while held (a run starts, the log opens): let go, or the robot keeps walking.
  const release = useRef(onChange);
  useEffect(() => {
    release.current = onChange;
  });
  useEffect(() => () => release.current(0, 0), []);

  const update = (clientX: number, clientY: number) => {
    const rect = base.current!.getBoundingClientRect();
    let dx = clientX - (rect.left + rect.width / 2);
    let dy = clientY - (rect.top + rect.height / 2);
    const d = Math.hypot(dx, dy);
    if (d > R) {
      dx = (dx / d) * R;
      dy = (dy / d) * R;
    }
    setKnob({ x: dx, y: dy, active: true });
    onChange(-dy / R, -dx / R);
  };
  const end = () => {
    setKnob({ x: 0, y: 0, active: false });
    onChange(0, 0);
  };

  return (
    <div
      ref={base}
      role="application"
      aria-label="Movement joystick"
      className="pointer-events-auto relative h-36 w-36 touch-none select-none rounded-full border border-white/15 bg-slate-950/50 backdrop-blur-md"
      onPointerDown={(e) => {
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          /* synthetic or already-released pointer */
        }
        update(e.clientX, e.clientY);
      }}
      onPointerMove={(e) => knob.active && update(e.clientX, e.clientY)}
      onPointerUp={end}
      onPointerCancel={end}
    >
      <div className="absolute inset-0 grid place-items-center text-xs font-semibold tracking-widest text-slate-300">
        <span className="absolute top-2">FWD</span>
        <span className="absolute bottom-2">BACK</span>
      </div>
      <div
        className="absolute left-1/2 top-1/2 h-14 w-14 rounded-full border border-accent-200/50 bg-accent-300/30 shadow-[0_0_24px_rgba(255,106,71,0.35)]"
        style={{ transform: `translate(calc(-50% + ${knob.x}px), calc(-50% + ${knob.y}px))` }}
      />
    </div>
  );
}
