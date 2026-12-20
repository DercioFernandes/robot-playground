import { useEffect, useRef, useState } from 'react';
import { ROBOTS, SCENES } from './config/catalog';
import { InputManager } from './input/InputManager';
import { SimRuntime } from './sim/SimRuntime';
import { baseUrl } from './sim/mujoco';

export default function App() {
  const host = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState('Loading');
  const [tel, setTel] = useState('');
  useEffect(() => {
    const rt = new SimRuntime(host.current!, { pixelRatio: Math.min(devicePixelRatio, 2), shadows: true, antialias: true });
    const input = new InputManager();
    const params = new URLSearchParams(location.search);
    const robot = ROBOTS[params.get('robot') ?? 'g1'];
    const scene = params.get('scene') ?? 'flat';
    (window as unknown as { rt: SimRuntime }).rt = rt;
    rt.onFrame = (dt) => {
      const a = input.sample(dt);
      rt.controller?.setVelocityCommand(a.forward * robot.maxSpeed.vx, a.left * robot.maxSpeed.vy, a.turn * robot.maxSpeed.wz);
    };
    const unsub = rt.subscribe(() => {
      const t = rt.telemetry;
      const s = rt.controller?.getState();
      setTel(`sim ${t.simFps.toFixed(0)}Hz policy ${t.policyHz.toFixed(0)}Hz rtf ${t.realtimeFactor.toFixed(2)} inf ${t.inferenceMs.toFixed(2)}ms render ${t.renderFps.toFixed(0)}fps | pos ${s?.pose.position.map((x) => x.toFixed(2)).join(',')} vx ${s?.linearVelocityBase[0].toFixed(2)} fallen ${s?.fallen}`);
    });
    rt.load({
      sceneId: scene,
      robotId: robot.id,
      policy: { onnx: baseUrl(robot.policy.onnx), config: baseUrl(robot.policy.config) },
      palette: { accent: 0x5eead4 },
      background: SCENES[scene]?.background ?? 0x0d1117,
      onProgress: setStatus,
    }).then(() => setStatus('ready'), (e) => { console.error(e); setStatus(`error: ${e.message}`); });
    return () => { unsub(); input.dispose(); rt.dispose(); };
  }, []);
  return (
    <div className="fixed inset-0 bg-slate-950 text-slate-100">
      <div ref={host} className="absolute inset-0" />
      <div className="absolute left-2 top-2 font-mono text-xs bg-black/60 p-2 rounded" data-testid="status">{status} {tel}</div>
    </div>
  );
}
