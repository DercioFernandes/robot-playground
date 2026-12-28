import { TriangleAlert, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AgentBrain } from './agent/AgentBrain';
import { RobotAgentBridge } from './agent/AgentBridge';
import { AgentRobot } from './agent/AgentRobot';
import { loadLabels, type LabelsDoc } from './agent/roomMap';
import { ProxyTransport } from './agent/transport';
import { ROBOTS, SCENES } from './config/catalog';
import { InputManager } from './input/InputManager';
import { EstimatedLocalization, GroundTruthLocalization, type LocalizationService } from './nav/LocalizationService';
import { ClassicalNavigator, navSummary, type NavStatus, type RegionOption } from './nav/NavigationService';
import { floorAt, loadRegions, regionAt, type RegionsDoc } from './nav/regions';
import { SoundEngine } from './audio/SoundEngine';
import type { CameraMode, RenderQuality } from './render/SceneRenderer';
import { SimRuntime } from './sim/SimRuntime';
import { baseUrl } from './sim/mujoco';
import { MovePlayer } from './sim/sonic/MovePlayer';
import type { SonicPilot } from './sim/sonic/SonicPilot';
import type { RobotState, SimTelemetry } from './sim/types';
import { AgentConsole } from './ui/AgentConsole';
import { Controls } from './ui/Controls';
import { InfoDrawer } from './ui/InfoDrawer';
import { Minimap } from './ui/Minimap';
import { NavControls, type NavMode } from './ui/NavControls';
import { Joystick } from './ui/Joystick';
import { SonicControls, type SonicStatus } from './ui/SonicControls';
import { Telemetry } from './ui/Telemetry';
import { TopBar, type PanelId } from './ui/TopBar';
import { Panel } from './ui/primitives';

const isTouch = () =>
  matchMedia('(pointer: coarse)').matches || new URLSearchParams(location.search).has('touch');
const isSmall = () => innerWidth < 768;
/** Mission log width when docked beside the scene (27.5rem). */
const LOG_WIDTH = 440;
const NAV_ACTIVE = new Set(['following', 'turning', 'blocked', 'recovering', 'waiting']);

function initialQuality(): RenderQuality {
  const low = isTouch() || isSmall();
  return { pixelRatio: Math.min(devicePixelRatio, low ? 1.25 : 2), shadows: !low, antialias: !low };
}

function readUrl(): { robot: string; scene: string } {
  const p = new URLSearchParams(location.search);
  const robot = ROBOTS[p.get('robot') ?? ''] ? p.get('robot')! : 'g1';
  const scene = p.get('scene') ?? '';
  // A scene named in the URL loads even if it is not in the robot's picker list yet
  // (scenes under construction, screenshots); unknown ids fall back to the default.
  return { robot, scene: ROBOTS[robot].scenes.includes(scene) || SCENES[scene] ? scene : ROBOTS[robot].defaultScene };
}

/** Services the future agent / navigation phases plug into (exposed on window.playground for debugging). */
export interface PlaygroundServices {
  runtime: SimRuntime;
  /** The robot's belief (navigation, agent). */
  localization: LocalizationService;
  /** Simulator truth: debug panels only. */
  truth: GroundTruthLocalization;
  /** Classical navigation (room picker / map goals). The agent does not use it. */
  navigation: ClassicalNavigator;
  /** Agent mode: Claude drives through the robot's sensors and motion primitives (not the classical planner). */
  agent: { body: AgentRobot; bridge: RobotAgentBridge; brain: AgentBrain };
  /** Recorded dances and gestures (G1 with SONIC on). */
  moves: MovePlayer;
  regions: () => RegionsDoc | null;
}

export default function App() {
  const host = useRef<HTMLDivElement>(null);
  const rtRef = useRef<SimRuntime | null>(null);
  const inputRef = useRef<InputManager | null>(null);
  const regionsRef = useRef<RegionsDoc | null>(null);
  const labelsRef = useRef<LabelsDoc | null>(null);
  const speedRef = useRef(0.7);
  const initial = useMemo(readUrl, []);
  const [robotId, setRobotId] = useState(initial.robot);
  const [sceneId, setSceneId] = useState(initial.scene);
  const [loading, setLoading] = useState<string | null>('Starting physics engine');
  const [error, setError] = useState<string | null>(null);
  const [camera, setCamera] = useState<CameraMode>('follow');
  const [speed, setSpeed] = useState(0.7);
  const [paused, setPaused] = useState(false);
  /** Open panels, oldest first. Narrow screens show only the newest. */
  const [panels, setPanels] = useState<PanelId[]>([]);
  const [logOpen, setLogOpen] = useState(false);
  /** The caption over the scene covers requests from this log index on. */
  const [hiddenBefore, setHiddenBefore] = useState(0);
  const [lidarOn, setLidarOn] = useState(false);
  const [soundOn, setSoundOn] = useState(false);
  const [volume, setVolume] = useState(0.7);
  const sound = useRef<SoundEngine | null>(null);
  if (!sound.current) sound.current = new SoundEngine();
  if (import.meta.env.DEV) (window as unknown as { __sound?: SoundEngine }).__sound = sound.current;
  const [info, setInfo] = useState(false);
  const closeInfo = useCallback(() => setInfo(false), []);
  // pausing drops held keys so the robot doesn't lurch on resume
  useEffect(() => inputRef.current?.setEnabled(!paused), [paused]);
  useEffect(() => inputRef.current?.setFlyKeys(camera === 'free'), [camera]);
  const [state, setState] = useState<RobotState | null>(null);
  const [telemetry, setTelemetry] = useState<SimTelemetry>({ simFps: 0, renderFps: 0, realtimeFactor: 1, inferenceMs: 0, policyHz: 0 });
  const [regions, setRegions] = useState<RegionsDoc | null>(null);
  const [slowWarning, setSlowWarning] = useState(false);
  const [slowDismissed, setSlowDismissed] = useState(false);
  const [device, setDevice] = useState<'keyboard' | 'gamepad' | 'touch' | null>(null);
  const [small, setSmall] = useState(isSmall);
  const [labels, setLabels] = useState<{ id: string; label: string; x: number; y: number }[]>([]);
  const touch = useMemo(isTouch, []);
  const services = useRef<PlaygroundServices | null>(null);
  const [navMode, setNavModeState] = useState<NavMode>('manual');
  const [navStatus, setNavStatus] = useState<NavStatus>({ state: 'idle', goal: null, path: [], route: [] });
  const [navOptions, setNavOptions] = useState<RegionOption[]>([]);
  const [navUnavailable, setNavUnavailable] = useState<string | null>(null);

  const sonicRef = useRef<SonicPilot | null>(null);
  const [sonic, setSonic] = useState<SonicStatus>({ state: 'off' });

  speedRef.current = speed;

  // --- runtime lifecycle -----------------------------------------------------
  useEffect(() => {
    const rt = new SimRuntime(host.current!, initialQuality());
    const input = new InputManager();
    rtRef.current = rt;
    inputRef.current = input;
    const robot = () => rt.controller;
    const regionsGetter = () => regionsRef.current;
    const moves = new MovePlayer(() => rt.activeSonic, () => rt.perception?.upright(0.45) ?? true);
    services.current = {
      runtime: rt,
      localization: new EstimatedLocalization(() => rt.perception, robot, regionsGetter),
      truth: new GroundTruthLocalization(robot, regionsGetter),
      navigation: new ClassicalNavigator(
        () => rt.perception,
        robot,
        regionsGetter,
        () => ROBOTS[rt.controller?.robotId ?? 'g1'].nav,
        () => speedRef.current,
      ),
      agent: (() => {
        const body = new AgentRobot(() => rt.perception, robot, () => labelsRef.current, (w) => rt.captureEye(w));
        const bridge = new RobotAgentBridge(body, moves);
        const brain = new AgentBrain(new ProxyTransport(), bridge, (why) => {
          body.stop('cancelled', why);
          moves.stop();
        });
        return { body, bridge, brain };
      })(),
      moves,
      regions: regionsGetter,
    };
    (window as unknown as { playground: PlaygroundServices }).playground = services.current;
    const nav = services.current.navigation;
    const agent = services.current.agent;
    rt.autopilot = (t, dt) => {
      nav.tick(t, dt);
      agent.body.tick(t, dt);
      // Walking somewhere ends a move.
      if (nav.active || agent.body.busy) moves.stop();
      moves.tick(t);
    };
    const unsubNav = nav.onStatus(setNavStatus);
    input.onAction = (a) => {
      if (a === 'reset') {
        nav.reset();
        agent.brain.cancel('Robot reset.');
        rt.reset();
      }
      else if (a === 'pause') {
        rt.setPaused(!rt.isPaused);
        setPaused(rt.isPaused);
      } else if (a === 'camera') {
        setCamera((c) => {
          const order: CameraMode[] = ['follow', 'orbit', 'free', 'map', 'eye'];
          const next = order[(order.indexOf(c) + 1) % order.length];
          rt.setCameraMode(next);
          return next;
        });
      }
    };
    let tookOver = false;
    rt.onFrame = (dt) => {
      const ctl = rt.controller;
      if (!ctl) return;
      const snd = sound.current;
      if (snd?.enabled) {
        // presentation only (audio): the true pose picks the room for the shop door chime
        const p = ctl.getBasePose().position;
        const doc = regionsRef.current;
        snd.tick(rt, dt, doc ? (regionAt(doc, p[0], p[1], p[2])?.id ?? null) : null);
      }
      const a = input.sample(dt);
      if (Math.abs(a.forward) + Math.abs(a.left) + Math.abs(a.turn) >= 0.15) moves.stop();
      if (nav.active) {
        // Driving by hand takes over from the navigator.
        if (Math.abs(a.forward) + Math.abs(a.left) + Math.abs(a.turn) < 0.15) return;
        nav.cancel('Cancelled: you took manual control.');
      }
      if (agent.body.busy || agent.brain.running) {
        if (Math.abs(a.forward) + Math.abs(a.left) + Math.abs(a.turn) < 0.15) {
          if (agent.body.busy) return;
        } else {
          tookOver = true;
          agent.brain.cancel('Cancelled: you took manual control.');
        }
      } else if (Math.abs(a.forward) + Math.abs(a.left) + Math.abs(a.turn) < 0.15) tookOver = false;
      // Driving clears the last answer off the scene, but the press that ended a run leaves its notice up.
      else if (!tookOver) setHiddenBefore(agent.brain.log.length);
      const r = ROBOTS[ctl.robotId].maxSpeed;
      const s = speedRef.current;
      ctl.setVelocityCommand(a.forward * r.vx * s, a.left * r.vy * s, a.turn * r.wz * Math.max(s, 0.5));
    };
    const unsub = rt.subscribe(() => setTelemetry(rt.telemetry));
    return () => {
      unsub();
      unsubNav();
      input.dispose();
      rt.dispose();
      rtRef.current = null;
    };
  }, []);

  // --- load robot + scene (lazy: only the selected pair is fetched) ------------
  useEffect(() => {
    const rt = rtRef.current;
    if (!rt) return;
    let cancelled = false;
    const robot = ROBOTS[robotId];
    const scene = SCENES[sceneId];
    setLoading(`Loading ${robot.name}`);
    setError(null);
    const url = new URL(location.href);
    url.searchParams.set('robot', robotId);
    url.searchParams.set('scene', sceneId);
    history.replaceState(null, '', url);
    regionsRef.current = null;
    setRegions(null);
    sound.current?.setScene(sceneId);
    services.current?.navigation.reset();
    services.current?.agent.brain.cancel('Robot or scene changed.');
    setHiddenBefore(services.current?.agent.brain.log.length ?? 0);
    rt.renderer.setRegions([], {});
    Promise.all([
      rt.load({
        sceneId,
        robotId,
        policy: { onnx: baseUrl(robot.policy.onnx), config: baseUrl(robot.policy.config) },
        palette: { accent: 0x5eead4 },
        background: scene.background,
        eye: robot.eye,
        estimator: robot.estimator,
        lidar: robot.lidar,
        depth: robot.depth,
        latencyMs: robot.latencyMs,
        outdoor: SCENES[sceneId]?.outdoor,
        onProgress: (m) => !cancelled && setLoading(m),
      }),
      loadRegions(sceneId).catch(() => null),
      loadLabels(sceneId),
    ])
      .then(([, doc, labels]) => {
        if (cancelled) return;
        regionsRef.current = doc;
        labelsRef.current = labels;
        setRegions(doc);
        rt.renderer.setMapExtent(scene.mapExtent, scene.mapFollow ?? false);
        if (doc) rt.renderer.setRegions(doc.regions, Object.fromEntries(doc.floors.map((f) => [f.id, f.z])));
        // The robot localizes on its saved map for this floor, if one was built.
        rt.perception?.setContext({ scene: sceneId, robot: robotId, floors: doc?.floors ?? [{ id: 'ground', z: 0 }] });
        rt.setCameraMode(camera);
        services.current?.moves.notify();
        setLoading(null);
      })
      .catch((e: Error) => {
        if (cancelled) return;
        console.error(e);
        setError(e.message);
        setLoading(null);
      });
    return () => {
      cancelled = true;
    };
    // camera intentionally not a dependency: switching camera must not reload
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robotId, sceneId]);

  // --- UI tick: robot state at 10 Hz, map labels, slow-device watchdog --------
  useEffect(() => {
    let slowFor = 0;
    let degraded = 0;
    const id = setInterval(() => {
      const rt = rtRef.current;
      const ctl = rt?.controller;
      if (!rt || !ctl || !rt.isLoaded) return;
      setState(ctl.getState());
      setDevice(inputRef.current?.lastDevice ?? null);
      const t = rt.telemetry;
      if (!rt.isPaused && t.policyHz > 0 && (t.realtimeFactor < 0.85 || t.renderFps < 24)) slowFor += 0.1;
      else slowFor = Math.max(0, slowFor - 0.05);
      if (slowFor > 3 && degraded < 2) {
        // Degrade gracefully: drop shadows, then resolution.
        degraded++;
        rt.renderer.setQuality(degraded === 1 ? { pixelRatio: 1, shadows: false, antialias: false } : { pixelRatio: 0.75, shadows: false, antialias: false });
        slowFor = 0;
      }
      setSlowWarning(degraded >= 2 && slowFor > 2);
      const doc = regionsRef.current;
      if (doc && rt.renderer.getCameraMode() === 'map') {
        const floor = floorAt(doc, ctl.getBasePose().position[2]);
        rt.renderer.visibleFloor = floor.id;
        const out: { id: string; label: string; x: number; y: number }[] = [];
        for (const r of doc.regions) {
          if (r.floor !== floor.id) continue;
          const pt = rt.renderer.projectToScreen(r.waypoint.x, r.waypoint.y, floor.z);
          if (pt) out.push({ id: r.id, label: r.label, ...pt });
        }
        setLabels(out);
      } else setLabels((l) => (l.length ? [] : l));
    }, 100);
    return () => clearInterval(id);
  }, []);

  // Classical mode: refresh which rooms are reachable (1 Hz; uses the robot's estimate only).
  useEffect(() => {
    if (navMode !== 'classical') return;
    const refresh = () => {
      const nav = services.current?.navigation;
      if (!nav || !rtRef.current?.isLoaded) return;
      setNavUnavailable(nav.unavailableReason());
      const next = nav.regionOptions();
      setNavOptions((old) => (JSON.stringify(old) === JSON.stringify(next) ? old : next));
    };
    refresh();
    const id = setInterval(refresh, 1000);
    return () => clearInterval(id);
  }, [navMode, regions]);

  // SONIC is opt-in: its code and models load only when switched on, then stay loaded.
  const enableSonic = useCallback(async () => {
    try {
      if (!sonicRef.current) {
        setSonic({ state: 'loading', message: 'Preparing' });
        const { SonicPilot } = await import('./sim/sonic/SonicPilot');
        sonicRef.current = await SonicPilot.load((message) => setSonic({ state: 'loading', message }));
        sonicRef.current.onError = (message) => {
          rtRef.current?.setSonic(null);
          services.current?.moves.notify();
          setSonic({ state: 'error', message });
        };
      }
      rtRef.current?.setSonic(sonicRef.current);
      services.current?.moves.notify();
      setSonic({ state: 'on' });
    } catch (e) {
      console.error('SONIC', e);
      setSonic({ state: 'error', message: (e as Error).message });
    }
  }, []);
  const disableSonic = useCallback(() => {
    rtRef.current?.setSonic(null);
    services.current?.moves.notify();
    setSonic({ state: 'off' });
  }, []);
  const onSonicStyle = useCallback((mode: number | null) => {
    if (sonicRef.current) sonicRef.current.style = mode;
  }, []);

  const setNavMode = useCallback((m: NavMode) => {
    setNavModeState(m);
    if (m !== 'classical') services.current?.navigation.cancel(m === 'agent' ? 'Switched to the agent.' : 'Switched to manual driving.');
    if (m !== 'agent') services.current?.agent.brain.cancel('Switched away from the agent.');
  }, []);
  /** Navigation status takes over the caption from an older answer. */
  const clearCaption = () => setHiddenBefore(services.current?.agent.brain.log.length ?? 0);
  /** A move and walking cannot share the legs, so the button ends whatever is walking. */
  const onMove = useCallback(() => {
    const s = services.current;
    if (s?.navigation.active) s.navigation.cancel('Cancelled: you started a move.');
    if (s?.agent.brain.running) s.agent.brain.cancel('Cancelled: you started a move.');
  }, []);
  const onNavGo = useCallback((id: string) => {
    clearCaption();
    services.current?.navigation.goToRegion(id);
  }, []);
  const onNavCancel = useCallback(() => services.current?.navigation.cancel('Stopped.'), []);
  const onMapGoal = useCallback((x: number, y: number) => {
    clearCaption();
    services.current?.navigation.goToPoint(x, y);
  }, []);

  // Phones: the camera feed is a short 16:9 band, so don't let a panel cover it.
  useEffect(() => {
    if (camera === 'eye' && isSmall()) setPanels([]);
  }, [camera]);

  const onCamera = useCallback((m: CameraMode) => {
    setCamera(m);
    rtRef.current?.setCameraMode(m);
  }, []);

  const onRobot = (id: string) => {
    if (id === robotId) return;
    const r = ROBOTS[id];
    setRobotId(id);
    setSceneId(r.scenes.includes(sceneId) ? sceneId : r.defaultScene);
  };

  const onTeleport = (floorId: string) => {
    const rt = rtRef.current;
    const doc = regionsRef.current;
    const ctl = rt?.controller;
    if (!rt || !doc || !ctl) return;
    // Arrive at the first region on that floor tagged as stairs, else the first region.
    const onFloor = doc.regions.filter((r) => r.floor === floorId);
    const target = onFloor.find((r) => r.tags.includes('stairs')) ?? onFloor[0];
    const floor = doc.floors.find((f) => f.id === floorId)!;
    const { x, y, yaw } = target.waypoint;
    const nav = services.current?.navigation;
    if (nav?.active) nav.cancel('Cancelled: the robot was moved to another floor.');
    else nav?.reset();
    services.current?.agent.brain.cancel('The robot was moved to another floor.');
    rt.teleport(x, y, ctl.getSpawnHeightNear([x, y, floor.z + 0.5]), yaw);
  };

  const region = useMemo(() => (state && regions ? services.current?.truth?.getCurrentRegion() ?? null : null), [state, regions]);
  const floor = state && regions ? floorAt(regions, state.pose.position[2]) : null;
  const robot = ROBOTS[robotId];
  // re-evaluated on every render (the UI ticks at 10 Hz), so resizing moves things
  const dock = innerWidth >= 1024 ? LOG_WIDTH : 0;
  const inset = logOpen ? dock : 0;
  const free = innerWidth - inset;
  // all panels together need width, or on short windows more width: they then share the row with the caption
  const roomy = (free >= 940 && innerHeight >= 900) || (free >= 1180 && innerHeight >= 760);
  const shown = roomy ? panels : panels.slice(-1);
  // a phone held sideways: panels sit beside the caption, never over it
  const short = innerHeight <= 500;
  const onOcclude = useCallback((top: number | null) => rtRef.current?.renderer.setBottomOcclusion(top), []);
  useEffect(() => rtRef.current?.renderer.setRightInset(inset), [inset]);
  const onPanel = (id: PanelId) => setPanels((open) => (shown.includes(id) ? open.filter((x) => x !== id) : [...open.filter((x) => x !== id), id]));
  const onMapOpen = useCallback((open: boolean) => setPanels((o) => (open ? [...o.filter((x) => x !== 'map'), 'map'] : o.filter((x) => x !== 'map'))), []);

  useEffect(() => {
    const onResize = () => setSmall(isSmall());
    addEventListener('resize', onResize);
    return () => removeEventListener('resize', onResize);
  }, []);

  return (
    <>
    <div id="app-shell" className="fixed inset-0 overflow-hidden bg-[#15130f] font-sans text-slate-100">
      <main ref={host} className="absolute inset-0" aria-label={`${robot.name} simulation`} />

      {/* region labels in map view */}
      <div className="pointer-events-none absolute inset-0 z-10" aria-hidden="true">
        {labels.map((l) => (
          <span
            key={l.id}
            className="absolute -translate-x-1/2 -translate-y-1/2 whitespace-nowrap rounded-md bg-slate-950/80 px-2 py-0.5 text-[11px] font-medium text-slate-100 ring-1 ring-white/20"
            style={{ left: l.x, top: l.y }}
          >
            {l.label}
          </span>
        ))}
      </div>

      {/* everything over the scene; narrows when the mission log is docked beside it */}
      <div className="pointer-events-none absolute inset-y-0 left-0 z-20" style={{ right: inset }}>
        {services.current && (
          <AgentConsole
            brain={services.current.agent.brain}
            body={services.current.agent.body}
            active={navMode === 'agent'}
            onActivate={() => setNavMode('agent')}
            logOpen={logOpen}
            onLog={setLogOpen}
            dock={dock}
            small={small}
            disabled={!!loading || !!error}
            hiddenBefore={hiddenBefore}
            leftInset={(free >= 900 || (short && !small)) && shown.includes('drive') ? 320 : 0}
            rightInset={(free < 900 && (!short || small)) || innerHeight >= 900 ? 0 : shown.includes('telemetry') ? 320 : shown.includes('map') && !roomy ? 256 : 0}
            short={short}
            paused={paused}
            onReset={() => setHiddenBefore(0)}
            nav={navMode === 'classical' && navStatus.state !== 'idle' ? { text: navSummary(navStatus), active: NAV_ACTIVE.has(navStatus.state), onStop: onNavCancel } : null}
            hint={
              touch
                ? 'Drive with the joystick, or tell the robot what to do.'
                : camera === 'free'
                  ? 'W A S D fly the camera, Q and E go down and up. Arrow keys drive the robot.'
                  : 'Drive with W A S D, or tell the robot what to do.'
            }
            canDance={services.current.moves.available}
            joystick={touch && !(shown.includes('drive') && innerHeight < 700) ? <Joystick onChange={(f, t) => inputRef.current?.setJoystick(f, 0, t)} /> : null}
            onOcclude={onOcclude}
          />
        )}

        <TopBar
          robotId={robotId}
          sceneId={sceneId}
          loading={!!loading}
          camera={camera}
          panels={shown}
          onPanel={onPanel}
          labels={innerWidth - inset >= 960}
          lidarOn={lidarOn}
          onToggleLidar={() =>
            setLidarOn((on) => {
              if (rtRef.current) rtRef.current.renderer.lidarVisible = !on;
              return !on;
            })
          }
          onRobot={onRobot}
          onScene={setSceneId}
          onCamera={onCamera}
          onInfo={() => setInfo(true)}
          soundOn={soundOn}
          volume={volume}
          onToggleSound={() => {
            const on = !soundOn;
            setSoundOn(on);
            void sound.current?.setEnabled(on);
          }}
          onVolume={(v) => {
            setVolume(v);
            sound.current?.setVolume(v);
          }}
        />

        {/* sensor captions: which sensor is shown and how faithful it is (hidden while a panel needs the room) */}
        {!loading && (camera === 'eye' || lidarOn) && (roomy || shown.length === 0) && (
          <div className="absolute left-1/2 top-16 z-10 flex w-max max-w-[min(26rem,calc(100%-1.5rem))] -translate-x-1/2 flex-col items-center gap-1.5 sm:top-20">
            {camera === 'eye' && (
              <span className="rounded-full bg-slate-950/90 px-3 py-1 text-[13px] text-slate-200">
                <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-red-400 align-middle" aria-hidden="true" />
                {ROBOTS[robotId].eye.label} · {ROBOTS[robotId].eye.hfov}° HFOV
              </span>
            )}
            {lidarOn && (
              <p className="rounded-xl bg-slate-950/90 px-3 py-1.5 text-center text-[13px] leading-snug text-slate-200">
                {ROBOTS[robotId].lidar.label}
                {camera === 'eye' && <span className="text-slate-300"> · projected onto the camera</span>}
                <span className="block text-slate-300">{ROBOTS[robotId].lidar.note}</span>
              </p>
            )}
          </div>
        )}

        {/* panels: Drive on the left, Map and Telemetry on the right, all under the header and above the input bar */}
        {shown.includes('drive') && (
          <div className="pointer-events-auto absolute left-3 top-16 z-10 max-h-[calc(100dvh-9.5rem)] overflow-y-auto rounded-2xl [scrollbar-color:#4a4037_transparent] [scrollbar-width:thin] sm:left-4 sm:top-20 sm:max-h-[calc(100dvh-12rem)] [@media(max-height:500px)]:top-16! [@media(max-height:500px)]:max-h-[calc(100dvh-4.5rem)]!">
            <Controls
              freeCam={camera === 'free'}
              speed={speed}
              onSpeed={setSpeed}
              paused={paused}
              onPause={() => {
                const rt = rtRef.current!;
                rt.setPaused(!rt.isPaused);
                setPaused(rt.isPaused);
              }}
              onReset={() => {
                services.current?.navigation.reset();
                services.current?.agent.brain.cancel('Robot reset.');
                rtRef.current?.reset();
              }}
              floors={regions && regions.floors.length > 1 ? regions.floors : []}
              currentFloor={floor?.id ?? null}
              onTeleport={onTeleport}
              device={device}
              touch={touch}
            >
              <NavControls
                mode={navMode}
                onMode={setNavMode}
                status={navStatus}
                options={navOptions}
                floorLabels={Object.fromEntries((regions?.floors ?? []).map((f) => [f.id, f.label]))}
                unavailable={navUnavailable}
                onGo={onNavGo}
                onCancel={onNavCancel}
              />
              {robotId === 'g1' && !touch && <SonicControls status={sonic} onEnable={enableSonic} onDisable={disableSonic} onStyle={onSonicStyle} moves={services.current?.moves ?? null} onMove={onMove} />}
            </Controls>
          </div>
        )}
        <div className="absolute right-3 top-16 z-10 flex items-start gap-3 sm:right-4 sm:top-20 [@media(max-height:500px)]:top-16!">
          {shown.includes('map') && !loading && (
            <Minimap runtime={rtRef.current} regions={regions} open onOpen={onMapOpen} small={small} wide={roomy} nav={services.current?.navigation ?? null} navMode={navMode} navStatus={navStatus} onGoal={onMapGoal} onCancelNav={onNavCancel} />
          )}
          {shown.includes('telemetry') && (
            <div className="pointer-events-auto max-h-[calc(100dvh-9.5rem)] overflow-y-auto rounded-2xl [scrollbar-color:#4a4037_transparent] [scrollbar-width:thin] sm:max-h-[calc(100dvh-12rem)] [@media(max-height:500px)]:max-h-[calc(100dvh-4.5rem)]!">
              <Telemetry state={state} telemetry={telemetry} policyLabel={robotId === 'g1' && sonic.state === 'on' ? 'GEAR-SONIC' : robot.policy.label} regionLabel={region?.label ?? null} compact={small} paused={paused} />
            </div>
          )}
        </div>
      </div>

      {slowWarning && !slowDismissed && (
        <div role="status" className="pointer-events-none absolute inset-x-3 top-20 z-30 flex justify-center">
          <Panel className="pointer-events-auto flex max-w-sm items-center gap-2 py-1.5 pl-3 pr-1.5 text-xs text-amber-100">
            <TriangleAlert size={15} className="shrink-0 text-amber-300" />
            This device can't keep up with real time, so the simulation runs in slow motion.
            <button
              type="button"
              aria-label="Dismiss warning"
              onClick={() => setSlowDismissed(true)}
              className="grid h-8 w-8 shrink-0 place-items-center rounded-lg text-amber-200 hover:bg-white/10"
            >
              <X size={15} />
            </button>
          </Panel>
        </div>
      )}

      {paused && !loading && (
        <div role="status" className="pointer-events-none absolute left-1/2 top-1/2 z-10 -translate-x-1/2 -translate-y-1/2">
          <span className="rounded-full border border-white/15 bg-slate-950/85 px-4 py-1.5 text-sm font-medium text-slate-100">
            Paused
          </span>
        </div>
      )}

      {(loading || error) && (
        <div className="absolute inset-0 z-30 grid place-items-center bg-[#15130f]/70 backdrop-blur-sm" role="status" aria-live="polite">
          <Panel className="w-[min(22rem,calc(100vw-2rem))] p-5 text-center">
            {error ? (
              <>
                <p className="text-sm font-semibold text-rose-200">Couldn't start the simulation</p>
                <p className="mt-2 break-words font-mono text-xs text-slate-300">{error}</p>
                <p className="mt-3 text-sm text-slate-300">
                  {/fetch|network|load failed/i.test(error) ? 'Part of the simulation did not download. Check your connection, then reload.' : 'It needs WebAssembly and WebGL 2. Try a recent Chrome, Edge, Firefox or Safari.'}
                </p>
                <button type="button" onClick={() => location.reload()} className="mt-4 min-h-11 rounded-full bg-accent-400 px-5 text-[15px] font-medium text-slate-950 hover:bg-accent-300">
                  Reload
                </button>
              </>
            ) : (
              <>
                <div className="mx-auto mb-4 h-1 w-40 overflow-hidden rounded-full bg-white/10">
                  <div className="h-full w-1/3 rounded-full bg-accent-400 motion-reduce:w-full motion-reduce:opacity-70 motion-safe:animate-[loadbar_1.2s_ease-in-out_infinite]" />
                </div>
                <p className="text-sm font-medium text-slate-100">{robot.name}</p>
                <p className="mt-1 text-xs text-slate-300">{loading}</p>
              </>
            )}
          </Panel>
        </div>
      )}

    </div>
    <InfoDrawer open={info} onClose={closeInfo} />
    </>
  );
}
