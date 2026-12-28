/**
 * Merges keyboard, gamepad and the on-screen joystick into one normalized command
 * in [-1, 1] for (forward, left, turnLeft). The UI scales it by the speed slider
 * and the robot's max speed before handing it to RobotController.
 */
export interface AxisCommand {
  forward: number;
  left: number;
  turn: number;
}

const KEYS: Record<string, keyof AxisCommand | `-${keyof AxisCommand}`> = {
  KeyW: 'forward', ArrowUp: 'forward',
  KeyS: '-forward', ArrowDown: '-forward',
  KeyA: 'turn', ArrowLeft: 'turn',
  KeyD: '-turn', ArrowRight: '-turn',
  KeyQ: 'left', KeyE: '-left',
};

const FLY_KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE']);

const DEADZONE = 0.15;
const dz = (v: number) => (Math.abs(v) < DEADZONE ? 0 : (v - Math.sign(v) * DEADZONE) / (1 - DEADZONE));

export class InputManager {
  private pressed = new Set<string>();
  private joystick: AxisCommand = { forward: 0, left: 0, turn: 0 };
  private smoothed: AxisCommand = { forward: 0, left: 0, turn: 0 };
  gamepadConnected = false;
  /** Last device that produced input, for the UI hint. */
  lastDevice: 'keyboard' | 'gamepad' | 'touch' | null = null;
  onAction?: (a: 'reset' | 'camera' | 'pause') => void;
  private prevButtons: boolean[] = [];

  constructor() {
    window.addEventListener('keydown', this.down);
    window.addEventListener('keyup', this.up);
    window.addEventListener('blur', this.clear);
    window.addEventListener('gamepadconnected', this.pad);
    window.addEventListener('gamepaddisconnected', this.pad);
  }

  /** Keys belong to the focused control (form fields, selects) or to an open modal, not the robot. */
  private isTyping(e: KeyboardEvent) {
    const t = e.target as HTMLElement | null;
    if (document.querySelector('[aria-modal="true"]')) return true;
    // arrow keys move between options of a focused radio group (WASD still drives)
    if (t instanceof Element && t.getAttribute('role') === 'radio' && e.key.startsWith('Arrow')) return true;
    // a slider only needs the arrow keys
    if (t instanceof HTMLInputElement && t.type === 'range') return e.key.startsWith('Arrow');
    return !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
  }

  /** While paused, hold no keys so the robot doesn't lurch on resume. */
  setEnabled(on: boolean) {
    this.enabled = on;
    if (!on) {
      this.pressed.clear();
      this.smoothed = { forward: 0, left: 0, turn: 0 };
    }
  }
  private enabled = true;

  /** Free camera: W A S D Q E fly the camera, so only the arrow keys drive the robot. */
  setFlyKeys(on: boolean) {
    this.flyKeys = on;
    if (on) for (const c of FLY_KEYS) this.pressed.delete(c);
  }
  private flyKeys = false;

  private down = (e: KeyboardEvent) => {
    if (this.isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
    if (KEYS[e.code]) {
      if (!this.enabled || (this.flyKeys && FLY_KEYS.has(e.code))) return;
      this.pressed.add(e.code);
      this.lastDevice = 'keyboard';
      if (e.code.startsWith('Arrow')) e.preventDefault();
    } else if (e.code === 'KeyR' && !e.repeat) this.onAction?.('reset');
    else if (e.code === 'KeyC' && !e.repeat) this.onAction?.('camera');
    else if (e.code === 'Space' && !e.repeat && !(e.target as HTMLElement)?.closest?.('button, a, [role="radio"], [role="slider"]')) {
      e.preventDefault();
      this.onAction?.('pause');
    }
  };

  private up = (e: KeyboardEvent) => {
    this.pressed.delete(e.code);
  };

  private clear = () => this.pressed.clear();

  private pad = () => {
    this.gamepadConnected = Array.from(navigator.getGamepads?.() ?? []).some(Boolean);
  };

  setJoystick(forward: number, left: number, turn: number) {
    this.joystick = { forward, left, turn };
    if (forward || left || turn) this.lastDevice = 'touch';
  }

  /** Sample all devices; `dt` drives a short ramp so key taps feel smooth. */
  sample(dt: number): AxisCommand {
    const raw: AxisCommand = { forward: 0, left: 0, turn: 0 };
    for (const code of this.pressed) {
      const k = KEYS[code];
      if (k.startsWith('-')) raw[k.slice(1) as keyof AxisCommand] -= 1;
      else raw[k as keyof AxisCommand] += 1;
    }
    const pads = navigator.getGamepads?.() ?? [];
    for (const gp of pads) {
      if (!gp) continue;
      const f = -dz(gp.axes[1] ?? 0), l = -dz(gp.axes[0] ?? 0), t = -dz(gp.axes[2] ?? 0);
      if (f || l || t) this.lastDevice = 'gamepad';
      raw.forward += f;
      raw.left += l;
      raw.turn += t;
      const b = gp.buttons.map((x) => x.pressed);
      if (b[3] && !this.prevButtons[3]) this.onAction?.('reset'); // Y / triangle
      if (b[2] && !this.prevButtons[2]) this.onAction?.('camera'); // X / square
      this.prevButtons = b;
      break;
    }
    raw.forward += this.joystick.forward;
    raw.left += this.joystick.left;
    raw.turn += this.joystick.turn;
    const k = 1 - Math.exp(-dt * 10);
    for (const key of ['forward', 'left', 'turn'] as const) {
      const target = Math.max(-1, Math.min(1, raw[key]));
      this.smoothed[key] += (target - this.smoothed[key]) * k;
      if (Math.abs(this.smoothed[key]) < 1e-3) this.smoothed[key] = 0;
    }
    return { ...this.smoothed };
  }

  dispose() {
    window.removeEventListener('keydown', this.down);
    window.removeEventListener('keyup', this.up);
    window.removeEventListener('blur', this.clear);
    window.removeEventListener('gamepadconnected', this.pad);
    window.removeEventListener('gamepaddisconnected', this.pad);
  }
}
