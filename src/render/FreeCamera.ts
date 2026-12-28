import * as THREE from 'three';

/**
 * Free-fly camera: not tied to the robot.
 *  - drag (mouse or one finger) to look around
 *  - W A S D to fly, Q / E down / up, Shift to go faster
 *  - mouse wheel or a two-finger pinch to move forward / back
 * Arrow keys keep driving the robot (InputManager leaves them alone).
 */
export class FreeCamera {
  enabled = false;
  private yaw = 0;
  private pitch = 0;
  private keys = new Set<string>();
  private dragging: number | null = null;
  private last = { x: 0, y: 0 };
  private touches = new Map<number, { x: number; y: number }>();
  private pinch = 0;
  private readonly fwd = new THREE.Vector3();
  private readonly right = new THREE.Vector3();

  constructor(
    private readonly camera: THREE.PerspectiveCamera,
    private readonly el: HTMLElement,
  ) {
    el.addEventListener('pointerdown', this.onDown);
    window.addEventListener('pointermove', this.onMove);
    window.addEventListener('pointerup', this.onUp);
    window.addEventListener('pointercancel', this.onUp);
    el.addEventListener('wheel', this.onWheel, { passive: false });
    window.addEventListener('keydown', this.onKey);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onBlur);
  }

  /** Start flying from wherever the camera is now. */
  enable(): void {
    this.enabled = true;
    const d = this.camera.getWorldDirection(new THREE.Vector3());
    this.yaw = Math.atan2(-d.x, -d.z);
    this.pitch = Math.asin(THREE.MathUtils.clamp(d.y, -1, 1));
    this.apply();
  }

  disable(): void {
    this.enabled = false;
    this.keys.clear();
    this.dragging = null;
    this.touches.clear();
  }

  /** A point a few metres ahead on the ground plane under the view, for the shadow frustum. */
  focusPoint(out = new THREE.Vector3()): THREE.Vector3 {
    this.camera.getWorldDirection(this.fwd);
    const p = this.camera.position;
    // where the view ray meets the floor if it is looking down, else 6 m ahead
    const t = this.fwd.y < -0.15 ? Math.min(12, (p.y - 0) / -this.fwd.y) : 6;
    return out.copy(p).addScaledVector(this.fwd, t);
  }

  update(dt: number): void {
    if (!this.enabled) return;
    const speed = (this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 9 : 3) * dt;
    const f = (this.keys.has('KeyW') ? 1 : 0) - (this.keys.has('KeyS') ? 1 : 0);
    const r = (this.keys.has('KeyD') ? 1 : 0) - (this.keys.has('KeyA') ? 1 : 0);
    const u = (this.keys.has('KeyE') ? 1 : 0) - (this.keys.has('KeyQ') ? 1 : 0);
    if (!f && !r && !u) return;
    this.camera.getWorldDirection(this.fwd);
    this.right.crossVectors(this.fwd, this.camera.up).normalize();
    const p = this.camera.position;
    p.addScaledVector(this.fwd, f * speed).addScaledVector(this.right, r * speed);
    p.y += u * speed;
  }

  dispose(): void {
    this.el.removeEventListener('pointerdown', this.onDown);
    window.removeEventListener('pointermove', this.onMove);
    window.removeEventListener('pointerup', this.onUp);
    window.removeEventListener('pointercancel', this.onUp);
    this.el.removeEventListener('wheel', this.onWheel);
    window.removeEventListener('keydown', this.onKey);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onBlur);
  }

  private apply(): void {
    this.pitch = THREE.MathUtils.clamp(this.pitch, -1.5, 1.5);
    this.camera.rotation.set(this.pitch, this.yaw, 0, 'YXZ');
    this.camera.updateMatrixWorld();
  }

  private isTyping(e: KeyboardEvent): boolean {
    const t = e.target as HTMLElement | null;
    return !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
  }

  private onKey = (e: KeyboardEvent) => {
    if (!this.enabled || this.isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
    this.keys.add(e.code);
  };

  private onKeyUp = (e: KeyboardEvent) => {
    this.keys.delete(e.code);
  };

  private onBlur = () => this.keys.clear();

  // Dragging the robot is caught earlier (capture phase, propagation stopped), so it never reaches here.
  private onDown = (e: PointerEvent) => {
    if (!this.enabled) return;
    e.preventDefault(); // no text selection while dragging to look
    if (e.pointerType === 'touch') {
      this.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.touches.size === 2) this.pinch = this.pinchDistance();
    }
    if (this.dragging === null && (e.pointerType === 'touch' || e.button === 0 || e.button === 2)) {
      this.dragging = e.pointerId;
      this.last = { x: e.clientX, y: e.clientY };
    }
  };

  private onMove = (e: PointerEvent) => {
    if (!this.enabled) return;
    if (this.touches.has(e.pointerId)) this.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.touches.size === 2) {
      const d = this.pinchDistance();
      this.dolly((d - this.pinch) * 0.02);
      this.pinch = d;
      return;
    }
    if (e.pointerId !== this.dragging) return;
    const k = 0.0045;
    this.yaw -= (e.clientX - this.last.x) * k;
    this.pitch -= (e.clientY - this.last.y) * k;
    this.last = { x: e.clientX, y: e.clientY };
    this.apply();
  };

  private onUp = (e: PointerEvent) => {
    this.touches.delete(e.pointerId);
    if (e.pointerId === this.dragging) this.dragging = null;
  };

  private onWheel = (e: WheelEvent) => {
    if (!this.enabled) return;
    e.preventDefault();
    this.dolly(-Math.sign(e.deltaY) * Math.min(2, Math.abs(e.deltaY) / 100));
  };

  private dolly(m: number): void {
    this.camera.getWorldDirection(this.fwd);
    this.camera.position.addScaledVector(this.fwd, m);
  }

  private pinchDistance(): number {
    const [a, b] = [...this.touches.values()];
    return Math.hypot(a.x - b.x, a.y - b.y);
  }
}
