/**
 * AgentBridge: the tools a language-model agent gets, and their execution.
 *
 *   chat -> Claude (tool use, via proxy/) -> AgentBridge.execute(call) -> AgentRobot
 *
 * The agent is its own way of navigating: it reads the robot's sensors and its
 * labelled floor plan, plans a route through doors itself, and moves with small
 * motion primitives. It does not call the classical planner (owner decision).
 */
import type { AgentRobot } from './AgentRobot';
import { MAX_WALK_TO_M } from './AgentRobot';

export interface ToolDefinition {
  name: string;
  description: string;
  input_schema: {
    type: 'object';
    properties: Record<string, unknown>;
    required?: string[];
    additionalProperties?: false;
  };
}

export interface ToolCall {
  name: string;
  input: Record<string, unknown>;
}

export interface ToolResult {
  ok: boolean;
  /** JSON-serializable payload returned to the model. */
  content: unknown;
  error?: string;
}

const empty = { type: 'object' as const, properties: {}, additionalProperties: false as const };

export const AGENT_TOOLS: ToolDefinition[] = [
  {
    name: 'observe',
    description:
      "Read the robot's sensors: its pose estimate on its map (x, y in metres, heading in degrees counter-clockwise from +x), which room that puts it in, whether it is upright, and the nearest obstacle in 12 directions around it from LiDAR and depth camera (dir_deg 0 = straight ahead, +90 = left, -90 = right). Call it before moving and whenever a move fails.",
    input_schema: empty,
  },
  {
    name: 'list_rooms',
    description:
      "The labelled floor plan of the robot's current floor: rooms (id, label, centre point) and the doorways between them (point, passable, and approach points 0.6 m into each room on either side of the doorway). Use it to plan a route: room centre -> approach point in this room -> approach point in the next room -> ... -> target room centre.",
    input_schema: empty,
  },
  {
    name: 'walk_to',
    description: `Walk in a straight line to a point on the map (metres), turning to face it first. At most ${MAX_WALK_TO_M} m per call. Stops and reports 'blocked' if an obstacle is in the way, 'stuck' if it makes no progress. Returns the outcome and the new pose. Walls are not avoided: pick points with a clear straight line (use doorway approach points).`,
    input_schema: {
      type: 'object',
      properties: { x: { type: 'number' }, y: { type: 'number' } },
      required: ['x', 'y'],
      additionalProperties: false,
    },
  },
  {
    name: 'walk',
    description: 'Walk straight ahead by a distance in metres (-1 to 4; negative backs up). Stops early if blocked.',
    input_schema: {
      type: 'object',
      properties: { distance_m: { type: 'number', minimum: -1, maximum: 4 } },
      required: ['distance_m'],
      additionalProperties: false,
    },
  },
  {
    name: 'turn',
    description: 'Turn in place by an angle in degrees (positive = left / counter-clockwise, -180 to 180).',
    input_schema: {
      type: 'object',
      properties: { degrees: { type: 'number', minimum: -180, maximum: 180 } },
      required: ['degrees'],
      additionalProperties: false,
    },
  },
  {
    name: 'stop',
    description: 'Stop moving and stand still.',
    input_schema: empty,
  },
];

export interface AgentBridge {
  readonly enabled: boolean;
  readonly tools: ToolDefinition[];
  execute(call: ToolCall): Promise<ToolResult>;
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** Runs tool calls on the robot. Motion tools resolve when the motion ends. */
export class RobotAgentBridge implements AgentBridge {
  readonly enabled = true;
  readonly tools = AGENT_TOOLS;
  constructor(readonly body: AgentRobot) {}

  async execute(call: ToolCall): Promise<ToolResult> {
    const b = this.body;
    const i = call.input ?? {};
    switch (call.name) {
      case 'observe':
        return { ok: true, content: b.observe() };
      case 'list_rooms':
        return { ok: true, content: b.listRooms() };
      case 'walk_to': {
        const x = num(i.x), y = num(i.y);
        if (x === null || y === null) return { ok: false, content: null, error: 'walk_to needs numeric x and y.' };
        const r = await b.walkTo(x, y);
        return { ok: r.ok, content: r };
      }
      case 'walk': {
        const d = num(i.distance_m);
        if (d === null) return { ok: false, content: null, error: 'walk needs numeric distance_m.' };
        const r = await b.walk(d);
        return { ok: r.ok, content: r };
      }
      case 'turn': {
        const d = num(i.degrees);
        if (d === null) return { ok: false, content: null, error: 'turn needs numeric degrees.' };
        const r = await b.turn(d);
        return { ok: r.ok, content: r };
      }
      case 'stop':
        b.stop('cancelled', 'Stopped by the agent.');
        return { ok: true, content: { stopped: true } };
      default:
        return { ok: false, content: null, error: `Unknown tool "${call.name}".` };
    }
  }
}
