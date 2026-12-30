/**
 * AgentBridge: the tools a language-model agent gets, and their execution.
 *
 *   chat -> Claude (tool use, via proxy/) -> AgentBridge.execute(call) -> AgentRobot
 *
 * The agent is its own way of navigating: it reads the robot's sensors, looks
 * through its camera, reads the rooms on its own SLAM map, plans a route through
 * doorways itself, and moves with small motion primitives. It does not call the
 * classical planner (owner decision). For another floor it decides itself to go to
 * the stairs (annotated on the map) and calls take_stairs, a closed-loop primitive
 * that walks one flight and relocalizes on the new floor's saved map.
 */
import type { AgentRobot } from './AgentRobot';
import type { MovePlayer } from '../sim/sonic/MovePlayer';
import { SONIC_MOVES } from '../sim/sonic/moves';
import { MAX_WALK_TO_M, STAIRS_START_RADIUS_M } from './AgentRobot';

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
  /** A camera frame to send with the result (base64 JPEG). */
  image?: string;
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
      "Rooms and doorways on the robot's own map of this floor. Rooms: id, label, tags, open_spot (the most open point in the room, good to stand and look from), area. Doorways: the two rooms, the opening's point and clear width, fits_robot, and approach points about 0.6 m into each room lined up with the opening. The map shows openings as they were when it was built; it cannot tell whether a door is open right now. Plan routes as: approach point on this side -> approach point on the far side -> next room. stairs: flights from this floor (start point and the room it is in, where it arrives, size, usable by this robot's walking policy or why_not). other_floors: rooms on the other floors' maps.",
    input_schema: empty,
  },
  {
    name: 'look',
    description:
      "Take a picture with the robot's onboard RGB camera, facing where the robot faces. Ticks along the bottom of the image give the bearing in degrees (+ = left). Also returns the nearest LiDAR / depth distance per 10-degree bearing, so you can tell how far away something you see is. Use it to find objects, check whether a doorway is open, and see what is in a room. Turn and look again to scan a room. Only works while standing still.",
    input_schema: empty,
  },
  {
    name: 'walk_to',
    description: `Walk in a straight line to a point on the map (metres), turning to face it first. At most ${MAX_WALK_TO_M} m per call. Stops and reports 'blocked' if an obstacle is in the way, 'stuck' if it makes no progress. Returns the outcome and the new pose. Walls are not avoided: pick points with a clear straight line (doorway approach points, open spots).`,
    input_schema: {
      type: 'object',
      properties: { x: { type: 'number' }, y: { type: 'number' } },
      required: ['x', 'y'],
      additionalProperties: false,
    },
  },
  {
    name: 'approach',
    description:
      "Walk toward something you saw with look: give its bearing from the image (degrees, + = left) and how far to go (metres, 0.2 to 5; use the depth at that bearing). The robot turns that way and walks, stopping in front of the first obstacle on the line ('stopped_in_front' counts as success: that is usually the object).",
    input_schema: {
      type: 'object',
      properties: { bearing_deg: { type: 'number', minimum: -90, maximum: 90 }, distance_m: { type: 'number', minimum: 0.2, maximum: 5 } },
      required: ['bearing_deg', 'distance_m'],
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
    name: 'take_stairs',
    description: `Walk the stairs to another floor: line up at the flight's start, walk the flight, then relocalize on that floor's map (about a minute). Stand within ${STAIRS_START_RADIUS_M} m of the start point from list_rooms first. Outcomes: new_floor (call list_rooms again: coordinates and rooms are now that floor's), refused (the walking policy can't take this flight that way; it did not try), not_at_stairs, not_lined_up, fell, lost_localization, stuck.`,
    input_schema: {
      type: 'object',
      properties: { floor: { type: 'string', description: 'The floor to go to, as named in list_rooms (e.g. "Upper floor").' } },
      required: ['floor'],
      additionalProperties: false,
    },
  },
  {
    name: 'stop',
    description: 'Stop moving and stand still.',
    input_schema: empty,
  },
];

/** Offered only while the robot can do it (G1 with SONIC on). */
const PERFORM: ToolDefinition = {
  name: 'perform',
  description:
    `Do a recorded whole-body move on the spot, then stand still: ${SONIC_MOVES.map((m) => `${m.id} (${m.about}, ${Math.round(m.seconds)} s)`).join('; ')}. ` +
    "Use it when the user asks for a dance, a trick or some fun, picking the closest move. You may also add one short move of your own accord to be playful, for example to celebrate finding something, but never before the task is done and at most once per request. Needs free space around the robot: 'no_space' names open spots on the map, so walk to one and try again; after two refusals choose a smaller move instead.",
  input_schema: {
    type: 'object',
    properties: { move: { type: 'string', enum: SONIC_MOVES.map((m) => m.id) } },
    required: ['move'],
    additionalProperties: false,
  },
};

export interface AgentBridge {
  readonly enabled: boolean;
  readonly tools: ToolDefinition[];
  execute(call: ToolCall): Promise<ToolResult>;
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** Runs tool calls on the robot. Motion tools resolve when the motion ends. */
export class RobotAgentBridge implements AgentBridge {
  readonly enabled = true;
  constructor(
    readonly body: AgentRobot,
    readonly moves: MovePlayer,
  ) {}

  get tools(): ToolDefinition[] {
    return this.moves.available ? [...AGENT_TOOLS, PERFORM] : AGENT_TOOLS;
  }

  async execute(call: ToolCall): Promise<ToolResult> {
    const b = this.body;
    const i = call.input ?? {};
    switch (call.name) {
      case 'observe':
        return { ok: true, content: b.observe() };
      case 'list_rooms':
        return { ok: true, content: await b.listRooms() };
      case 'look': {
        const r = await b.look();
        if ('error' in r) return { ok: false, content: null, error: r.error };
        return { ok: true, content: r.info, image: r.image };
      }
      case 'approach': {
        const br = num(i.bearing_deg), d = num(i.distance_m);
        if (br === null || d === null) return { ok: false, content: null, error: 'approach needs numeric bearing_deg and distance_m.' };
        const r = await b.approach(br, d);
        return { ok: r.ok, content: r };
      }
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
      case 'take_stairs': {
        if (typeof i.floor !== 'string' || !i.floor.trim()) return { ok: false, content: null, error: 'take_stairs needs a floor name.' };
        const r = await b.takeStairs(i.floor);
        return { ok: r.ok, content: r };
      }
      case 'perform': {
        const move = SONIC_MOVES.find((m) => m.id === i.move);
        if (!move) return { ok: false, content: null, error: `perform needs a move: ${SONIC_MOVES.map((m) => m.id).join(', ')}.` };
        const near = b.clearance();
        if (near.nearest_m < move.space)
          return { ok: false, content: { ok: false, outcome: 'no_space', detail: `${move.label} needs ${move.space} m free all around; the nearest thing is ${near.nearest_m} m away (${near.dir}).${b.openSpots(move.space)}` } };
        const r = await this.moves.play(move.id);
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
