/**
 * AgentBridge: maps LLM tool calls onto NavigationService / RobotController.
 *
 *   chat UI -> LLM (tool use) -> AgentBridge.execute(call) -> Navigation / Robot
 *
 * Phase 1 ships the tool schema and a disabled stub. The schema is written in the
 * JSON-Schema shape most LLM tool-use APIs accept ({ name, description,
 * input_schema }). Keep tools small and verifiable: the agent should observe
 * (get_status, list_regions) before it acts (go_to).
 */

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

export const AGENT_TOOLS: ToolDefinition[] = [
  {
    name: 'list_regions',
    description: 'List the named places in the current scene (id, label, floor) and how they connect.',
    input_schema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'get_status',
    description: "Get the robot's pose, current region and floor, velocity, and navigation status.",
    input_schema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'go_to',
    description: "Navigate to a named region's waypoint (e.g. 'kitchen', 'office_floor2'). Returns when the goal is accepted; poll get_status for progress.",
    input_schema: {
      type: 'object',
      properties: { region: { type: 'string', description: 'Region id from list_regions.' } },
      required: ['region'],
      additionalProperties: false,
    },
  },
  {
    name: 'stop',
    description: 'Cancel navigation and stand still.',
    input_schema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'set_speed',
    description: 'Scale walking speed, 0.1 (slow) to 1.0 (full).',
    input_schema: {
      type: 'object',
      properties: { scale: { type: 'number', minimum: 0.1, maximum: 1.0 } },
      required: ['scale'],
      additionalProperties: false,
    },
  },
  {
    name: 'set_style',
    description: "Switch the motion style/policy (e.g. 'walk', 'march', 'dance'). Only styles listed by get_status are available.",
    input_schema: {
      type: 'object',
      properties: { style: { type: 'string' } },
      required: ['style'],
      additionalProperties: false,
    },
  },
  {
    name: 'look_at',
    description: 'Turn in place to face a region or a heading in degrees.',
    input_schema: {
      type: 'object',
      properties: { region: { type: 'string' }, heading_deg: { type: 'number' } },
      additionalProperties: false,
    },
  },
];

export interface AgentBridge {
  readonly enabled: boolean;
  readonly tools: ToolDefinition[];
  execute(call: ToolCall): Promise<ToolResult>;
}

/** Disabled stub: the chat panel shows "coming soon" while `enabled` is false. */
export class StubAgentBridge implements AgentBridge {
  readonly enabled = false;
  readonly tools = AGENT_TOOLS;

  async execute(call: ToolCall): Promise<ToolResult> {
    return { ok: false, content: null, error: `Agent tools are not wired yet (got "${call.name}").` };
  }
}
