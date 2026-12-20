/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Public URL of the agent proxy Worker. Not a secret; never put an API key in VITE_* vars. */
  readonly VITE_AGENT_PROXY_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
