import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

/** public/sim/maps.json: { scene: { robot: [floor, ...] } } for every saved map. */
function writeMapIndex(simDir: string): void {
  const index: Record<string, Record<string, string[]>> = {};
  for (const scene of readdirSync(resolve(simDir, 'scenes'))) {
    let files: string[] = [];
    try {
      files = readdirSync(resolve(simDir, 'scenes', scene, 'maps'));
    } catch {
      continue;
    }
    for (const f of files.filter((x) => x.endsWith('.json')).sort()) {
      const [robot, floor] = f.replace(/\.json$/, '').split('-');
      ((index[scene] ??= {})[robot] ??= []).push(floor);
    }
  }
  writeFileSync(resolve(simDir, 'maps.json'), JSON.stringify(index, null, 2) + '\n');
}

/**
 * Dev-only endpoint used by tools/map-drive.js to save a robot-built map into
 * public/sim/scenes/<scene>/maps/. Not part of the production build.
 */
function saveMapEndpoint(): Plugin {
  return {
    name: 'save-map',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/__save-map', (req, res) => {
        if (req.method !== 'POST') return void ((res.statusCode = 405), res.end());
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          try {
            const { scene, name, png, meta } = JSON.parse(body);
            if (!/^[a-z0-9_-]+$/.test(scene) || !/^[a-z0-9-]+$/.test(name)) throw new Error('bad name');
            const dir = resolve(__dirname, 'public/sim/scenes', scene, 'maps');
            mkdirSync(dir, { recursive: true });
            writeFileSync(resolve(dir, `${name}.png`), Buffer.from(png, 'base64'));
            writeFileSync(resolve(dir, `${name}.json`), JSON.stringify(meta, null, 2) + '\n');
            writeMapIndex(resolve(__dirname, 'public/sim'));
            res.end(`saved maps/${name}`);
          } catch (e) {
            res.statusCode = 400;
            res.end(String(e));
          }
        });
      });
    },
  };
}

// BASE_PATH is set by the GitHub Pages workflow to "/<repo>/"; local dev serves from "/".
export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  plugins: [react(), tailwindcss(), saveMapEndpoint()],
  // Both packages locate their .wasm via import.meta.url; pre-bundling would break that.
  optimizeDeps: { exclude: ['@mujoco/mujoco', 'onnxruntime-web'] },
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 1500 },
});
