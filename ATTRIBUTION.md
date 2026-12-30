# Attribution and licenses

This is a non-commercial portfolio demo. Each third-party asset below is used under its own license; licenses were checked against the source repositories in December 2026.

## License of this repository

The original code and assets of this project have no open-source license: all rights reserved. Third-party parts keep their own licenses, listed below. Full texts of the ones that must travel with the files are in [`LICENSES/`](LICENSES/):

- `Apache-2.0.txt`: mjlab and unitree_rl_mjlab robot models, the G1 policy, and `src/sim/sonic/core.ts`.
- `BSD-3-Clause-Unitree-G1.txt`, `BSD-3-Clause-Unitree-Go2.txt`: Unitree's robot models and meshes.
- `MIT-go2_rl_gym.txt`: the Go2 MoE-CTS policies (go2_rl_gym / go2_rl_lab by wty-yy).
- `MIT-ETH-Zurich-FPM.txt`: the FPM perceptive G1 policy and its foothold prediction model.

## Robot models

| Asset | Source | License |
|---|---|---|
| Unitree G1 MJCF + meshes (`public/sim/robots/g1/`) | [mujocolab/mjlab](https://github.com/mujocolab/mjlab) `src/mjlab/asset_zoo/robots/unitree_g1` (commit 447b0ed), derived from Unitree's models via [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | Meshes and model: BSD-3-Clause (Unitree Robotics). mjlab code and actuator constants: Apache-2.0 |
| Unitree Go2 MJCF + meshes (`public/sim/robots/go2/`) | [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) `src/assets/robots/unitree_go2` (commit 9a8e131) | Repository: Apache-2.0 (LICENSE verified). Meshes originate from Unitree (BSD-3-Clause, as in Menagerie `unitree_go2`) |

Changes made by `tools/model-prep/robots.py`: meshes decimated and re-exported as STL, actuators converted to mjlab-style position actuators with mjlab's gains, IMU sensors and a home keyframe added.

## Interface font

[Instrument Sans](https://github.com/Instrument/instrument-sans), SIL Open Font License 1.1, bundled from the npm package `@fontsource-variable/instrument-sans`. License text: `LICENSES/OFL-1.1-Instrument-Sans.txt`.

## Policies

| Asset | Source | License |
|---|---|---|
| G1 velocity policy (`public/sim/policies/g1/mjlab_velocity_flat.onnx`) | ONNX checkpoint published with [mjswan](https://github.com/ttktjmt/mjswan) on Hugging Face (ttktjmt), trained with mjlab's G1 flat velocity task | Apache-2.0 |
| Go2 velocity policy (`public/sim/policies/go2/unitree_rl_mjlab_velocity_flat.onnx`) | [diasAiMaster/unitree-go2-velocity-flat](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat) on Hugging Face, trained with unitree_rl_mjlab | BSD-3-Clause, **as stated on the model card**; the repository has no separate LICENSE file |
| Go2 MoE-CTS stair policy, lab (`public/sim/policies/go2/go2_rl_lab_moe_cts_mixed.onnx`) | Checkpoint `mixed1.3.2resume_82.5k_0.6929` from [wty-yy/go2_rl_gym_data](https://huggingface.co/wty-yy/go2_rl_gym_data) (`go2_rl_lab/`), trained with [wty-yy/go2_rl_gym](https://github.com/wty-yy/go2_rl_gym) (Isaac Lab + MuJoCo-Warp). Method: MoE-CTS, from the RoboGauge work of Xi'an Jiaotong University | MIT (Hugging Face card `license: mit` and the code repository LICENSE, both checked 2026-12-29) |
| Go2 MoE-CTS stair policy, gym (`public/sim/policies/go2/go2_rl_gym_moe_cts.onnx`) | Checkpoint `go2_moe_cts_137000_0.6713` from the same Hugging Face repository, trained with the Isaac Gym version ([gym branch](https://github.com/wty-yy/go2_rl_lab/tree/gym)) | MIT |
| G1 perceptive policy + foothold prediction model (`public/sim/policies/g1/fpm_g1.onnx`, `fpm_g1_foot_model.json`) | [leggedrobotics/foothold-prediction-model](https://github.com/leggedrobotics/foothold-prediction-model) (commit 284555b, `demo/model_30000.pt` and its TorchScript foothold model), from M. Heyrman, C. Li, I. Dadiotis, M. Hutter, *Watch Your Step: Anticipated Perception for Humanoid Locomotion*, [arXiv:2610.29612](https://arxiv.org/abs/2610.29612) (ETH Zurich) | MIT (Copyright (c) 2026 ETH Zurich), text in `LICENSES/MIT-ETH-Zurich-FPM.txt`. Converted to ONNX + JSON by `tools/model-prep/fpm_export.py`; no code from the repository is included, the observation terms are reimplemented in `src/sim/foothold.ts` |

The JSON sidecars next to each ONNX file were generated from the model's metadata (G1) or its `deploy.yaml` (Go2). The MoE-CTS sidecars were written by hand from the training configs (sources listed in each JSON's `source` field).

## Scene assets

| Asset | Source | License |
|---|---|---|
| House floor plan | Sears, Roebuck and Co., *Honor Bilt Modern Homes* (1921), "The Magnolia" No. 2089, [scan on the Internet Archive](https://archive.org/details/honorbiltmodernh00sear) | Public domain (US publication before 1930). Adapted for robots; changes listed in `tools/model-prep/attribution/house.md` |
| Furniture models (`public/sim/scenes/house/props/`, 25 models) | [Poly Haven](https://polyhaven.com/models); per-model authors in `tools/model-prep/attribution/house.md` | CC0 1.0 |
| PBR textures (`public/sim/textures/`, 22 sets) | [Poly Haven](https://polyhaven.com/textures) and [ambientCG](https://ambientcg.com); per-set sources and authors in `tools/model-prep/attribution/textures.md` | CC0 1.0 |
| Sky HDRI (`public/sim/env/sky_1k.hdr`) | Poly Haven, "Kloofendal 48d Partly Cloudy (Pure Sky)" | CC0 1.0 |
| House walls, kitchen and bath fittings, park terrain, paths, pond, playground, fences | Generated by `tools/model-prep/scenes.py` (`house.py`, `park.py`) | Original to this project |
| Grass, flowers, bushes, rocks, trees, hedges | Generated procedurally at runtime (`src/render/decor/`) | Original to this project (`tools/model-prep/attribution/park.md`) |
| Beach villa scene: house, roofs, terrain, festival stalls, shrine, props, textures, night sky, sea and fireworks | Generated by `tools/model-prep/beach_villa*.py` and `src/render/decor/` (`nightsky`, `sea`, `fireworks`, `shell`) | Original to this project (`tools/model-prep/attribution/beach_villa.md`) |

## Scene audio

Ambience beds: CC0 recordings from Freesound by markystar, gokalp_gonen, Julien_Matthey, TRP and CHallSmith (full list with links: `tools/model-prep/attribution/audio.md`). All other sounds are synthesized in `src/audio/synth.ts` (original work).

## Software

| Package | License |
|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) / `@mujoco/mujoco` 4.2.0 (WebAssembly bindings) | Apache-2.0 |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 | MIT |
| [three.js](https://github.com/mrdoob/three.js) 0.187 | MIT |
| [React](https://github.com/facebook/react) 19 | MIT |
| [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss) 4 | MIT |
| [lucide-react](https://github.com/lucide-icons/lucide) | ISC |
| [Vite](https://github.com/vitejs/vite) 8 | MIT |
| Python tooling: mujoco, onnx, onnxruntime, numpy, fast-simplification, pillow | Apache-2.0 / Apache-2.0 / MIT / BSD-3 / MIT / MIT-CMU |

## Evaluated, not shipped

- **mjswan** (Apache-2.0): evaluated as the runtime and not used. Reasons are in NOTES.md.

## NVIDIA GEAR-SONIC (optional, downloaded by the visitor)

- **Models** (`model_encoder.onnx`, `model_decoder.onnx`, `planner_sonic.onnx`): [nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC), NVIDIA Open Model License. Not stored in this repo: the browser fetches them from Hugging Face when SONIC is switched on. "Licensed by NVIDIA Corporation under the NVIDIA Open Model License."
- **Motion clips** (Macarena, party dance, kick, squat, lunge): example references from [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) `gear_sonic_deploy/reference/example`. Not stored in this repo: the browser fetches them from that repository when a move is first played.
- **Code**: `src/sim/sonic/core.ts` is a TypeScript port of parts of [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) (`gear_sonic_deploy`), Apache-2.0. Changed: rewritten for the browser, own velocity-to-planner mapping.
