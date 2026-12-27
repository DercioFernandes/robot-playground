# Factory scene: sources and licences

Builder: `tools/model-prep/factory.py` (`build_factory()`), output in `public/sim/scenes/factory/`.

## Layout: references used

There is no single real plan behind this hall. It is a generic modern light-manufacturing building,
laid out from published design guidance and common product dimensions:

| Topic | Reference | What was taken from it |
|---|---|---|
| Building type and flow | WBDG Whole Building Design Guide, "Light Industrial" space type, <https://wbdg.org/node/363> (US federal guide, public information) | single-storey steel-frame hall, offices along one wall, loading docks with levellers, receiving -> production -> QC -> shipping flow |
| Plant layout | Spanco, "Designing an effective manufacturing facility layout", <https://www.spanco.com/blog/designing-an-effective-manufacturing-facility-layout/>; Autodesk, "Designing a manufacturing plant layout", <https://www.autodesk.com/solutions/design-manufacturing/plant-layout-design> | product (line) layout for assembly, cells beside the line, line-side parts supply, open aisles for material handling |
| Floor marking and aisles | OSHA 29 CFR 1910.22 (aisles kept clear and marked), 1910.176 (materials handling, aisle clearance), 1910.144 (safety colours: yellow = caution, red = danger); summaries: <https://www.creativesafetysupply.com/osha-floor-marking-requirements-you-should-know>, <https://resources.duralabel.com/articles/osha-floor-marking> | yellow aisle lines (~0.1 m), yellow/black hatching for keep-clear zones (dock aprons, panels, cell doors), red for the quarantine bay, green pedestrian walkway; forklift aisles 2.9-3.2 m |
| Pallet racking | BITO selective pallet racking, 2,700 mm bay, 1,100 mm frame depth, 3 Euro pallets per level short side forward, <https://shop.bito.com/en-gb/p/pallet-racking-pallet-weight-800-kg-bay-width-2700-mm-p_13043/111033/586762> | 2.7 m bays, 1.1 m frames, beam levels at 1.75 / 3.5 / 5.25 m, 6.6 m uprights, blue uprights / orange beams, upright protectors, bay ID labels |
| Euro pallet | EN 13698-1 (EPAL) 1,200 x 800 x 144 mm | pallet size |
| Robot cells | ISO 10218-2 (robot system integration) and ISO 13857 (safety distances) guarding practice: perimeter mesh fence ~2.2 m with a gap at the floor, interlocked access door, control cabinet and HMI outside the guard, stack light | 6 x 6 m fenced cells, closed interlocked doors, cabinet + HMI + stack light outside |
| Structure | typical steel portal frame industrial building: 8 m frame spacing, ~30 m clear span, 9 m eaves, ~5 deg roof pitch, ridge-to-eave rooflight strips | frames every 8 m, trusses, purlins, rooflights, 2.4 m precast plinth + insulated cladding |

| Lean line-side logistics | Toyota Production System / lean practice as summarised by the Lean Enterprise Institute, "Supermarket" and "Andon" lexicon entries, <https://www.lean.org/lexicon-terms/supermarket/>, <https://www.lean.org/lexicon-terms/andon/> | gravity flow-rack kanban supermarket beside the line, andon / KPI board at the line head, 5S shadow board, AGV charging bay |
| Cladding and dock fit-out | manufacturer data for horizontally laid insulated sandwich wall panels (1,000 mm cover width) and sectional / roller dock doors with vision panels, dock levellers and numbered doors (e.g. Kingspan-type panel datasheets, Hormann-type loading-bay guides; used only for dimensions) | 1 m horizontal panel joints, door vision strip at ~1.6 m, numbered doors, dock levellers |
| CMM | typical bridge-type coordinate measuring machine, ~1,000 x 1,200 mm granite table at ~850 mm, slim bridge, Z-ram with a ruby-tip probe | QC CMM proportions |

All of these were used only as dimensional / layout guidance; no images or text are copied into the scene.

## 3D models (Poly Haven, CC0)

Downloaded with `fetch_polyhaven.py` (1k glTF, textures shrunk to 512 px) into
`public/sim/scenes/factory/props/<id>/`. Licence: **CC0 1.0** (<https://polyhaven.com/license>).

| Model | Author (Poly Haven) | URL | Used as |
|---|---|---|---|
| plastic_crate_02 | Poly Haven (Project Lighthouse) | <https://polyhaven.com/a/plastic_crate_02> | line-side parts crates |
| cardboard_box_01 | Poly Haven (The Shed) | <https://polyhaven.com/a/cardboard_box_01> | cartons on the packing table and infeed conveyor |
| Barrel_02 | Poly Haven (The Shed) | <https://polyhaven.com/a/Barrel_02> | drums in the maintenance bay |
| WetFloorSign_01 | Poly Haven | <https://polyhaven.com/a/WetFloorSign_01> | caution sign at the quarantine bay |
| steel_frame_shelves_01 | Poly Haven (The Shed) | <https://polyhaven.com/a/steel_frame_shelves_01> | office, QC and spares shelving |
| drawer_cabinet | Poly Haven | <https://polyhaven.com/a/drawer_cabinet> | office storage |
| power_box_01 | Poly Haven (The Shed) | <https://polyhaven.com/a/power_box_01> | electrical sub-panels |
| utility_box_01 | Poly Haven (Hidden Alley) | <https://polyhaven.com/a/utility_box_01> | main distribution boards |
| security_camera_01 | Poly Haven (Hidden Alley) | <https://polyhaven.com/a/security_camera_01> | CCTV on columns |
| potted_plant_02 | Poly Haven | <https://polyhaven.com/a/potted_plant_02> | office plants |
| desk_lamp_arm_01 | Poly Haven (The Shed) | <https://polyhaven.com/a/desk_lamp_arm_01> | QC bench lamps |
| Drill_01 | Poly Haven (The Shed) | <https://polyhaven.com/a/Drill_01> | cordless drills on stations and the maintenance bench |
| metal_tool_chest | Poly Haven (The Shed) | <https://polyhaven.com/a/metal_tool_chest> | maintenance tool chest |

Models with legible brand-like text (fire_alarm, wall_clock, korean_fire_extinguisher_01) were
deliberately not used. Everything else (conveyors, workstations, racking, pallets, forklift,
industrial arms, CNC machine, CMM, fences, shutters, office furniture, structure) is built from
textured primitives with the shared texture sets (see `textures.md`). No real company or brand
names appear in the scene.

## Textures

Shared project texture sets only (epoxy_floor, painted_metal, brushed_metal, concrete, carpet,
vinyl_floor, light_oak, polished_stone, leather, wood_floor, wood_dark, wall_paint, asphalt, gravel); see `attribution/textures.md`.
