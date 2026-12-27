# Tokyo high-rise apartment (`tokyo_apartment`): sources and licences

Builder: `tools/model-prep/tokyo_apartment.py`. Output: `public/sim/scenes/tokyo_apartment/`.

## Layout references (no material copied, used only for dimensions and room programme)

The plan is a generic Tokyo tower-mansion (タワーマンション) 3LDK of about 85 m2 (8.1 m frontage x 10.5 m depth):
- a centre corridor from the genkan to the LDK, Western rooms at the corridor end, the wet core (toilet, washroom, unit bath) in the middle;
- an LDK with a counter (peninsula) kitchen facing the living-dining room;
- a washitsu next to the living room behind fusuma (リビング続き和室), on the balcony side;
- a full-width balcony behind floor-to-ceiling glass with a glass/aluminium railing and partition boards to the neighbours.

Room sizes follow these listings and guides:
- Grand Maison Shirokane no Mori The Tower, 3LDK 80.32 m2 with walk-in closet and shoe-in closet: https://www.akiyajapan.com/property/53616c7465645f5f27b453aa9011755fc3107c7cb3047d3c345e60c1305ca7cc
- Park Court Azabu-Juban The Tower, 3LDK 85.68 m2 with WIC: https://housingjapan.com/buy/park-court-azabujuban-the-tower/1113347
- City Towers Toyosu the Twin 20F, 80.12 m2: https://www.realestate-tokyo.com/buy/B0004619/city-towers-toyosu-the-twin/D0081821
- Kachidoki The Tower 17F, 80.24 m2: https://www.realestate-tokyo.com/buy/B0005152/kachidoki-the-tower/D0058226
- Layout terms (LDK, separate bath and toilet, washroom): https://housingjapan.com/blog/typical-home-layouts-differences-between-japan-and-abroad/ , https://www.realestate-tokyo.com/news/rentals/guide-to-japanese-apartment-layout-terms , https://fun-japan.jp/en/articles/13633
- Standard sizes used: tatami 0.9 x 1.8 m (the washitsu is 2.7 x 4.5 m, 7.5 jo); a 1818 unit bath (1.8 x 1.8 m); a 2.5 m ceiling; a 1.8 m balcony; a 1.1 m railing.

Changes made for the robots: the genkan step (agarikamachi) is flush, with only a tile-to-wood change and a dark wood strip. The balcony sliding door has a flush track and no sill. The hallway is 1.2 m clear (real ones are about 0.9 to 1.0 m). Doorways on the robot route are at least 0.9 m. The unit-bath door stays at a realistic 0.6 m and is marked non-traversable.

## 3D models (all CC0, Poly Haven, downloaded at 1k with `fetch_polyhaven.py`, textures shrunk to 512 px)

| Model | Use | Source |
|---|---|---|
| `modern_arm_chair_01` | reading chair (seat retinted to oatmeal fabric by the builder) | https://polyhaven.com/a/modern_arm_chair_01 |
| `modern_ceiling_lamp_01` | dining pendant | https://polyhaven.com/a/modern_ceiling_lamp_01 |
| `modern_wooden_cabinet` | TV board | https://polyhaven.com/a/modern_wooden_cabinet |
| `potted_plant_02` | living-room plant (pot retinted matte white by the builder) | https://polyhaven.com/a/potted_plant_02 |
| `potted_plant_04` | succulents (genkan, counter) | https://polyhaven.com/a/potted_plant_04 |
| `ceramic_vase_01` | tokonoma and sideboard vases | https://polyhaven.com/a/ceramic_vase_01 |
| `wall_clock` | LD clock | https://polyhaven.com/a/wall_clock |
| `standing_picture_frame_01` | photo frames | https://polyhaven.com/a/standing_picture_frame_01 |
| `exterior_aircon_unit` | AC outdoor units on the balcony | https://polyhaven.com/a/exterior_aircon_unit |

Licence: CC0 1.0 (https://polyhaven.com/license). Authors are listed on each asset page.

These are built from MJCF primitives with the shared texture sets (`tools/model-prep/attribution/textures.md`), all original work: the kitchen, beds, sofa, dining table and chairs, the low table and zabuton, tokonoma, oshiire, fusuma, shoji, the andon lamp, the unit bath, toilet, vanity, washer, walk-in closet, interior door leaves, ceilings (lowered over the wet core and hallway) with downlights, the washitsu ceiling light, the desk lamp, glazing, railing, the city skyline and our tower's lower floors.

Note: the builder strips `KHR_materials_transmission` from the wall clock's glass (plain alpha glass instead), because the transmission pass re-renders the whole scene every frame and stalled software rendering.

## Generated assets (original work for this project, CC0)

Built by `tools/model-prep/tokyo_assets.py`:
- `props/city/skyline.gltf`: the dusk skyline as one glTF. Near towers and a scaled-down far silhouette band share one procedural window-grid emissive texture (`city_windows.png`: 1.5 m bays, 3.1 m storeys, four facade styles, about a third of the windows lit). It also has a Tokyo-Tower-style lattice landmark (generic, not a model of the real tower), red aircraft beacons and a horizon-glow ring (`horizon_glow.png`, alpha gradient). It replaces about 600 MJCF boxes and draws in 6 calls.
- `props/art/*.gltf`: framed prints with procedural textures (ink-wash mountains, enso, colour fields, bamboo).
- Primitive furniture added in this pass: low sofa with separate cushions, oak nightstands with washi lamps, sideboard, sheer curtains, white-lacquer closet fronts, washer with round door, front-door hardware, shoes, slippers and umbrella stand, fusuma frames and hikite, zabuton, ikebana.

Dusk lighting reference: interior lamps 2700-3000 K, no sun (sun below the horizon), low cool ambient light.

## Night skyline (generated)
- `props/city/textures/neon_atlas.png`, `streets.png`, `city_windows.png`, `horizon_glow.png`: generated by `tokyo_assets.py`, original work (CC0). Neon text is generic shop words (no brands) rasterised with the system Yu Gothic Bold font at build time; only the rendered pixels ship, not the font.
