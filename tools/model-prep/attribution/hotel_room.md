# Hotel room scene: sources and licences

The hotel is fictional. There is no hotel or brand name, and no logos. Room-number plaques are small dark panels with abstract brass marks (no real numbers or names).

## Layout references (no drawings are copied, only typical dimensions)

- **Rectangular-bay king guestroom.** City hotels use this standard layout: from the corridor you enter a passage with the bathroom on one side and the closet on the other, then reach the main room with the bed on one side, the dresser/TV opposite and the window at the far end.
  - Lido House Hotel (Newport Beach, CA), planning drawings, king guestroom sheet: 391 GSF, about 13'-6" x 29'-0" (about 4.1 x 8.8 m). <https://newportbeachca.gov/pln/CEQA_ARCHIVE/Lido%20House%20Hotel/04-Lido%20House%20Hotel%20Drawings/April%2025th/Lido%20House%20Hotel%20-%20Sheet%2025.pdf>
  - Room-size and layout guides: king rooms are about 26-33 m2 in midscale hotels and larger in upscale ones. They give a king bed of about 1.93 x 2.03 m, at least 0.6 m beside the bed, 0.9-1.0 m circulation paths and a bathroom of about 3.0-3.5 m2 (larger in upscale hotels).
    - <https://www.homestyler.com/article/essential-dimensions-for-hotel-guest-rooms>
    - <https://www.coohom.com/article/standard-hotel-room-layout-essential-design-guide>
    - <https://www.mews.com/en/blog/average-hotel-room-size>
    - <https://www.siteminder.com/r/hotel-room-layouts-design/>

## How the sim uses it (`hotel_room.py`)

| Area | Size (inside) | Notes |
|---|---|---|
| Whole bay | 4.2 x 9.0 m = 37.8 m2 | upscale; the room plus the entry and the bathroom |
| Entry passage | 1.78 m wide, 1.09-1.14 m clear | walnut joinery wall: wardrobe with mirror door, luggage niche, minibar and coffee station |
| Bathroom | 2.3 x 2.85 m = 6.6 m2 | level walk-in shower with a clear glass screen, floating vanity with mirror and light, wall-hung toilet, towel rail, polished-stone floor and walls |
| Bedroom + lounge | 4.2 x 6.0 m | king bed (2.0 x 2.1 m, soft parts from ellipsoids/capsules) against an upholstered headboard wall, walnut nightstands with lamps, bench at the foot of the bed, slatted TV wall over a flat-front walnut credenza, walnut desk with a modern cream-leather desk chair by the window, armchair, round marble side table and floor lamp on a rug, full-width window with blackout curtains, a sheer and a pelmet bulkhead |
| Corridor | 2.1 m wide, 9.0 m long | navy carpet with a tone-on-tone stripe and a dark border, walnut wainscot and chair rail, cornice with a cove line, four neighbour doors recessed 0.12 m in walnut-lined niches, one slim sconce per door, a console with a mirror at one end, a framed window and a plant at the other |

- The robots get a flat floor everywhere (no thresholds), doorways of 1.0 m (entry) and 0.95 m (bathroom), and at least 1.0 m between pieces of furniture.
- The bathroom has a sliding door, parked open. The entry door stands open against the bathroom wall.
- The view is visual only: the neighbouring rooms are dark-capped shells so the floor plate reads as a hotel floor cut open at one room; 22 towers at least 30 m from the facade, in front of and beside the window only, with floor-by-floor window ribbons, setback crowns and some lit rooms; and a far ring of haze-coloured blocks. The robots cannot leave through the glass: the window wall has a collider.
- Ceilings: flat ceilings at 2.7 m (drop ceilings at 2.4-2.45 m over the entry and bathroom) with recessed downlights. They are `roof_*` geoms listed as the scene's cutaway, so the orbit, follow and map views look in from above while the robot's eye view sees a real ceiling.
- Walls: fine linen wallcovering (shared `fabric` set) in the room, flat greige paint in the corridor; walnut skirting throughout.

## 3D models: Poly Haven (CC0 1.0)

All models come from <https://polyhaven.com>, licence **CC0 1.0** (public domain dedication). They were fetched at 1k with `fetch_polyhaven.py` and the textures shrunk to 512 px.

| Model | Poly Haven page | Used as |
|---|---|---|
| modern_arm_chair_01 | <https://polyhaven.com/a/modern_arm_chair_01> | lounge armchair |
| ceramic_vase_01 | <https://polyhaven.com/a/ceramic_vase_01> | vases (credenza, corridor console) |
| potted_plant_02 | <https://polyhaven.com/a/potted_plant_02> | corridor plant |
| potted_plant_04 | <https://polyhaven.com/a/potted_plant_04> | succulents (credenza, side table, console) |

The bed, headboard wall, wall art (abstract prints and a diptych), nightstands, table and floor lamps, joinery, suitcase, coffee station, bathroom fixtures (toilet, vessel basin, towel rail, shower), TV, credenza, side table, desk chair, curtains, desk, bench, corridor doors and sconces are built from primitives in `hotel_room.py`.

## Textures

These are the shared texture sets: `carpet`, `polished_stone`, `leather`, `brushed_metal`, `wood_dark`, `tile_wall`, `fabric`, `marble`, `facade` and `concrete`. Sources and licences are in `attribution/textures.md`.
