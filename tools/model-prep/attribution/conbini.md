# Conbini scene: sources and licences

Scene id `conbini`, built by `tools/model-prep/conbini.py` (`build_conbini()`) with the procedural
asset generator `tools/model-prep/conbini_assets.py`. Output goes to `public/sim/scenes/conbini/`.

A Japanese convenience store. The brand **HIKARI MART / ひかりマート** is invented: a teal band,
a mustard stripe and a sun mark. No real chain's name, logo or colour scheme is used. The scheme
deliberately avoids 7-Eleven (orange/green/red), FamilyMart (green/blue), Lawson (blue/white),
Ministop (yellow/blue) and Daily Yamazaki (red). Product names on the packaging are generic
Japanese words (ポテト, 緑茶, カップめん, ...) and none of them is a brand.

## Reference material (layout; nothing copied)

- All About, "コンビニの秘密を間取りに活かす" (using the secrets of konbini layout in home plans).
  It gives the standard flow: register beside the entrance (near the exit), chilled
  bento/onigiri/sandwich cases on the wall opposite the door, glass-door drink coolers
  restocked from behind (a walk-in) at the back, the magazine corner on the way back to the
  register, and daily goods on low central gondolas. <https://allabout.co.jp/gm/gc/41187>
- NEDO / World Robot Summit 2018, "Future Convenience Store Challenge: Simulated Convenience Store
  Layout" (PDF drawing). It has a robot-competition konbini mock-up with real fixture sizes:
  display cases, magazine rack along the glass front, register counter, restroom 1.5 x 1.7 m,
  2.4 m ceiling. <https://wrs.nedo.go.jp/en/wrc2018/service/pdf/Simulated_Convenience_Store_Layout_dtl.pdf>
- Japan Guide, "Convenience Stores": services found in a konbini (ATM, multi-copy machine,
  hot snacks, oden, coffee, toilets, magazines). <https://www.japan-guide.com/e/e2071.html>
- SMRJ J-Net21, convenience store start-up manual: a konbini is a small self-service store with a
  30-250 m2 sales floor. Ours is 12 x 10 m = 120 m2 (about 36 tsubo), typical for a roadside store.
  <https://j-net21.smrj.go.jp/startup/manual/list9/9-1-14.html>

### Resulting plan (metres; sales floor x [-6, 6], y [-5, 5], street at -y)

| Zone | Where | Notes |
|---|---|---|
| Automatic doors | front, x 2.0-3.8 | 1.8 m clear, leaves parked open, flush track, entrance mat |
| Magazine rack | front window, x -4.5..1.3 | 0.43 m deep, 1.05 m high, 2 tiers + manga in the base |
| Eat-in counter | left window, y -4.7..-1.6 | 3 chrome pedestal stools (primitives), seat 0.66 m |
| Chilled multideck cases | left wall, y -0.6..4.8 | 3 x 1.8 m: sandwiches/bread, onigiri, bento/dessert |
| Frozen reach-in | back wall, x -4.0..-2.75 | 2 glass doors, stocked with boxes and tubs, LED mullions |
| Ice-cream chest | island x 2.5-3.2, y 2.6-3.9 | glass sliding lids; >= 1.04 m clear on every side |
| Walk-in drink cooler | back wall, x -2.6..4.6 | 10 glass doors x 0.72 m, 6 shelves, walk-in 1.4 m deep |
| Gondolas | x = -3.45, -1.25, 0.95 | 0.9 m deep, 1.45 m high, 4.8 m + endcaps; aisles 1.25-1.3 m |
| Register counter | right, x 3.95-4.65, y -2.4..1.8 | 2 POS terminals, hot-snack case, oden, nikuman steamer; staff aisle 1.0 m; tobacco wall |
| Coffee station | right front, y -3.0..-2.45 | 2 self-serve machines (lit screens, nozzle bays), cup tower, condiments, menu board |
| ATM + multi-copy | right front corner | ATM with teal header, recessed screen, keypad shelf, privacy wings; copier with 3 paper trays, document feeder, touch panel |
| Restroom | behind back wall, x -6..-2.8 | 1.0 m door |
| Backroom | y 6.6-8.6 (+ entry x 4.8-6) | stock shelving, desk, delivery crates, mop sink |
| Parking front | y -14..-7 | 6 stalls, wheel stops, bollards, built-in recycling station, umbrella stand, 2 vending machines on the side wall, pole sign, 2 parked cars, block walls on the lot sides |
| Street context | y < -14, beyond the lot walls | sidewalks, kerbs, road lines, 9 simple neighbouring buildings (ribbon windows, sills, one ground-floor shop) |
| Ceiling | z 2.7 over the whole store (2.4 inside the walk-in) | suspended ceiling with 1.2 x 0.3 m fluorescent troffers in rows over the aisles, AC cassette, detectors. Named `roof_*` and listed as the scene's cutaway: hidden in the orbit/follow/map views, seen by the robot's eye camera |

Walkability: all floors are flat at z = 0 with no thresholds. Doorways are 0.95-1.8 m and the
aisles at least 1.0 m. The spawn (2.7, -0.8) in the register aisle, facing the drink coolers (+y), has 1.25 m clear on both sides and 3 m clear ahead.

## Third-party models (CC0, Poly Haven, via fetch_polyhaven.py, textures shrunk to 512 or 256 px)

| Model | Use | Source |
|---|---|---|
| security_camera_02 | wall cameras | <https://polyhaven.com/a/security_camera_02> |
| steel_frame_shelves_01 | backroom stock shelving | <https://polyhaven.com/a/steel_frame_shelves_01> |
| metal_office_desk | backroom desk | <https://polyhaven.com/a/metal_office_desk> |
| SchoolChair_01 | backroom chair | <https://polyhaven.com/a/SchoolChair_01> |
| plastic_crate_01 | delivery crates | <https://polyhaven.com/a/plastic_crate_01> |
| cardboard_box_01 | stock boxes | <https://polyhaven.com/a/cardboard_box_01> |
| korean_fire_extinguisher_01 | backroom extinguisher | <https://polyhaven.com/a/korean_fire_extinguisher_01> |
| exterior_aircon_unit | outdoor AC unit on the side wall | <https://polyhaven.com/a/exterior_aircon_unit> |
| bananas | bananas sold at the counter | <https://polyhaven.com/a/bananas> |

All Poly Haven assets are CC0 (public domain). Authors are credited on each asset page.

## Generated assets (CC0, made for this project)

`props/goods/goods.gltf` holds every product, price strip and sign as merged, quantized meshes
(KHR_mesh_quantization). Its textures are generated by `conbini_assets.py`:
- `atlas_a.jpg` (snacks, cup noodles, boxed goods, PET bottles, cans);
- `atlas_b.jpg` (onigiri, sandwiches, bento, desserts, magazines, bread, price tags, the tobacco
  wall, hot snacks, oden, ice cream, plus a palette of solid colours);
- `signs.jpg` (emissive fascia and category headers, gondola toppers, ATM / coffee / copier screens, promo posters, recycling labels, oden sign, coffee menu, clock face, door sticker).

The textures are drawn with PIL. The Japanese text is rasterised with the Windows system font
Yu Gothic: only the rendered glyph images go into our textures, and no font file is shipped.
Floor textures come from the shared sets listed in `attribution/textures.md`. Walls and store fixtures use plain untextured materials (`panel_*`, `fixture_*`) for a clean powder-coat / laminate look.
