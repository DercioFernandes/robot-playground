# House scene: sources and licences

Scene id `house`, built by `tools/model-prep/house.py` (`build_house()`), output in `public/sim/scenes/house/`.
This is the scenes-v2 rebuild: a contemporary two-storey family house. It replaces the earlier
adaptation of the 1921 Sears "Magnolia", which looked cluttered and had period furniture
(gothic and Victorian chairs, beds and commodes) in a mismatched mix.

## Reference plans (layout and room sizes; nothing copied verbatim)

The layout follows the room programme that current volume-builder two-storey plans share. The
geometry was drawn fresh for the robots, so no plan is reproduced.

- Houseplans.com plan 39730, "Contemporary, 2145 sq ft, 4 bed": closed entrance hall, powder room
  paired with the laundry, open living / kitchen-with-island / nook, and four bedrooms upstairs
  with a primary walk-in closet and ensuite.
  <https://www.houseplans.com/plan/2145-square-feet-4-bedroom-2-bathroom-2-garage-contemporary-39730>
- Metricon "Alto" (Queensland, double storey) room schedule: study 3.30 x 3.63 m, main bedroom
  4.00 x 4.70 m, bedrooms about 2.9-3.3 x 3.0-3.2 m, dining 2.95 x 4.07 m. It was used to
  sanity-check room sizes. <https://www.metricon.com.au/house-designs/queensland/alto>
- Drummond House Plans, "Modern 2 storey house plan with contemporary inspiration": powder room by
  the entry, open-concept rear living.
  <https://blog.drummondhouseplans.com/2015/01/23/2-storey-house-plan-with-contemporary-inspiration-2/>
- Jennian Homes "Edward 4" (NZ): 4-bed, open-plan kitchen / dining / living on a ~135 m2 footprint.
  <https://jennian.co.nz/listings/edward-4>

### Resulting plan (metres; footprint 12.0 x 11.0, x [-6, 6], y [-5.5, 5.5], street at -y)

| Floor | Room | Interior size |
|---|---|---|
| Ground | Entry hall with straight stair (walkway 2.0 wide) | 3.1 x 5.6 |
| Ground | Study | 3.2 x 3.5 |
| Ground | Powder room | 1.2 x 1.9 |
| Ground | Laundry | 1.9 x 1.9 |
| Ground | Living room | 5.3 x 5.5 |
| Ground | Open kitchen / dining / family area (full width, garden side) | 11.8 x 5.1 |
| Upper (z = 3.0) | Master bedroom | 5.3 x 6.3 |
| Upper | Walk-in robe, ensuite | 2.4 x 4.4, 2.8 x 4.4 |
| Upper | Front bedroom (+ walk-in robe 1.6 x 1.4) | 3.2 x 4.7 |
| Upper | Back bedroom | 3.8 x 4.4 |
| Upper | Family bathroom | 1.9 x 4.7 |
| Upper | Landing corridor 1.5 wide, homework nook | 4.6 x 1.5, 2.4 x 4.4 |

Robot rules:
- every doorway is 0.9 m; the open-plan openings are 2.0-2.8 m;
- aisles are at least 1.0 m (the kitchen aisles are 1.08 m and 1.18 m);
- all floors are flush: the visual finishes are 4-7 mm layers, and there are no lips;
- the patio slider has one leaf parked open (1.3 m clear);
- the stairs have 15 risers of 0.2 m x 0.25 m, are collidable, are not traversable (use the teleport), and have a glass balustrade;
- `lint_overlaps` reports 0 prop/prop and prop/wall overlaps.

## 3D models: Poly Haven, CC0 1.0 (https://polyhaven.com/license)

Downloaded at 1k with `fetch_polyhaven.py`; textures were downscaled to 512 px JPEG.

| Model | Author (Poly Haven) | URL | Used as |
|---|---|---|---|
| modern_arm_chair_01 | Vibrant Nordic | https://polyhaven.com/a/modern_arm_chair_01 | living / study / bedroom armchairs |
| side_table_01 | James Ray Cock | https://polyhaven.com/a/side_table_01 | two side tables (living sofa end, family area) |
| (none: primitives) | - | - | dining chairs (x6, matching) and desk chairs are built from primitives in house.py (`chair()`, oak frame + oatmeal upholstered seat and back); the earlier Poly Haven dining_chair_02 (tufted, traditional) was dropped. Counter stools (x3, `counter_stool()`) use the same language; the earlier Poly Haven metal_stool_01 (copper industrial) was dropped |
| modern_wooden_cabinet | Patrik Pangerl | https://polyhaven.com/a/modern_wooden_cabinet | TV / media unit, dining sideboard |
| steel_frame_shelves_03 | Ulan Cabanilla | https://polyhaven.com/a/steel_frame_shelves_03 | study, family-area and nook shelving |
| drawer_cabinet | Ulan Cabanilla | https://polyhaven.com/a/drawer_cabinet | back-bedroom storage |
| mid_century_lounge_chair | Kuutti Siitonen | https://polyhaven.com/a/mid_century_lounge_chair | family-area reading chair |
| Ottoman_01 | Caspian Fortune | https://polyhaven.com/a/Ottoman_01 | bed-end bench, footstools |
| modern_ceiling_lamp_01 | James Ray Cock | https://polyhaven.com/a/modern_ceiling_lamp_01 | pendants over the island and dining table |
| potted_plant_02, potted_plant_04 | Rico Cilliers; James Ray Cock | https://polyhaven.com/a/potted_plant_02, https://polyhaven.com/a/potted_plant_04 | plants |
| ceramic_vase_01 | James Ray Cock | https://polyhaven.com/a/ceramic_vase_01 | decor |
| standing_picture_frame_01 | James Ray Cock | https://polyhaven.com/a/standing_picture_frame_01 | desk frames |

Authors as listed by the Poly Haven API. All are CC0, so no attribution is
required; they are listed here for provenance.

Built from primitives (textured with the project's CC0 texture sets, see `attribution/textures.md`):
- kitchen: handleless white units, oak island, stone tops, induction hob, hood, fridge, oven tower;
- laundry: washer and dryer;
- beds (upholstered channel headboards, layered pillows, throws), sofa (legs, cushions, accent cushions), coffee table, oak bedside units with table lamps, tables and desks, wardrobes, open walk-in-robe joinery with clothes, curtains, floor lamps, TV, books, fruit bowl;
- wall art: abstract canvases in thin oak frames (sage / terracotta / ochre accent palette);
- facade: timber-look cladding panel and steel porch canopy at the front door, dark plinth band;
- bathroom fixtures: vanities, toilets, baths, showers with frosted screens, mirrors;
- windows, glass balustrade, patio furniture, letterbox.

Interior walls use a flat warm-white paint material (`paint_white`, plain, untextured) with sage and greige accent walls.

Vegetation (grass, trees, hedges, bushes, flowers) is procedural (`src/render/decor.ts`). No brand names or logos.
