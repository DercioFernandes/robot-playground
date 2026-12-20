# House scene: sources and licences

## Floor plan: Sears, Roebuck and Co., "The Magnolia" (Honor Bilt No. 2089)

- **Source:** *Honor Bilt Modern Homes*, Sears, Roebuck and Co., Chicago–Philadelphia, **1921**, pages 10–11 ("Ten Room Colonial").
  - Scan: Internet Archive, `honorbiltmodernh00sear`, <https://archive.org/details/honorbiltmodernh00sear>
  - Plan page image: <https://archive.org/download/honorbiltmodernh00sear/page/n13_w1200.jpg>
- **Licence: public domain.** It is a US publication from 1921, so it is out of copyright: US works published before 1930 are in the public domain as of 2026.

### Printed dimensions (1921 plan)

Main block: 40'-0" wide × 36'-0" deep (12.19 m × 10.97 m). Front porch: 10'-0" deep, full width. Sun room: on the right side.

| Floor | Room | Printed size | Metres |
|---|---|---|---|
| 1st | Living room | 15'6" × 20'5" | 4.72 × 6.22 |
| 1st | Dining room | 15'0" × 12'9" | 4.57 × 3.89 |
| 1st | Reception hall | 7'0" × 12'9" | 2.13 × 3.89 |
| 1st | Den | 15'6" × 8'9" | 4.72 × 2.67 |
| 1st | Kitchen | 10'0" × 12'0" | 3.05 × 3.66 |
| 1st | Sun room | 10'0" × 14'0" | 3.05 × 4.27 |
| 1st | Stair hall, rear hall, nook (with fireplace), pantry, lav., rear porch | (not dimensioned) | |
| 2nd | Bedroom (front right) | 15'6" × 15'0" | 4.72 × 4.57 |
| 2nd | Bedroom (rear right) | 15'6" × 15'0" | 4.72 × 4.57 |
| 2nd | Bedroom (front left) | 12'0" × 12'0" | 3.66 × 3.66 |
| 2nd | Bedroom (rear left) | 10'0" × 8'9" | 3.05 × 2.67 |
| 2nd | Sleeping porch | 10'10" × 8'0" | 3.30 × 2.44 |
| 2nd | 2 baths, hall, landing, dressing rooms, decks, balcony | | |

### How the sim adapts it (`house.py`)

The robots need room to move, so:

- **Kept:**
  - the 12.2 m × 11.0 m main block;
  - the full-width front porch with the two-storey portico and balustrades;
  - the reception hall on the axis of the front door;
  - the stair hall behind it, with the rear hall beyond;
  - living room plus fireplace nook behind a colonnade, with the den behind;
  - dining room → butler's pantry → kitchen, with the breakfast booth in the rear-left corner and the rear porch;
  - the lav;
  - the sun room off the living room through French doors;
  - the balcony over the front door (here the porch roof becomes a walkable terrace);
  - the rear deck over the rear porch.
- **Merged or simplified:**
  - The kitchen absorbs the cellar stair, closets and refrigerator lobby (4.35 m × 5.0 m), so it has 1 m+ aisles around an island.
  - The servant stair is removed.
  - Upstairs: the rear-left bedroom becomes a study. Bath 1 + bath 2 + small hall become one family bathroom. The sleeping porch + dressing room become a second bathroom.
  - The four bedrooms become master + 2 bedrooms + study.
  - The porte-cochère is replaced by a gravel driveway along the left side.
- **Stairs:** a straight flight of 16 risers (0.1875 m × 0.256 m) along the stair hall's left wall, rising from the reception-hall opening toward the rear. That leaves a 1.7 m walkway beside it.
  - Upstairs it arrives on a landing over the rear hall. The well is railed on the open sides.
  - The stairs are visual + collidable and not traversable (teleport).
- **Robot clearances:**
  - every doorway is ≥ 0.95 m (the front door is 1.05 m; cased openings and French doors are 1.2–2.0 m);
  - halls are ≥ 1.1 m;
  - the porch is a 2 cm lip;
  - furniture keeps ≥ 0.8 m paths. `lint_overlaps` in `scene_lib.py` checks that no prop overlaps a wall or another prop.
- **Heights:** walls are 2.6 m. The upper floor is at z = 3.0 m (MJCF `f2_` prefix, dollhouse cutaway). There is no roof.

## Furniture: Poly Haven (CC0 1.0)

All models are from <https://polyhaven.com>, licensed **CC0 1.0** (public domain dedication, no attribution required; credited anyway).

- Downloaded as glTF at 1k with `tools/model-prep/fetch_polyhaven.py`.
- Textures are downscaled to 512 px JPEG.
- Stored as `public/sim/scenes/house/props/<id>/`.

| id | Name | Author(s) | URL |
|---|---|---|---|
| `sofa_02` | Sofa 02 | Kirill Sannikov | https://polyhaven.com/a/sofa_02 |
| `ArmChair_01` | Arm Chair 01 | Kirill Sannikov | https://polyhaven.com/a/ArmChair_01 |
| `modern_coffee_table_01` | Modern Coffee Table 01 | Amin | https://polyhaven.com/a/modern_coffee_table_01 |
| `modern_wooden_cabinet` | Modern Wooden Cabinet | Patrik Pangerl | https://polyhaven.com/a/modern_wooden_cabinet |
| `potted_plant_02` | Potted Plant 02 | Rico Cilliers | https://polyhaven.com/a/potted_plant_02 |
| `fancy_picture_frame_01` | Fancy Picture Frame 01 | Rob Tuytel, Rico Cilliers | https://polyhaven.com/a/fancy_picture_frame_01 |
| `hanging_picture_frame_02` | Hanging Picture Frame 02 | James Ray Cock | https://polyhaven.com/a/hanging_picture_frame_02 |
| `vintage_grandfather_clock_01` | Vintage Grandfather Clock 01 | Yann Kervran, James Ray Cock | https://polyhaven.com/a/vintage_grandfather_clock_01 |
| `ornate_mirror_01` | Ornate Mirror 01 | James Ray Cock | https://polyhaven.com/a/ornate_mirror_01 |
| `dining_table` | Dining Table | Aron Łyczek | https://polyhaven.com/a/dining_table |
| `dining_chair_02` | Dining Chair 02 | James Ray Cock | https://polyhaven.com/a/dining_chair_02 |
| `GothicBed_01` | Gothic Bed 01 | Kirill Sannikov | https://polyhaven.com/a/GothicBed_01 |
| `ClassicNightstand_01` | Classic Nightstand 01 | Kirill Sannikov | https://polyhaven.com/a/ClassicNightstand_01 |
| `painted_wooden_nightstand` | Painted Wooden Nightstand | Kirill Sannikov | https://polyhaven.com/a/painted_wooden_nightstand |
| `drawer_cabinet` | Drawer Cabinet | Ulan Cabanilla | https://polyhaven.com/a/drawer_cabinet |
| `GothicCommode_01` | Gothic Commode 01 | Kirill Sannikov | https://polyhaven.com/a/GothicCommode_01 |
| `WoodenTable_03` | Wooden Table 03 | Gabriel Radić | https://polyhaven.com/a/WoodenTable_03 |
| `gallinera_chair` | Gallinera Chair | Ulan Cabanilla | https://polyhaven.com/a/gallinera_chair |
| `wooden_bookshelf_worn` | Wooden Bookshelf Worn | Ulan Cabanilla | https://polyhaven.com/a/wooden_bookshelf_worn |
| `mid_century_lounge_chair` | Mid Century Lounge Chair | Kuutti Siitonen | https://polyhaven.com/a/mid_century_lounge_chair |
| `round_wooden_table_02` | Round Wooden Table 02 | Ulan Cabanilla | https://polyhaven.com/a/round_wooden_table_02 |
| `outdoor_table_chair_set_01` | Outdoor Table Chair Set 01 | James Ray Cock | https://polyhaven.com/a/outdoor_table_chair_set_01 |
| `painted_wooden_bench` | Painted Wooden Bench | Kirill Sannikov | https://polyhaven.com/a/painted_wooden_bench |
| `planter_box_01` | Planter Box 01 | James Ray Cock | https://polyhaven.com/a/planter_box_01 |
| `Rockingchair_01` | Rockingchair 01 | Jorge Camacho | https://polyhaven.com/a/Rockingchair_01 |

Reproduce the downloads (the cache dir is arbitrary):

```
cd tools/model-prep
uv run python fetch_polyhaven.py --raw <cache> --out ../../public/sim/scenes/house/props sofa_02 ArmChair_01 ...
uv run python scenes.py --only house
```

Built from primitives with the contract materials, because no suitable CC0 model exists:
- kitchen units, worktops and appliances;
- bathtubs, toilets and vanities;
- beds in bedrooms 2 and 3;
- rugs, fireplace, window seats;
- windows, doors, columns, balustrades, fence.

Vegetation is `scene.json` `decor` (see `docs/SCENE_CONTRACT.md`).

KayKit Furniture Bits is no longer used by the house.
