# Textures and HDRI (public/sim/textures, public/sim/env)

All assets are **CC0 1.0** (public domain). No attribution is legally required; it's recorded here for provenance.
Downloaded at 1k, then resized to 512 px (1024 px for wood_floor, wall_paint, grass, tatami, light_oak and vinyl_floor), re-encoded as JPEG (q≈82).
Albedos were partly desaturated and brightness-normalised so the MJCF `rgba` tints them (see docs/SCENE_CONTRACT.md).
Processing script: kept outside the repo (Pillow: resize, `ImageEnhance.Color`, brightness normalisation).

| Set (public/sim/textures/…) | Source asset | URL | Author(s) | License |
|---|---|---|---|---|
| wood_floor | Wood Floor (Poly Haven) | https://polyhaven.com/a/wood_floor | Dimitrios Savva | CC0 |
| wood_dark | Walnut Veneer (Poly Haven) | https://polyhaven.com/a/walnut_veneer | Jenelle van Heerden | CC0 |
| tile_floor | Large Floor Tiles 02 (Poly Haven) | https://polyhaven.com/a/large_floor_tiles_02 | Rob Tuytel | CC0 |
| tile_wall | Long White Tiles (Poly Haven) | https://polyhaven.com/a/long_white_tiles | Jenelle van Heerden, Sergej Majboroda | CC0 |
| carpet | Carpet016 (ambientCG) | https://ambientcg.com/view?id=Carpet016 | Lennart Demes (ambientCG) | CC0 |
| wall_paint | Painted Plaster Wall (Poly Haven) | https://polyhaven.com/a/painted_plaster_wall | Amal Kumar | CC0 |
| wall_brick | Red Brick (Poly Haven) | https://polyhaven.com/a/red_brick | Rob Tuytel | CC0 |
| facade | White Stucco (Poly Haven) | https://polyhaven.com/a/white_stucco | Amal Kumar | CC0 |
| cabinet | White Oak Veneer (Poly Haven) | https://polyhaven.com/a/white_oak_veneer | Jenelle van Heerden | CC0 |
| marble | Marble006 (ambientCG) | https://ambientcg.com/view?id=Marble006 | Lennart Demes (ambientCG) | CC0 |
| fabric | Rough Linen (Poly Haven) | https://polyhaven.com/a/rough_linen | colormass, Rico Cilliers | CC0 |
| concrete | Concrete Floor 02 (Poly Haven) | https://polyhaven.com/a/concrete_floor_02 | Rob Tuytel | CC0 |
| paving | Stone Pavers (Poly Haven) | https://polyhaven.com/a/stone_pavers | Amal Kumar | CC0 |
| gravel | Gravel Floor (Poly Haven) | https://polyhaven.com/a/gravel_floor | Jenelle van Heerden, Matterfield | CC0 |
| asphalt | Asphalt 02 (Poly Haven) | https://polyhaven.com/a/asphalt_02 | Rob Tuytel | CC0 |
| deck_wood | Wood Floor Deck (Poly Haven) | https://polyhaven.com/a/wood_floor_deck | Dimitrios Savva | CC0 |
| dirt | Brown Mud Leaves 01 (Poly Haven) | https://polyhaven.com/a/brown_mud_leaves_01 | Rob Tuytel | CC0 |
| grass | Grass004 (ambientCG) | https://ambientcg.com/view?id=Grass004 | Lennart Demes (ambientCG) | CC0 |
| stone | Rock Surface (Poly Haven) | https://polyhaven.com/a/rock_surface | Amal Kumar | CC0 |
| bark | Bark Brown 02 (Poly Haven) | https://polyhaven.com/a/bark_brown_02 | Rob Tuytel | CC0 |
| leaves (also `hedge`) | Grass001 (ambientCG) | https://ambientcg.com/view?id=Grass001 | Lennart Demes (ambientCG) | CC0 |
| roof_tiles | Roof Tiles (Poly Haven) | https://polyhaven.com/a/roof_tiles | Stephan Seeliger | CC0 |
| tatami (scenes-v2) | Tatami Mat (Poly Haven) | https://polyhaven.com/a/tatami_mat | Charlotte Baglioni | CC0 |
| shoji_paper (scenes-v2) | Paper001 (ambientCG) | https://ambientcg.com/view?id=Paper001 | Lennart Demes (ambientCG) | CC0 |
| light_oak (scenes-v2) | Laminate Floor 02 (Poly Haven) | https://polyhaven.com/a/laminate_floor_02 | Dario Barresi, Charlotte Baglioni | CC0 |
| painted_metal (scenes-v2) | Blue Metal Plate (Poly Haven), fully desaturated, contrast 0.4 | https://polyhaven.com/a/blue_metal_plate | Rob Tuytel | CC0 |
| brushed_metal (scenes-v2) | Metal009 (ambientCG) | https://ambientcg.com/view?id=Metal009 | Lennart Demes (ambientCG) | CC0 |
| epoxy_floor (scenes-v2) | Smooth Concrete Floor (Poly Haven), desaturated, contrast 0.4 | https://polyhaven.com/a/smooth_concrete_floor | Dimitrios Savva | CC0 |
| vinyl_floor (scenes-v2) | Procedural vinyl composite tile (0.3 m, speckled), generated with numpy/Pillow for this project | (own work) | robot-playground | CC0 |
| stone_paving (scenes-v2) | Granite Tile 04 (Poly Haven) | https://polyhaven.com/a/granite_tile_04 | Amal Kumar | CC0 |
| hotel_carpet (scenes-v2) | Carpet008 (ambientCG) | https://ambientcg.com/view?id=Carpet008 | Lennart Demes (ambientCG) | CC0 |
| leather (scenes-v2) | Leather White (Poly Haven) | https://polyhaven.com/a/leather_white | Rob Tuytel | CC0 |
| terrazzo (scenes-v2) | Terrazzo Tiles (Poly Haven) | https://polyhaven.com/a/terrazzo_tiles | Amal Kumar | CC0 |
| polished_stone (scenes-v2) | Marble 01 (Poly Haven) | https://polyhaven.com/a/marble_01 | Rob Tuytel | CC0 |

| HDRI (public/sim/env/…) | Source | URL | Author(s) | License |
|---|---|---|---|---|
| sky_1k.hdr | Kloofendal 48d Partly Cloudy (Pure Sky), 1k | https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky | Greg Zaal, Jarod Guest | CC0 |

Licenses: Poly Haven https://polyhaven.com/license · ambientCG https://docs.ambientcg.com/license/
