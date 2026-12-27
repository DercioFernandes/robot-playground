# Scene audio

All recorded ambience is **CC0 1.0** (public domain dedication, http://creativecommons.org/publicdomain/zero/1.0/), checked on each sound's Freesound page on 2026-12-27. Files are Freesound HQ previews, trimmed, made mono, loudness-normalised and crossfade-looped with `tools/audio/make_loop.py` (mono MP3, 64 kbps). Credit is not required by CC0 but given anyway.

| Scene | File | Source | Author | Segment |
|---|---|---|---|---|
| tokyo_apartment | public/sim/scenes/tokyo_apartment/audio/ambience.mp3 | "TokyoStreetAtNight_120.wav" https://freesound.org/people/markystar/sounds/42195/ (Shinagawa after 1 AM, from a 6th-floor window) | markystar | 60-112.5 s |
| city_park | public/sim/scenes/city_park/audio/ambience.mp3 | "Small_City_Birds_Distant_Vehicles_Ambient.wav" https://freesound.org/people/gokalp_gonen/sounds/640600/ | gokalp_gonen | 5-57.5 s |
| factory | public/sim/scenes/factory/audio/ambience.mp3 | "JM_AMB_INT_Factory 01 - Modern Machines" https://freesound.org/people/Julien_Matthey/sounds/751276/ | Julien_Matthey | 3-55.5 s |
| conbini | public/sim/scenes/conbini/audio/ambience.mp3 | "Fridge, freezer, hum, convenience store, shop (2012).wav" https://freesound.org/people/TRP/sounds/616829/ | TRP | 10-57.5 s |
| hotel_room | public/sim/scenes/hotel_room/audio/ambience.mp3 | "130515 Room tone, hotel, very neutral eventless NYC" https://freesound.org/people/TRP/sounds/715661/ | TRP | 10-52.5 s |
| house | public/sim/scenes/house/audio/ambience.mp3 | "Suburban Morning Birds and Traffic" https://freesound.org/people/CHallSmith/sounds/870561/ | CHallSmith | 10-62.5 s |

Everything else (footsteps, servo whine, hums, fountain, machines, birds, crossing chirps, distant train, the two-note shop door chime) is synthesized at run time in `src/audio/synth.ts`: original work, no samples. The door chime is an original two-note motif, not any store chain's melody.
