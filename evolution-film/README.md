# From the first cell to the first fire

A short film: the Earth in space, a slow descent through a cloud into the ocean, the first cells,
early animals, a fish that walks ashore, dinosaurs and their end, mammoths in a blizzard, and
early humans making fire. 1920 x 1080, 24 fps, with its own soundtrack.

Everything is computed. No footage and no AI image or video generator was used.

## Shots

| Shot | What happens | Made by |
| --- | --- | --- |
| s01 | Earth from space, zoom to an atoll in the Pacific | `earth.py`, `veil.py` (real satellite imagery) |
| s02 | Out of the cloud, through the surface, into the deep | `dive.py`, `sea.py`, `sea.ispc`, `waves.py` |
| s04 | First cells, division, embryo, swimming larva | `cells_final.py`, `cells_b.py`, `cell.ispc`; from the first division on `cells_c.py`, `cell_c.ispc`; floating specks fade in and out with `dustfix.py` |
| s05 | Jellyfish | `jelly.py`, `jelly.ispc` |
| s06 | Devonian sea floor: trilobites, sea lilies, ammonoids, a giant shark | `reefshot.py`, `critters.py`, `reef_finish.py` |
| s07 | Tiktaalik leaves the water | `tetra.py`, `dayfin.py` |
| s08a | Triceratops herd at a misty lake | `herd.py`, `forest.py`, `dayfin.py` |
| s08b | T. rex in the mist | `rexshot.py`, `trex.py`, `dayfin.py` |
| s08c | The light of the impact arrives | `rexclose.py`, `nightfin.py` |
| s09 | Woolly mammoths in a blizzard | `mammoth.py`, `blizzard.py`, `dayfin.py` |
| s10 | Flint sparks over dry grass | `fireshots.py`, `man.py`, `people.py`, `handskin.py`, `nightfin.py` |
| s11 | The ember is blown into flame | `fireshots.py`, `lashes.py`, `flame.py`, `burn.py`, `nightfin.py` |
| s12 | The band around the fire under the Milky Way | `camp.py`, `shrubs.py`, `sky.py`, `skymap.py`, `nightfin.py` |

`edl.py` is the timeline that both `edit.py` (picture) and `sound.py` (score and sound design) follow.

## How it works

- Ocean, clouds, underwater light, cells and jellyfish use purpose-written ray marchers (ISPC).
- Animals, plants and people are path traced with Blender Cycles at 12 fps. Each frame also stores
  how far every point moves, so noise can be averaged along the motion and the frames in between can be computed
  (`interp.py`, `warp.py`). Moments that move too fast for that are rendered as true half-steps
  (`halflist.py` finds them, `halfstep.sh` renders them). `ragged.py` finds computed frames whose edges came out
  rougher than those of their neighbours; `patch.py` puts true half-steps in their place afterwards.
- Shiny eyes need care: the renderer's depth and motion passes describe what an eye mirrors, not the eye. `heal()` in
  `nightfin.py` continues both from the skin around it, otherwise the shutter blur drags skin over the iris.
  `refinish.py` finishes a whole night shot again from its renders after such a change.
- Fire and smoke come from a 3D gas simulation. The light they throw is rendered separately per source,
  so it can flicker at the full frame rate.
- The soundtrack is synthesized from scratch.
- `narrate.py` adds the optional English narration (Kokoro text to speech, voice Michael): it holds the script with its times,
  lowers the film sound under each line, and writes subtitles. The picture is copied unchanged when the sound is swapped.

## Rebuilding

The scripts are kept as they were used: they expect the downloaded source data and the generated
plant library next to them, and there is no single command that rebuilds everything.
The order was: download imagery (`hima_full.py`, `hima_lapse.py`, `s2mos.py`), build the renderers
(`build_*.sh`), grow the plants (`gen_all.sh`), render the shots (`runlist.sh` works through `queue.txt` and picks up where it stopped), finish them
(`reef_finish.py`, `dayfin.py`, `nightfin.py`), then `edit.py` and `sound.py`.

`edit.py` can write the film in parts (`film/m0.mkv`, `film/m1.mkv`, ... with a first and last frame), so finished
stretches can be edited while later shots still render. `deliver.sh` joins the parts with the sound and makes every
delivered version: a 1080p file to keep, and three sizes for the web page in `page/` (480p and 720p H.264, 1080p AV1).
`page/build.py` then takes the chapter stills from the film and writes the page. The player starts with a size that fits
the connection, steps down when playback stalls, and shows its progress while loading. The page text is in Indonesian.
On a 4-core machine without a graphics card, rendering takes most of a day.

## Sources and credits

- Himawari satellite imagery: Japan Meteorological Agency, via NOAA open data
- Contains modified Copernicus Sentinel data 2026
- Star counts: ESA / Gaia / DPAC (Gaia DR3)
- Animal scans: Google Scanned Objects (CC-BY 4.0), rescaled, re-posed and re-shaded. The scans are of
  toy figures, so check the rights of the original sculpts before any commercial use.
- Human body model: MakeHuman / MPFB2 (CC0), via Anny
- Plants, rocks and corals: Infinigen (BSD-3)
- Renderer: Blender Cycles
