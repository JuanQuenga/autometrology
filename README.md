# autometrology

**Measure a car from photographs. Build the surfaces. Put the model back in the same cameras.**

[Run the example](#run-the-example) · [Measure your own car](docs/your-car.md) · [Command reference](docs/reference.md) · [Agent skill](SKILL.md) · [Chrysler source](https://github.com/JuanQuenga/chrysler-300c-srt8)

[![Demo: photos of a silver SRT8, the camera fit, a wipe from photo to model and an orbit around the model](docs/images/demo.webp)](docs/demo.mp4)

[Watch in 1080p](docs/demo.mp4) · Photos by [OWS Photography](CREDITS.md#silver-srt8-photographs), CC BY 4.0. The photos and the model show two different SRT8s.

A good silhouette can hide a flat door, a misplaced badge or an entire missing wheel. This toolkit gives you a way to find those errors. Start with a walkaround and a few known dimensions. Fit camera positions in millimeters, recover points shared across views, then check the mesh you build in Blender, SolidCraft or another editor.

The **Python CLI** handles measurement, projection and inspection. The **[skill](skills/autometrology/SKILL.md)** guides an agent through the decisions. You or your agent identify physical landmarks and build the surfaces. The [2010 Chrysler 300C SRT8](https://github.com/JuanQuenga/chrysler-300c-srt8) is a complete, editable example of that modeling work.

## Run the example

Use Python 3.10 or newer. These commands use the real photographs in the checkout. The first exercise runs locally on a CPU without a 3D editor, a GPU or model weights.

```sh
git clone https://github.com/JuanQuenga/autometrology.git
cd autometrology
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
mkdir -p work

autometrology calibrate examples/srt8/observations.yaml work/fit.json
autometrology overlay work/fit.json deck/profile work/fit.png
autometrology triangulate work/fit.json work/points.json --tolerance 5
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. Run the examples from the repository root. Open **`work/fit.png`** and follow the short lines between each click and its prediction.

![A cyan ellipse follows each rim. Gold dots are withheld from the camera fit. The long gold mark near the front door is a trim difference.](docs/images/fit.jpg)

| What to look for | Result on this example |
| --- | --- |
| Are the two wheels explained by one vehicle frame? | 80 rim picks across four views, one shared steering angle of about 5.29° |
| Does the projection land on features that were kept out? | The profile’s two handle centers miss by 2.0 and 3.8 px |
| Where does the model fail? | The badge on the silver car is 65.5 px away from the 2010 position |
| Can two or more photos locate it? | The reconstructed silver badge is about 586 mm behind the front axle. The red car’s control is at 826 mm |

The silver LX is a **different car** from the red 2010 used to build the model. Its year is unconfirmed. Look at the door seam in both crops. Moving the whole camera to align that badge would pull the rest of the door out of place.

![The silver car's badge sits ahead of the door gap. The modeled badge is on the door.](docs/images/badge.jpg)

[Open all five comparisons, inputs and residuals →](examples/srt8/README.md)

## How to work from a walkaround

| Step | What you supply | What you get |
| --- | --- | --- |
| 01 · Record | Oriented photos of one car, wheelbase, tracks and tires | Labeled pixel grids with `board` |
| 02 · Fit | Corresponding corners, rim arcs and camera guesses | Solved poses, lens parameters, steering and withheld errors with `calibrate` and `overlay` |
| 03 · Recover | Repeated clicks on the same physical detail | Millimeter points with `triangulate`, wheel coordinates with `polar` and optional depth clouds |
| 04 · Shape | Shared seams, cross-sections and a modeling tool | Your editable CAD or polygon model |
| 05 · Check | An aligned mesh, masks and the same cameras | Dimensions, ray depth, silhouette differences, reflections and side-by-side views |

### Measure a wheel on its own plane

```sh
autometrology polar work/fit.json deck/profile rear_right 272.86 work/wheel.png --offset 120.8
```

![The photographed rear rim and the same face unwrapped into a strip showing the repeating spokes](docs/images/wheel.jpg)

The rim face becomes a strip. Columns advance around the wheel and rows run from center to flange. This makes spoke spacing easy to count. Here **272.86 mm** is the fitted outer lip radius. A nominal 20-inch wheel refers to the bead seat. The two circles differ.

### Check an actual exported mesh

Download [SRT8.glb](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.2.0/SRT8.glb) into `work/`. Use the accelerated ray backend for this five-million-triangle assembly.

```sh
python -m pip install -e '.[ray]'
autometrology verify work/fit.json work/SRT8.glb
autometrology rayqa work/fit.json work/SRT8.glb work/qa --view deck/profile --backend embree
autometrology masks examples/srt8/profile.jpg work/audit.png --ref examples/srt8/profile-mask.png --pred work/qa/deck/profile.png --diff work/misses.png
```

![Orange shows regions only in the traced photo. Cyan shows excess geometry along the upper body.](docs/images/coverage.jpg)

The raw coverage agrees over **96.81%** of the union. Filling enclosed holes brings the exterior silhouette to **97.21%**. The hand contour spans the openings between spokes. Ray tracing sees through them. The [report](examples/srt8/rays.json) keeps both measurements, plus local errors at the roof, deck, tire, nose and sill.

### Does a single photo recover the door curve?

![Registered depth from a photo, depth from the model, their differences and a vertical section through the front door](docs/images/profile-depth.png)

Follow the white line down the front door. From 662 to 270 mm above the ground, the registered Apple Depth Pro estimate turns inward **19.1 mm**. Rays through the GLB give **53.4 mm**. The small bump on the cyan curve is the side molding. It nearly disappears in the estimate.

The photo and the model represent different cars. This is a check on the method. [Recreate the comparison and inspect the section data →](docs/depth.md)

## Start another car

Follow the [field guide](docs/your-car.md) for a first camera fit without a pre-existing mesh. The [reference](docs/reference.md) covers the YAML schema, optional COLMAP and depth workflows, mesh axes, Cycles rendering, normals, a comparison slider and a standalone inspection viewer.

To use a coding agent, give it [SKILL.md](SKILL.md) or copy [the skill folder](skills/autometrology) into its configured skills directory. Make the CLI available in its environment. An example starting brief follows.

> Read the autometrology skill. Inventory my walkaround and dimensions. Pick one car and keep the other galleries separate. Save the clicks and five unused checks. Show me the projected rims before building the panels. After each change, compare every camera and record the largest remaining errors.

Contributions are welcome. To run the checks, install `python -m pip install -e '.[dev,ray]'`, then run `python -m pytest -q`, `ruff check .` and `ruff format --check .`.

## Credit and reuse

> This project uses [autometrology](https://github.com/JuanQuenga/autometrology) by Juan Quenga.

Code from 0.2.0 uses [MIT-advertising](LICENSE). Acknowledge use and retain the full notice as described in [CREDITS.md](CREDITS.md). The earlier MIT snapshot retains its original terms.

[OWS Photography](CREDITS.md#silver-srt8-photographs) made the five silver-car photos. Juan Quenga made the mesh, renders and measurement graphics. These materials use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The teaching images are resized, masked, cropped and annotated. Follow the [individual source links and credit instructions](CREDITS.md) when reusing them.
