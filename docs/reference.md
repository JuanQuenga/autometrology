# autometrology · CLI and file format

[Start here](../README.md) · [Five real photographs](../examples/srt8/README.md) · [Measure another car](your-car.md)

Measure a rigid vehicle or product from real photographs, model it in your preferred CAD or mesh editor, and test the exported geometry against the same cameras. The Python library, CLI and [Agent Skill](../SKILL.md) work together. You supply photographs, dimensions, observations and geometry. The tools solve camera parameters and report geometric evidence. Accuracy depends on the measurements, baseline and lens model.

```text
real photos → board → marked pixels ──┐
factory dimensions + shared controls ├→ calibrate → cameras in mm
optional SfM pose seeds ──────────────┘        │
                    ┌─────────────────────────┼───────────────────┐
              triangulate / depth           polar           masks / labels
                    ↓                         ↓                   │
              broad sections          wheel measurements          │
                    └────────→ CAD / mesh editor ←────────────────┘
                                      ↓ export
              verify + rayqa + highlights + render → compare / viewer
                              ↑ iterate per assembly
```

## Install

Use Python 3.10+ and Git. From a fresh environment install directly from GitHub.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'git+https://github.com/JuanQuenga/autometrology.git'
autometrology --help
```

For development or optional engines, clone the repository.

```sh
git clone https://github.com/JuanQuenga/autometrology.git
cd autometrology
python -m pip install -e '.[dev,ray]'
pytest -q
ruff check .
ruff format --check .
```

| Extra | Purpose |
| --- | --- |
| core | NumPy, SciPy, Pillow, PyYAML and trimesh. Includes threadpoolctl and CPU triangle tracing for small meshes. |
| vision | pycolmap reconstruction from a matched database |
| depth | PyTorch, torchvision and Transformers for local Depth Pro inference |
| ray | Embree acceleration via embreex, recommended for dense meshes |
| blender | Headless bpy / Cycles. Use a Python ABI with an available bpy wheel, e.g. CPython 3.11 on Linux with bpy 4.4. |
| all | All four runtime extras where supported |
| dev | pytest and Ruff |

The checkout contains five licensed practice photographs. The Python wheel includes the synthetic starter. Bring licensed photos, model weights and HDRIs for other jobs. The optional DA3 adapter accepts an already loaded upstream model. Install that model's own runtime separately.

## Five-minute synthetic check

```sh
autometrology init vehicle.yaml
autometrology calibrate vehicle.yaml solved.json
autometrology triangulate solved.json points.json
```

The [example](../examples/vehicle.yaml) contains simulated pixel observations in two galleries with offset initial poses. These commands need no image files. Expect about 12° steering in `walk`, near-zero synthetic RMS and a seam near `[1350, -890, 900]` mm. This checks the math under ideal conditions. Real observations have uncertainty.

## Describe your subject

YAML and JSON are interchangeable. Paths resolve from the working directory. Use unique string IDs without slashes. Select views with `gallery/view`. This excerpt illustrates the schema. Use the complete example above for a solvable dataset.

```yaml
dimensions:
  length: 4300
  width: 1800
  height: 1450
  wheelbase: 2600
  front_track: 1520
  rear_track: 1510
  front_od: 650
  rear_od: 650
symmetry_y: 0
landmarks:
  roof: [1200, -600, 1450]
  post: [520, -730, 960]
mirrors: {roof_r: roof}
free: [post]
galleries:
  walk:
    steering: 0
    fit_steering: true
    views:
      side:
        image: walk.png
        camera:
          size: [960, 640]
          eye: [-1900, -5570, 2090]
          target: [1300, 0, 710]
          focal: 1050
          aspect: 1
          crop: [0, 0]
          radial: [0, 0]
        fit: [eye, rot]
        marks: {roof: [519.54, 210.21], front_left: [337.16, 446.74]}
        rims:
          - {wheel: front_left, radius: 220, offset: 0, uv: [371.78, 437.46]}
        tracks: {seam: [570.29, 313.12]}
        mask: side-mask.png
        zones: {nose: [0, 200, 280, 500]}
        light: [-1, -2, 3]
        glints: [[445.1, 330.2]]
```

- Use millimeters. X increases rearward from the front axle, Y toward vehicle right (passenger side for left-hand drive), Z up from ground. The symmetry plane is Y = `symmetry_y`. Generated IDs are `front_left`, `front_right`, `rear_left`, `rear_right`. By default hub heights are half of the supplied outer diameters. A top-level `hub_heights: {front: 353.4, rear: 358.4}` gives the loaded radii in mm instead. You can then omit nominal diameters if they should not be checked against compressed tires. For other products omit wheelbase and provide measured 3D landmarks.
- Give image dimensions after EXIF orientation. Pixel (0,0) is the top-left pixel center. Camera axes are right, down, forward. Supply `target` for a level initial aim or `rot` as a world-to-camera rotation vector in radians. Focal length is in horizontal pixels. Aspect is fy/fx. Crop is principal-point displacement in pixels from the image midpoint. Radial distortion multiplies normalized coordinates by 1 + k1 r² + k2 r⁴.
- The robust bundle uses known 3D coordinates, mirrors and axle geometry as hard constraints. Only `free` landmarks move. The default per-view fit is eye and rotation. Use `fit: []` to lock a view. Add focal, aspect, crop or radial selectively. Start close to the solution with well-spread, noncoplanar controls. Sparse or ambiguous views need more evidence. Length, width and height are independent verification targets.
- Supply several rim points per visible arc. Omit `theta` to fit the unknown phase along the circle, or specify degrees from +X toward +Z. Offset is signed mm along the steered +Y axle. Both front wheels share one steering angle per shoot. Track IDs designate homologous pixels for separate triangulation. Poor baselines and failed consensus return null.
- Give a view a `holdout` mapping in the same form as `marks`. Per-point Euclidean residuals appear in `holdout_px` after fitting. Never reuse a fit observation under both fields. The `rms_px` map includes fitted landmark and rim point errors, with one squared 2D distance per observation. Neither field measures uncertainty in mm. Run `autometrology overlay solved.json walk/side overlay.png` for fitted rim ellipses, picked points, projections and holdouts. The `--no-legend` option preserves the top-left area. The photo must match its oriented camera size.
- For optional SfM use `autometrology.calibrate.sfm(database, images, output)` with a matched COLMAP database and existing output directory. Select a returned reconstruction, then call `seed_sfm(spec, reconstruction, controls)` with at least three noncollinear landmark names mapped to SfM XYZ positions. Image names must match. This seeds poses while retaining your intrinsics. Run `calibrate` to refine them.

## Measure and inspect

The following examples assume you supplied the named photos, arrays and meshes. Save output separately from original inputs.

```sh
autometrology board sheet.png walk.png detail.png
autometrology board pick.png walk.png --box 260 370 430 520 --zoom 8 --step 10
autometrology polar solved.json walk/side front_left 330 wheel.png --offset -80
autometrology depth solved.json walk/side field.npy cloud.npy --stride 8
autometrology masks walk.png audit.png --ref side-mask.png --pred qa/walk/side.png --zones zones.yaml --diff miss.png
```

Grid labels use original pixels. For a crop-local coordinate inside the image, use `board.source_pixel((x,y), box, zoom)` after subtracting the 24 px caption. Polar rows span zero to the chosen radius and columns span one turn. Sample separate planes for rotors, lugs and sidewalls.

Depth takes a full-resolution H×W relative Z array or inverse Z with `--inverse`. Use `- cloud.npy --depth-pro path/to/checkpoint` in place of the field and output arguments to infer canonical inverse depth locally. Set a view's `depth_anchors` to a list of visible surface landmark IDs spanning depth, otherwise all marks are used. Fit an affine registration to camera Z or inverse Z, apply the optional mask and back-project to N×3 mm. In Python, `depth.da3(model, images, cameras)` passes rectified RGB frames and calibrated poses in meters to a DA3 inference object and maps predictions back to photo grids. Use equal-sized Pillow images and matching Camera objects. Use clouds only for broad curvature. See [the worked depth comparison](depth.md) for an example of registering a relative field, sampling the mesh and inspecting a door in section.

Masks are white foreground on black. Without `--ref`, a simple RGB background-distance key writes `audit.mask.png`. Set `--bg R G B` and `--tolerance` for a controlled backdrop. Hand-correct difficult scenes. The audit shows lifted shadows and tinted background. Zones use rectangular [left, top, right, bottom) bounds. Signed distances sample predicted edges against the nearest reference edge. Positive means excess, negative means shortfall. Inspect MAE and IoU together. Missing edges yield null distances. The difference image shows extra mesh coverage in cyan and missing coverage in orange. The input mask and photo must have identical dimensions.

```sh
autometrology rayqa solved.json exterior.obj qa --inner cabin.obj
autometrology highlights solved.json body.obj
autometrology verify solved.json complete.obj --wheels wheels.yaml --tolerance 2
autometrology render solved.json walk/side body.obj 'frame-{i}.png'
autometrology compare review.html walk.png frame-0.png
autometrology viewer complete.obj inspect.html --colors '#b43333' '#315477'
```

The default frame uses millimeters and Z up. For GLB exports, set `mesh_frame` in the spec. This example moves the front axle from 863 mm behind the nose to the origin after rotating a Y-up scene. Only apply this shift if it matches your own file.

```yaml
mesh_frame:
  units: m
  up: Y
  yaw_deg: 0
  translate_mm: [-863, 0, 0]
```

The loader applies instance transforms, then unit conversion (`mm`, `cm`, `m`, `in`), level correction (`Y` maps XYZ to X, −Z, Y, or use `Z`), yaw about +Z, and finally translation in mm. Use `viewer model.glb inspect.html --spec solved.json` to supply the same frame. The complete example includes [wheel and body node selectors](../examples/srt8/observations.yaml).

Ray QA writes camera-Z arrays (NaN misses) and binary coverage images for every view. It counts interior hits preceding the outer shell, exposed interior rays and missing expected coverage. Supply a solid glazing proxy and accurate expected-coverage masks. Openings and silhouette mismatch can also trigger flags. Glints use world directions **toward** the light and compare half-vectors with interpolated vertex normals in degrees. Misses return null. Missing normals are estimated by trimesh.

Use `--view walk/side` to run `rayqa` on one camera. Repeat it for a subset. Install `[ray]` and use `--backend embree` for dense meshes. If a mask is present, `outline` compares all coverage including gaps between spokes. `exterior` fills enclosed holes in both masks before scoring. They answer different questions. `daylight` counts unmatched observed pixels, including such openings.

Verification checks axis-aligned extents and both sides independently. Supply `wheels.yaml` mapping each wheel ID to its aligned full tire mesh. Alternatively, use `measurement.wheels` in the spec. Each of the four IDs maps to a list of case-sensitive shell patterns for assembled tire node names. Patterns must match and groups may not overlap. Use `measurement.width_exclude` for mirrors and other protrusions to exclude from the `width` check. Add `full_width` to `dimensions` to check the complete assembly too. Tire centers come from bounding-box midpoints. Missing required measurements or out-of-tolerance dimensions exit 1.

Set a top-level `rig` or a per-view replacement. Cycles resets its scene, so run in a fresh process. Wall centers, sizes and card positions use **meters**. Wall rotations use XYZ Euler radians. Each card position produces one frame. Leave out the HDRI for black studio, set `zebra: true` for reflection stripes, or set `watts: 0` for environment-only lighting.

```yaml
rig:
  samples: 32
  threads: 2
  hdri: environment.hdr
  paint: [0.24, 0.05, 0.04]
  walls:
    - {center: [1, 4, 1.5], size: [9, 0.1, 3]}
    - {center: [1, 3, 3], size: [9, 2, 0.1]}
  cards: [[0, -2, 4], [2, -2, 4]]
  watts: 600
  zebra: false
```

Comparison HTML embeds photo/render pairs with an opacity slider. Treat it as private when photos are restricted. The offline viewer embeds geometry, normals, swatches and MIT-licensed Three.js 0.160.1. Open locally in a WebGL browser, drag to orbit, scroll to zoom and toggle zebra mode. Both inspection renderers use a single finish across the supplied mesh.

## Give the skill to an agent

Copy [skills/autometrology](../skills/autometrology) into a configured skills directory, for example `~/.codex/skills/autometrology` or `.claude/skills/autometrology`. The root [SKILL.md](../SKILL.md) is the same standalone instruction file. For T3 Code, Antigravity or another coding agent, attach it or ask the agent to read it in the checkout. Make the CLI available in the agent's environment.

> Use the autometrology skill on my walkaround. Audit the labels and solve cameras before modeling. Reserve validation views and report per-zone errors after each assembly.

## License

[MIT-advertising](../LICENSE) for source starting in 0.2.0. Read the [credit instructions](../CREDITS.md) for the example, earlier release and third-party components.
