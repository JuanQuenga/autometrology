# A second SRT8 in five cameras

[Back to the project](../../README.md) · [Sources and licenses](../../CREDITS.md) · [How to measure another car](https://github.com/JuanQuenga/autometrology/blob/main/docs/your-car.md)

The red **2010 Chrysler 300C SRT8** is the modeling subject. This silver LX was photographed by [OWS Photography](https://commons.wikimedia.org/wiki/User:OWS_Photography) in March 2025. Its model year is unconfirmed. We used it to check how well the existing shapes transfer to another specimen. The geometry was already built. The camera solve used known points on it.

The renders share the 2010 panels and lamp internals. We changed the paint, rotated the front wheel assemblies to the gallery's common steering angle and put the car under a studio rig. The ride height, wheel rotation around each axle and brake components stay as modeled. The photos only appear as observations and in the comparison layout.

## Files you can inspect

| File | Contents |
| --- | --- |
| [observations.yaml](observations.yaml) | Five starting cameras, 126 body control observations, 80 sampled rim points and 38 withheld checks |
| [calibrated.json](calibrated.json) | Solved poses, rim phases, fit RMS and individual withheld pixel errors |
| [tracks.json](tracks.json) | Four details triangulated from independent clicks on the body |
| [profile contour](profile-contour.json) · [mask](profile-mask.png) | A manually traced outline in 1440 × 960 source coordinates and its filled polygon |
| [rays.json](rays.json) | Raw ray coverage in all views and regional scores against the profile trace |
| [verify.json](verify.json) | Seven dimension checks on the released GLB, including both sides of the wheelbase |
| [preparation.json](preparation.json) | Original image checksums, sizes, crop and privacy edits |

## Reproduce it

Run from this checkout's root. Install [autometrology](https://github.com/JuanQuenga/autometrology) 0.2.0 or newer. The two repositories keep the same example paths. The five views are named `deck/front`, `deck/oblique`, `deck/profile`, `deck/rear` and `deck/lamp`.

```sh
mkdir -p work
autometrology calibrate examples/srt8/observations.yaml work/solved.json
autometrology overlay work/solved.json deck/profile work/marks.png
autometrology triangulate work/solved.json work/tracks.json --tolerance 5
autometrology polar work/solved.json deck/profile rear_right 272.86 work/rear.png --offset 120.8
```

The wheelbase fixes longitudinal scale at 3048 mm. The effective rim circle has a radius of 272.86 mm and an outward offset of 120.8 mm from the wheel center plane. Those values describe the observed outer lip, separate from the nominal bead seat and published mounting offset. The loaded hub heights of 369.4 and 353.4 mm are estimates for the silver-car fit. The solver uses a circular rim plane with shared front steering. Small camber and load differences remain.

![Camera projection and withheld landmarks](../../docs/images/fit.jpg)

**Read the colors.** White rings are fit observations. Cyan shows projections and fitted rim circles. Amber rings are excluded from the numerical fit. They include deliberately difficult points chosen during inspection. These checks help diagnose errors. They were selected with prior knowledge of the car.

| Original frame | Fit points + rim picks | Fit RMS | Withheld marks | Median withheld error |
| --- | ---: | ---: | ---: | ---: |
| [Front](front.jpg) | 28 + 12 | 4.87 px | 10 | 12.34 px |
| [Oblique](oblique.jpg) | 34 + 24 | 2.96 px | 7 | 6.21 px |
| [Profile](profile.jpg) | 22 + 24 | 3.56 px | 4 | 2.88 px |
| [Rear](rear.jpg) | 31 + 20 | 5.30 px | 13 | 8.75 px |
| [Lamp](lamp.jpg) | 11 + 0 | 24.11 px | 4 | 49.07 px |

The RMS values describe reprojection of the marked controls. They do not measure the entire mesh or predict millimeter accuracy. The lamp has a fixed focal estimate and no visible wheel anchors. Its pose is especially uncertain. Initial guesses came from earlier trial fits. The published setup holds the crop and radial coefficients fixed.

## Inspect the matched views

![Front photograph and render](../../docs/images/front.jpg)

**Front.** Compare the gap above the fog lamp, the dip in the chin and the transition from the hood to the headlight. Studio reflections make the modeled headlight bowls brighter.

![Front three-quarter photograph and render](../../docs/images/oblique.jpg)

**Oblique.** The wheels constrain the camera. Look at the lower door return and the end of the side molding. The door handles are separate objects on the shoulder.

![Profile photograph and render](../../docs/images/profile.jpg)

**Profile.** The model's badge is on the door. The photograph places the corresponding trim ahead of the seam. The two handles are about 2.0 and 3.8 pixels from the held-out clicks. The badge misses by 65.5 pixels.

![Rear photograph and render](../../docs/images/rear.jpg)

**Rear.** Follow the bumper joint to the lower corner of the light, the shoulder to the outer lens, and the break across the trunk. The plate and the surrounding trim differ.

![Close-up showing different lamp bands and trunk contours](../../docs/images/lamp.jpg)

**Lamp.** The silver car has three horizontal clear bands. The red 2010 has two. The surrounding trunk profile also differs. We left that disagreement visible to preserve the 2010 geometry.

## Audit the released model

Save [SRT8.glb](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/SRT8.glb) in `work/`. Use the `ray` extra for this mesh.

```sh
autometrology verify work/solved.json work/SRT8.glb
autometrology rayqa work/solved.json work/SRT8.glb work/qa --backend embree
autometrology masks examples/srt8/profile.jpg work/audit.png --ref examples/srt8/profile-mask.png --pred work/qa/deck/profile.png --diff work/diff.png
```

![The raw exported geometry compared to the trace in the photograph](../../docs/images/coverage.jpg)

The GLB uses meters with Y up. The supplied `mesh_frame` brings it into the front-axle frame in millimeters. This test uses the **unchanged red-car wheel pose** from that GLB. The silver renders above use the measured steering. The projected shape overlaps the trace by 96.80% before filling holes and 97.21% after filling them. The mean absolute edge distance for the filled silhouette is 3.57 px and the sill region is 5.28 px short on average. The manually outlined ground contact is uncertain in the shadows.

## What happens below the handle?

The [door depth study](../../docs/depth.md) follows one vertical line across the profile. Compare the [210 pairs of 3D points](depth-section.csv) with the [summary](depth-stats.json). Coordinates are in millimeters from the front axle, with positive Y to the right and Z up. The first three columns come from an Apple Depth Pro estimate registered to the camera. The last three are hits on the released GLB.

## Attribution

Photographs © [OWS Photography](../../CREDITS.md#silver-srt8-photographs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized and masked. The lamp image was also cropped. Panels use additional crops, annotations, comparisons and perspective transforms. Original renders and annotations © Juan Quenga under the same license. See [credits](../../CREDITS.md) for original links, modifications and reuse terms.

[Try the two-camera solve with wheel measurements alone](wheels-only.yaml) · [Instructions and expected results](../../docs/your-car.md) · [Full frames and 50% overlays](https://github.com/JuanQuenga/chrysler-300c-srt8/blob/main/docs/gallery/README.md)
