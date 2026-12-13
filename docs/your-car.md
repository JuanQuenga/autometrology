# Start with an empty scene

[Overview](../README.md) · [Command and file reference](reference.md) · [Worked Chrysler study](../examples/srt8/README.md)

You can start before you have a mesh. Solve two cameras from a known wheelbase and matching wheel edges, then reconstruct a few corners. Leave paint, chrome and lighting alone until the corners agree across views.

## 1. Pick one specimen and establish scale

Walk around one parked car with its wheels stationary. Include both profiles, head-on and rear, and the four diagonals. Step back for the long views. Keep the original frames. Take close-ups of the door returns, lights, rim, tire markings and panel junctions. Put photos from a different car, lens setup or steering position in another gallery.

Measure wheelbase, front and rear track, and loaded hub heights above the pavement. A tape measurement of the outer wheel lip helps more than a nominal rim size. The 20-inch mark refers to the bead seat. Determine the signed distance of the measured lip plane from the wheel center. Record how each measurement was obtained. If possible, physically measure a roof or beltline point to constrain height.

Use **X rearward from the front axle, Y right of the centerline, Z up from the ground** in millimeters. For a left-hand-drive car, the driver's side has negative Y. A positive rim offset moves the sampled circle toward the car's right along its axle. The right wheel's outboard edge uses a positive offset and the left wheel's a negative offset.

## 2. Mark a wheel before a panel

From the checkout, with the [CLI installed](../README.md#run-the-example), run the exercise on the supplied oblique and profile views.

```sh
mkdir -p work
autometrology board work/picks.png examples/srt8/profile.jpg --box 210 550 480 820 --zoom 4 --step 20
autometrology calibrate examples/srt8/wheels-only.yaml work/start.json
autometrology overlay work/start.json deck/oblique work/start.png
autometrology triangulate work/start.json work/start-points.json --tolerance 6
```

![A measured rim and a rectangular image of its face](images/wheel.jpg)

[The starter](../examples/srt8/wheels-only.yaml) contains 48 flange picks, approximate camera guesses, axle geometry and repeated detail clicks. There are **no known body landmarks in its solve**. The two focal lengths are fixed. The repeated clicks enter only the separate triangulation step. The starting camera estimates were rounded from an earlier study, so this demonstrates refinement from a reasonable seed.

On this example the cameras project the rims to within about 0.9 and 0.7 pixels RMS. The badge lands about 586 mm behind the axle. The estimated height of the oblique camera is only 818 mm. With controls across the body, it moves up by about half a meter. A near-perfect wheel fit still leaves the top of the car uncertain.

To start your car, copy the starter and replace its dimensions, both loaded heights, paths, image sizes, initial poses, rim samples, plane offsets and tracks. Drop the sample's `length`, `width` or `height` if unknown. For a fully synthetic template use `autometrology init my-car.yaml`. Image paths resolve from the directory where you run the CLI.

* Pick **the same edge** on each wheel, with points spread around its arc. Avoid letters, the tire shoulder and shiny highlights. Leave `theta` blank by omitting that key. Include a profile and an oblique view with both wheels visible.
* Enter the original pixel coordinates printed on the board. The top-left pixel center is (0, 0). For a zoomed image subtract the 24 px caption, then map each coordinate via `origin + (zoomed + 0.5) / zoom - 0.5`.
* Estimate the lens in pixels. For an uncropped rectilinear shot, a starting estimate is image width in pixels times physical focal length divided by sensor width in the same units. With a center crop, account for the width retained. Seed `eye` from camera distance and height, and `target` from the point in the center of the frame.
* A first distance guess for a nearly side-on photograph is focal length in pixels times wheelbase in mm divided by the projected distance between axles in pixels. The estimate worsens as the side turns away from you.

## 3. Stabilize the body

Name a precise physical corner the same way across two or more well-separated cameras. Examples include the rear edge of a headlamp, the top of a windshield seal or the point where a bumper seam meets a lamp. Put repeated pixel coordinates in `tracks`. Triangulate and inspect the 3D results. A null result means the observations could not support a point under the current tolerance and baseline.

Promote confirmed positions to `landmarks` and their 2D observations to `marks`. Use `free` for uncertain shared positions, keeping measured anchors fixed. Spread observations around the car in all three axes. Use `mirrors` only for truly symmetric points. A fuel door, a badge and the mirror angles can differ from side to side.

Reserve other clicks in `holdout`, and ideally reserve entire photographs. Do not turn these checks into controls after seeing a large residual. First verify whether the trim is different. Use `fit: [eye, rot]` initially. Unlock focal length or distortion only when independent evidence constrains them. If the optimizer reports a degenerate fit, lock one weak parameter and improve the camera spread.

## 4. Build along shared boundaries

![From a silhouette intersection to patterned panels and final geometry](images/rounds.jpg)

1. Place wheel discs, axles, ground and overall limits in your editor. Model one side where appropriate. Check the profile, front and rear before detailing.
2. Draw the beltline, roof and shoulder as shared 3D curves. Give adjacent panels the **same edge samples**. Continue the upper crease into the lamp corner and the lower bumper joint into its base.
3. Add sections across the hood, door and arch. Inspect the change in panel width from shoulder to middle to sill. Long white strips reflected in dark paint reveal flat spots, ripples and unintended curvature.
4. If you have a depth estimator, use [depth registration](reference.md#measure-and-inspect) to place broad sections. Reflections, transparent glass and small chrome trims can produce convincing but false depth. Use multiple views to confirm the direction of a crease.
5. Cut gaps and lamp openings, then model the thickness of returns, glass, rims and lamp optics. Keep part names stable so the same dimension rules keep working.

For a concrete implementation, read the [Chrysler body functions](https://github.com/JuanQuenga/chrysler-300c-srt8/blob/main/atelier/real/sides.py). The values, tire pose and surface shapes are specific to that vehicle.

## 5. Try to disprove the fit

Save every calibration and mesh revision. Test the scale and handedness with `verify`. With a GLB, specify `mesh_frame` before comparing. Use `rayqa`, then `masks --ref … --pred … --diff …` to separate boundary errors from shading. Repeat the same set of cameras after every major change. Inspect the nearest trim separately from the whole silhouette.

A good report includes the photo identifiers, method of scale measurement, manual uncertainties, held-out residuals, the best and worst views, and a list of inferred surfaces. Include the source licenses and credit the toolkit and any photographers. Obtain permission before publishing someone else's images or viewer pages that embed them.

[See a complete run with errors left visible →](../examples/srt8/README.md)
