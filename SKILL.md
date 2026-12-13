---
name: autometrology
description: Calibrate real photographs of a car or rigid product, guide 3D modeling in millimeters, and audit exported geometry with silhouettes, dimensions, reflections and specular normals. Use for photo-based reconstruction and multi-view model QA.
---

# Autometrology

Work in a project directory containing the original images and a versioned measurement file. Keep source images private unless redistribution is authorized. Use an installed `autometrology` CLI or install from `git+https://github.com/JuanQuenga/autometrology.git`. Run `autometrology init vehicle.yaml` in a fresh directory for the schema. Replace the synthetic values. Check each command with `--help`.

## Establish evidence

Prefer one continuous walkaround of one physical specimen. It preserves trim, load, suspension, wheels and panel alignment across views. Record model year, variant, source, crop history, axle and tire measurements, including uncertainty. Detached OEM parts reveal hidden returns, clips and profile sections. Confirm variant and scale before borrowing them. Generated references can invent seams or change proportions between angles. Exclude them from metric fits.

Keep separate galleries for shoots with different steering or optics. Check that a lift has not changed suspension or tire deflection. Register rigid body points across shoots and exclude anchors that moved. Reserve several views or marks for independent validation. For a product without wheels, use known 3D controls and omit wheelbase.

## Solve cameras first

1. Use `autometrology board overview.png *.jpg` then `autometrology board pick.png shot.jpg --box 200 300 400 500 --zoom 8 --step 10`. Check EXIF orientation and exact dimensions. Read coordinates from original-pixel grid labels. For a coordinate u inside the magnified image below the caption, source x = left + (u + 0.5) / zoom − 0.5. Use the same rule vertically. Repeat picks with shifted crops. Record the spread. Magnification cannot recover missing detail.
2. Use mm, X rearward from the front axle, Y toward vehicle right, Z upward from ground. Use `hub_heights` in mm for loaded tires when half the nominal diameter is wrong. Mark the same physical corners in several images. Avoid reflections, visible silhouette tangencies, occluded centers and bounding-box centers of foreshortened wheels. Sample the same circular rim edge around its arc, accounting for wheel face offset. Supply known radius. Omit theta for unindexed samples.
3. Seed eye, target and focal length plausibly. Solve `autometrology calibrate vehicle.yaml solved.json`. Start with pose only. Unlock aspect, crop, radial coefficients or shared free landmarks only with well-distributed evidence. Fit steering per gallery with oblique front rim observations. Lock weak variables when degenerate. Review per-view RMS and project landmarks with `autometrology.optics.camera(view["camera"]).project(xyz)`. Keep separate `holdout` points out of `marks`. Run `autometrology overlay solved.json walk/side overlay.png` for each real view, and inspect `holdout_px` and fit residuals separately. A radial trend suggests lens error. A single bad point suggests mistaken identity. Recheck the annotations before moving geometry.
4. Freeze accepted calibration by version. If calibration changes, rerun every derived measurement.

## Build around shared curves

Use `autometrology triangulate solved.json points.json` on repeated named tracks. Check baseline and reprojections. Reject moving highlights, nearly parallel rays and wrong matches. Align depth with multiple visible surface anchors distributed in depth. Suppress sky, glass, reflections, background, uncertain boundaries and inconsistent views. Use the resulting cloud for broad crown, taper and section placement. Preserve uncertainty in hidden surfaces.

Trace seams as ordered 2D curves in several calibrated views. Triangulate homologous junctions first. Fit a smooth 3D boundary by minimizing projected distance to each corresponding trace, checking occlusion and withheld views. A silhouette is a view-dependent tangent constraint. Share one master curve between adjacent panels, then introduce measured gaps, thickness and edge radii. Work from stance and main volumes through openings, glass, panels, wheels and details. Use polar plates at the correct plane depth to measure repeated features. Check counts, phase and radius across views.

## Challenge every assembly

- Inspect the brightened and tinted mask audit side by side with the raw image. Separate contact shadows from rubber. Check mirrors, background through openings and sky reflected in glass. Correct labels independently of model predictions. Document ambiguous pixels.
- Run `rayqa` on exterior and interior separately with closed glazing represented as a blocking surface. Inspect missing expected coverage, uncovered interior and nearer interior hits. Exclude intentional openings. A high global IoU can hide a thin roof error or a wrong nose. Review signed error, absolute distance and sample counts per zone. Opposite signs cancel in a mean. Recheck the actual overlay.
- Match sun and environment from independent evidence, including shadows and straight reflected lines. Place simple bounce walls and a roof edge with measured orientation. Keep the rig fixed across views. Compare calibrated Cycles renders to photos using `compare`. For isolated direct glints use the world direction toward the light and `highlights` on exported shading normals. Ignore broad reflections or clipped blooms as point constraints.
- Sweep a narrow white card through a black studio, then inspect zebra flow. Discontinuities can come from split normals, topology, roughness or the environment. Check these before sculpting. Require consistent evidence across cameras and lighting before introducing a dent. Keep specimen damage separate from nominal design.
- Check the export frame. Set `mesh_frame.units`, `up`, `yaw_deg` and `translate_mm` to bring scene instances into the measurement frame. Run `verify` with aligned tire meshes or disjoint `measurement.wheels` selectors. Distinguish body width from mirror width with explicit `measurement.width_exclude` patterns. Use `rayqa --backend embree` for dense models and report both raw coverage and `exterior` (filled outlines) for a traced mask. Regress every accepted camera after each assembly change. Save the calibration version, zone metrics, normal errors, dimension deltas, representative overlays and unresolved areas. Revert changes that improve one view by breaking others. Report measured limits separately from inferred or unobserved detail. Deliver a local `viewer` HTML for inspection.
