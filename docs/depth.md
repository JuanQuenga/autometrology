# Can one depth map recover the door?

[Field guide](your-car.md) · [Five-camera study](../examples/srt8/README.md) · [Python example](../examples/srt8/depth_check.py) · [Section data](../examples/srt8/depth-section.csv)

Look at the narrow projection in the cyan curve near a height of 600 mm. It is the side molding. The estimate from one photograph smooths right over it. The wider curve in the door also loses some of its depth.

![Depth Pro, ray depth from the public GLB, a signed difference map and two vertical door profiles](images/profile-depth.png)

The photograph shows a **silver LX**. The mesh represents **a red 2010**. The same model was used to establish the coordinates of the camera controls. This exercise checks whether the registered depth field preserves the panel shape. Neither input supplies ground truth for the other.

## Read the figure

- **Top left** shows the relative inverse-depth estimate registered to the solved camera and clipped to the hand-drawn profile. **Top right** shows the first surface hit by each camera ray through the released GLB. The two panels share a 7.55–8.25 m color scale for camera-axis depth.
- **Lower left** shows estimate minus mesh. Turquoise indicates that the estimate is closer to the camera. Orange indicates that it is farther away. Color saturates at ±120 mm. Statistics use all finite interior differences without clipping.
- **Lower right** follows the white line at pixel column 823. Each point is unprojected through the camera. The curve plots lateral distance from the centerline against height above the ground. A vertical line in a perspective image samples slightly different longitudinal positions as it crosses the panel.

Between heights of 662 and 270 mm, the registered estimate moves **19.1 mm inward** and the traced surface moves **53.4 mm inward**. The separate [fixed-X section](https://github.com/JuanQuenga/chrysler-300c-srt8/blob/main/docs/validation/door-section.csv) samples the authored skin at 2220 mm from the nose and gives 50.8 mm. The image transect is a different cut and also includes the bright molding.

The [statistics](../examples/srt8/depth-stats.json) cover 350,842 pixels. The median absolute disagreement is 38.3 mm. The 90th percentile is 97.8 mm. Differences in camera fit, steering, tires, trim, estimated depth and geometry all contribute. These numbers cannot establish a manufacturing tolerance.

## Reproduce it

Use Python 3.11 in a virtual environment. Start at the autometrology checkout root. Download the car's [SRT8.glb](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.2.0/SRT8.glb) as `work/SRT8.glb`. Obtain the [Depth Pro checkpoint](https://huggingface.co/apple/DepthPro-hf) under its own terms. The local directory needs `config.json`, `preprocessor_config.json` and `model.safetensors`. The example reads local files only. No weights are distributed here.

```sh
python -m pip install -e '.[depth,ray]' 'transformers==4.56.2'
autometrology rayqa examples/srt8/calibrated.json work/SRT8.glb work/qa --backend embree --view deck/profile
python examples/srt8/depth_check.py --mesh-depth work/qa/deck/profile.npy --checkpoint /path/to/DepthPro-hf
```

Find `profile-depth.png`, `stats.json`, `section.csv` and the cached canonical inverse-depth field under `work/depth-check/`. On later runs replace `--checkpoint /path/to/DepthPro-hf` with `--field work/depth-check/profile-inverse.npy`. The cached route uses only the core package once the ray trace exists. This run used Transformers 4.56.2 and CPU PyTorch 2.7.1. Hardware and dependency versions can change the last digits.

## Adapt the method

1. Fit the cameras using physical features. Supply a hand-corrected silhouette and hold back validation points. The public case uses the stored profile fit and 22 registration controls. Its controls span about 880 mm along the optical axis.
2. Generate a depth field on exactly the same oriented pixel grid. Check whether your method returns depth or inverse depth. Apply `depth.align` with the correct convention and visible controls distributed across distance. This example uses the robust affine fit in inverse camera depth.
3. Trace the mesh with `rayqa`. Intersect the photo mask with valid positive mesh and estimated depths. Remove a nine-pixel border for this 1440 × 960 case to limit mixed foreground and background pixels.
4. Verify residual sign and units. Choose a section crossing the feature you care about. Adapt the view ID, crop, distance range, column, sample rows and chart bounds in [the script](../examples/srt8/depth_check.py). On an oblique view, compare points in vehicle coordinates instead of copying a change in optical depth directly onto the side of the vehicle.
5. Check the same feature from other angles, including the reflected environment. Treat occluded surfaces, clear lenses, glossy glass and narrow returns as uncertain. A large contiguous mismatch deserves another look at the camera and registration before you change the mesh.

Photograph by [OWS Photography](../CREDITS.md#silver-srt8-photographs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized, masked, processed into a depth estimate, aligned, color-mapped and annotated. Model and diagram by Juan Quenga under the same license. The [original model card](https://huggingface.co/apple/DepthPro-hf) describes the optional estimator.
