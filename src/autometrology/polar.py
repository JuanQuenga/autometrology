import numpy as np
from scipy.ndimage import map_coordinates

from .calibrate import rim


def sample(image, uv):
    a = np.asarray(image)
    return np.stack(
        [
            map_coordinates(c, np.moveaxis(uv[..., ::-1], -1, 0), order=1)
            for c in np.moveaxis(a, -1, 0)
        ],
        axis=-1,
    )


def unwrap(im, camera, center, radius, steer=0, rows=512, cols=1440, offset=0):
    if np.asarray(im).shape[1::-1] != tuple(camera.size):
        raise ValueError("Photo size differs from camera")
    r, t = np.mgrid[:rows, :cols]
    xyz = rim(
        center, (radius * r / (rows - 1))[..., None], 360 * t / cols, steer, offset
    )
    return sample(im, camera.project(xyz))
