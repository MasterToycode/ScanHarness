"""M1-A: single-frame RGB-D point cloud reconstruction.

This package is split into a pure-NumPy geometry core and an optional Isaac Sim
layer:

* :mod:`rgbd_recon.types`      -- shared data containers (no simulator imports)
* :mod:`rgbd_recon.transforms` -- explicit frame-to-frame transforms (no simulator imports)
* :mod:`rgbd_recon.geometry`   -- depth validity, unprojection, colour mapping (no simulator imports)
* :mod:`rgbd_recon.io`         -- run directory, images, JSON and binary PLY output
* :mod:`rgbd_recon.evaluation` -- offline ground-truth checks (never used for reconstruction)
* :mod:`rgbd_recon.visualize`  -- Open3D viewer / statistics
* :mod:`rgbd_recon.sim`        -- Isaac Sim 6.2 scene, camera and capture loop
"""

__version__ = "0.1.0"

from .types import CameraIntrinsics, PointCloud, RGBDFrame

__all__ = ["CameraIntrinsics", "PointCloud", "RGBDFrame", "__version__"]
