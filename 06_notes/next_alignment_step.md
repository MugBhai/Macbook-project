# Next Step: CAD to SfM Alignment

COLMAP reconstruction succeeded for the MacBook v1 dataset.

## Files Ready

- Clean Blender CAD:
  `/home/user/Documents/data/models/MacBook/A/MacBook A.blend`

- CAD mesh exported for alignment:
  `/home/user/Documents/data/models/MacBook/A/macbook_cad_model.ply`

- COLMAP sparse model:
  `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0/`

- COLMAP sparse point cloud exported for alignment:
  `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/macbook_sfm_sparse.ply`

- NVM reconstruction for later GLACE conversion:
  `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/reconstruction.nvm`

## Reconstruction Quality

- Images: 119
- Registered images: 119
- Sparse 3D points: 27,835
- Observations: 140,501
- Mean track length: 5.05
- Mean reprojection error: 1.01 px

This is strong enough to proceed to CAD-to-SfM alignment.

## Why Alignment Is Required

COLMAP reconstructed the real photos in its own arbitrary SfM coordinate frame.
The MacBook CAD model is in Blender/CAD coordinates.

GLACE needs both to agree. The alignment matrix `T_sfm_cad.txt` is the bridge.
If this matrix is wrong, the later GLACE dataset will be broken even if training runs.

## Output Needed

Create:

`/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt`

It must be a 4x4 matrix that transforms CAD coordinates into the SfM frame.

## Recommended Alignment Tool

Use CloudCompare if available:

1. Open `macbook_sfm_sparse.ply`.
2. Open `macbook_cad_model.ply`.
3. Manually align the CAD mesh roughly to the SfM point cloud.
4. Use point-pair picking on obvious MacBook landmarks.
5. Refine with ICP.
6. Save the transformation matrix as `T_sfm_cad.txt`.

CloudCompare was not found on this machine during the automated check.
