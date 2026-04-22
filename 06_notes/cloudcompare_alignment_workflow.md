# CloudCompare Alignment Workflow

This is the cleanest way to do the MacBook CAD-to-SfM registration with a
standard point-cloud tool instead of the custom Blender alignment scene.

## What We Are Aligning

We want to align:

1. **SfM / COLMAP sparse cloud**
   - Source: `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/macbook_sfm_sparse.ply`

2. **CAD model**
   - Source mesh export: `/home/user/Documents/data/models/MacBook/A/macbook_cad_model.ply`

The output we want is a registration matrix that maps the COLMAP/SfM frame to
the CAD frame, i.e. the matrix we eventually save as:

- `/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt`

## Launch CloudCompare

We downloaded and unpacked a local CloudCompare copy under `/tmp` so we did not
need root install privileges.

Launch it with:

```bash
bash /home/user/Documents/macbook_project/scripts/launch_cloudcompare_local.sh
```

## Files To Open

In CloudCompare, open these two files:

- `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/macbook_sfm_sparse.ply`
- `/home/user/Documents/data/models/MacBook/A/macbook_cad_model.ply`

## Important Setup

Before doing fine alignment:

1. Color or rename the entities so you know which is which.
2. Treat the **SfM sparse cloud** as the reference.
3. Treat the **CAD model / CAD-sampled cloud** as the one you move.

## Recommended Registration Workflow

### 1. Coarse manual placement

Use CloudCompare transform tools to get the CAD approximately onto the MacBook
region of the sparse cloud.

Goal:
- lid roughly matches the reconstructed lid region
- base roughly matches the keyboard/body region
- ignore the room cloud as much as possible

### 2. Point-pair picking

Use **Point picking / Align (point pairs picking)** to choose corresponding
landmarks on the CAD and SfM data.

Pick object-centric points like:
- front-left laptop corner
- front-right laptop corner
- rear-left hinge area
- rear-right hinge area
- top-left screen corner
- top-right screen corner
- trackpad center

Try to avoid room/floor points unless absolutely necessary.

### 3. Apply the point-pair transform

CloudCompare will estimate an initial transform.

This is the important coarse registration.

### 4. Optional ICP refinement

If the coarse alignment is already good, run ICP carefully.

Recommendations:
- use CAD as the aligned entity
- use SfM sparse cloud as the reference
- keep scale adjustment enabled only if the scale is visibly still wrong
- if ICP starts drifting toward room/floor clutter, stop and keep the
  point-pair result instead

For this MacBook scene, ICP can help a little, but it can also get confused by:
- sparse points
- room clutter
- CAD / real geometry mismatch

So trust visual object fit more than blindly trusting ICP.

## How To Export The Matrix

Once the fit looks good:

1. Use the transformation matrix / registration export from CloudCompare.
2. Save the 4x4 matrix to a text file.

Important:
- confirm which direction the matrix represents
- the repo expects the **SfM-to-CAD registration**

If CloudCompare gives you a CAD-to-SfM transform instead, we will invert it
before writing the final `T_sfm_cad.txt`.

## How To Validate It

Do **not** immediately overwrite the live matrix.

Instead:

1. save the matrix somewhere under the project workspace, for example:
   - `/home/user/Documents/macbook_project/07_alignment_validation/T_sfm_cad_cloudcompare_trial.txt`
2. then run the local overlay verification flow against that candidate
3. compare object fit on several anchor images

The existing anchor verification tooling is already in place:

- `/home/user/Documents/macbook_project/scripts/prepare_macbook_local_alignment_check.py`
- `/home/user/Documents/macbook_project/scripts/run_macbook_alignment_refinement_probe.py`

## What “Good” Looks Like

A good alignment should:
- place the CAD body on the reconstructed MacBook region
- keep the lid/screen area roughly consistent across multiple views
- improve object overlays, not just room alignment

Remember:
- some residual mismatch is expected because the CAD is not a perfect twin of
  the real MacBook
- hinge angle and proportions can still make overlays look a bit off

## Current Project Context

The current live baseline model already works well for normal/day images, so do
not overwrite the live matrix until the CloudCompare candidate clearly looks
better in overlays.

Current live matrix:
- `/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt`

Current best model:
- `/home/user/glace-3d/output/macbook_A_real_v1.pt`

## Best Practice

Use CloudCompare to get a better **geometric registration**, but still validate
with the existing overlay pipeline before promoting it into the live dataset.
