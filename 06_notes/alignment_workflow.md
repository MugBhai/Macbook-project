# MacBook CAD to SfM Alignment Workflow

Goal: create `T_sfm_cad.txt`, the 4x4 transform that places the CAD model in
the COLMAP/SfM coordinate frame.

This matrix is the bridge between the real photos and the CAD model. If this is
wrong, the later GLACE dataset will be wrong too.

## Files

- CAD blend: `/home/user/Documents/data/models/MacBook/A/MacBook A.blend`
- SfM model: `/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0`
- Alignment scene: `/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend`
- Final matrix: `/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt`

## Step 1: Create Alignment Scene

Run from `/home/user/Documents/macbook_project`:

```bash
blender --background --python scripts/create_macbook_alignment_scene.py
```

This creates a Blender file with:

- `CAD_TO_ALIGN`: the MacBook CAD model. This is the only object you should move.
- `SFM_POINTS_CORE`: green COLMAP sparse points. Keep fixed.
- `SFM_CAMERAS`: yellow COLMAP camera centers. Keep fixed.

## Step 2: Manually Align in Blender

Open:

```bash
blender "/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend"
```

In Blender:

1. Select `CAD_TO_ALIGN`.
2. Use move, rotate, and scale to place the CAD MacBook on top of the green SfM point cloud.
3. Do not move `SFM_POINTS_CORE` or `SFM_CAMERAS`.
4. Use top, front, right, and perspective views.
5. Save the file.

Useful Blender shortcuts:

- `G`: move
- `R`: rotate
- `S`: scale
- `N`: open transform panel for exact numeric edits
- Numpad `1`, `3`, `7`: front, side, top views
- Numpad `5`: orthographic/perspective toggle

## Step 3: Export T_sfm_cad.txt

After saving the aligned scene:

```bash
blender --background "/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend" \
  --python scripts/export_macbook_alignment_matrix.py
```

This writes:

```text
/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt
```

## Step 4: Verify With Overlays

Do not continue to GLACE conversion until GT renders/overlays look roughly
aligned with the real photos. Alignment quality matters more than training
tricks at this stage.
