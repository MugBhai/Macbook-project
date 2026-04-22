# MacBook GLACE-3D Dataset Preparation Plan

## Summary

Build **v1 as open-laptop-only localization** using the existing assets:

- Raw photos: `/home/user/Documents/mac_prsh/` with `168` images on disk
- CAD model: `/home/user/Downloads/macbook_air_m4/scene.gltf`
- Data-prep repo: `~/3d-localization`
- Training repo: `~/glace-3d`
- Envs already present: `prashsynenv`, `prashglace3d`

The first executable step will create safe dataset folders and run an **auto-filter first pass**. Nothing will be deleted. The original raw images remain untouched.

## Key Decisions

- Use **open-laptop images only** for v1.
- Exclude closed-lid, bottom/underside, dark-room, blurry, reflection-heavy, and people/feet-heavy images from v1 training.
- Use **auto filtering** first, but require a quick human review before COLMAP because blur/brightness heuristics cannot perfectly detect “open MacBook” vs “bad view.”
- Do **3d-localization first**, then GLACE-3D.
- Use overlays before GLACE training. If overlays are wrong, stop and fix CAD/SfM alignment.

## Implementation Steps

1. Create a safe sorting workspace under `/home/user/Documents/macbook_project`:

   - `00_raw_all/`
   - `01_auto_keep_candidates/`
   - `02_auto_holdout_candidates/`
   - `03_auto_reject_candidates/`
   - `04_review_contact_sheets/`
   - `05_final_keep_open_v1/`
   - `06_notes/`

2. Copy all raw images from `/home/user/Documents/mac_prsh/` into `00_raw_all/` using copy-only behavior.

3. Run an auto-triage script that computes:

   - blur score using Laplacian variance
   - brightness score
   - image resolution
   - file validity
   - extreme dark/bright detection
   - probable bad candidates based on blur or exposure

   The script will copy images into candidate folders, not move or delete them.

4. Generate contact sheets for review:

   - keep candidates
   - holdout candidates
   - reject candidates

   The user will visually confirm which images belong in `05_final_keep_open_v1/`.

5. Prepare repo-ready folders only after the clean open-laptop set is finalized:

   - `/home/user/Documents/data/models/MacBook/Reference/dense/images/`
   - `/home/user/Documents/data/evaluation/MacBook A/inputs/query/images/`
   - `/home/user/Documents/data/models/MacBook/A/`
   - `/home/user/Documents/data/evaluation/MacBook A/ground truth/`
   - `/home/user/Documents/data/GLACE/macbook_A_real/`
   - `/home/user/Documents/data/GLACE/macbook_A_synth/`

6. Import the CAD model from `scene.gltf` into Blender, link textures, set units to centimeters, ensure object name `Model`, ensure `Camera` and `Light` exist, and save:

   `/home/user/Documents/data/models/MacBook/A/MacBook A.blend`

7. Run COLMAP on only `05_final_keep_open_v1/`.

   Quality gates:

   - at least 50% of clean images should register
   - reconstruction should focus on the MacBook and board, not mostly room/floor
   - sparse point cloud should not be dominated by reflections

8. Export COLMAP reconstruction to NVM for the existing conversion pipeline.

9. Create CAD-to-SfM alignment:

   - produce `T_sfm_cad.txt`
   - save it to `/home/user/Documents/data/evaluation/MacBook A/ground truth/`
   - verify using overlays before continuing

10. Render ground-truth CAD views from real camera poses and create overlays.

11. Convert the verified real data to GLACE format in one clean pass with:

   - `scene_coordinates=True`
   - `depth_maps=True`
   - `to_mm=True`
   - `nn_subsampling=8`
   - about 20 held-out test images if enough clean images remain

12. In `~/glace-3d`, extract features and train the first baseline using:

   - `--mode 1`
   - `--sparse 1`

13. Evaluate the baseline before trying transfer learning.

## Test Plan

- Verify raw image count copied from `/home/user/Documents/mac_prsh/`.
- Verify sorted folder counts after auto-filtering.
- Verify contact sheets open correctly.
- Verify final clean set count before COLMAP.
- Verify COLMAP registered image count and sparse reconstruction quality.
- Verify CAD/SfM alignment visually with overlays.
- Verify GLACE folders have matching file counts in `rgb`, `poses`, `calibration`, `depth`, and `init`.
- Verify `.dat` init files load with `torch.load`.
- Verify init coordinate ranges overlap pose translation ranges.
- Train and evaluate the real-only baseline before any transfer learning.

## Assumptions

- v1 is **open MacBook only**.
- Raw image count is `168` because that is what exists on disk.
- Existing repos and envs will be reused, not recloned.
- Auto filtering is only a first pass; final keep set still needs visual confirmation.
- Original Notre Dame/Reichstag datasets and trained models must not be touched.
