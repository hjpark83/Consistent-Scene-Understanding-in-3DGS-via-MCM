# Consistent Scene Understanding in 3D Gaussian Splatting via Multi-Cue Mask Refinement (ICPR 2026)

> **Hyunjoon Park**, and Donghyeon Cho

### [Project Page](https://hjpark83.github.io/consisGS.github.io/) | [arXiv](https://arxiv.org/abs/2607.01708) | [Paper](https://link.springer.com/chapter/10.1007/978-3-032-31441-3_41#citeas) | [HuggingFace Demo](https://huggingface.co/spaces/HJo0on0803/ConsisGS_MCM)

Official repository for our ICPR 2026 paper on Consistent Scene Understanding in reconstructed 3D space using Gaussian Splatting and 2D Segmentation Model.

### :triangular_flag_on_post: Updates
<<<<<<< HEAD
* ``2026/12/28``  Our work was presented as a poster at the RCV workshop, Hanyang University.
* ``2026/12/21``  Code update: filling of pixels no SAM mask covers before MCM (`mcm.fill_unassigned`, `script/refill_masks.py`), constant-speed camera paths for videos (`--deg_per_frame`), lower RAM when saving large Gaussian models.
* ``2026/12/19``  Code update: cross-view consistent 3D object IDs (3D consensus), part → object levels, per-view object masks and novel-view consistency videos. Benchmark results (LERF, Mip-NeRF 360, Tanks & Temples) on the project page.
=======
* ``2026/12/28``  Our work was presented as a poster at the RCV workshop, Hanyang University.
>>>>>>> 60e6bc00eb45b1dd0b755fd1b0288fede5c7a19e
* ``2026/08/19``  Our work was presented as a poster at ICPR, Lyon, France.
* ``2026/04/01``  🎉Paper accepted to ICPR 2026 (International Conference on Pattern Recognition)🎉
* ``2026/05/14``  We released the [Environment Setting Notes](./docs/env_setting.md).
* ``2026/07/29``  Update [README.md](./README.md) which includes commands to run the pipeline.
* ``2026/07/29``  Upload full pipeline code.

## Pipeline
<img width="1140" height="583" alt="Image" src="https://github.com/user-attachments/assets/60f62584-db15-4c0a-b9e3-73a22071aefa" />

## ⚙️ Env Setting

You can refer to the [env_setting.md](./docs/env_setting.md) file to build environment for our work. 

## 🚀 Process

```bash
SCENE=figurines
DATA_DIR=data/lerf/${SCENE}          # COLMAP scene: images/ + sparse/0
OUTPUT_DIR=output/lerf/${SCENE}
CONFIG=config/pipeline/base.yaml     # or a scene config, e.g. config/gaussian_dataset/lerf/figurines.json
GPU=0
```

### Full pipeline

```bash
GPU_ID=${GPU} bash script/run_full_pipeline.sh --config ${CONFIG} ${SCENE} ${DATA_DIR} ${OUTPUT_DIR}
```

| Step | Script | Output (in `${OUTPUT_DIR}`) |
|---|---|---|
| 1. Depth maps | `script/precompute_depth_maps.py` | `cache/depth_maps/${SCENE}` |
| 2. MCM mask refinement (SAM + DINOv2 + depth + edges) | `script/run_feature_field_segmentation.py` | `feature_field/<view>.npz` |
| 3. 3DGS + feature field | `train.py` | `depth_aware/point_cloud/iteration_30000` |
| 4. Cross-view consistent 3D IDs (3D consensus of all views' masks) | `script/assign_consensus_ids.py` | `depth_aware/consensus/mask_ids.npy` |
| 5. Object level (multi-granularity SAM masks, parts → objects) | `script/sam_hierarchy.py`, `script/object_level_ids.py` | `depth_aware/consensus/{part,object}_ids.npy` |
| 6. Per-view object masks, viewer models, video | `script/write_object_masks.py`, `script/export_object_viewer_model.py`, `script/make_consistency_video.py` | `object_masks/`, `object_viewer/`, `consistency.mp4` |

Finished stages are reused when the pipeline is run again; set `FORCE_FEATURE_FIELD=1` or `FORCE_TRAIN=1` to rebuild them.

<details>
<summary>Individual commands</summary>
<div markdown="1">

```bash
MODEL_DIR=${OUTPUT_DIR}/depth_aware
FF_DIR=${OUTPUT_DIR}/feature_field
IDS=${MODEL_DIR}/consensus
export CUDA_VISIBLE_DEVICES=${GPU}

# 1-2. Depth maps and MCM-refined masks
python script/precompute_depth_maps.py --image-dir ${DATA_DIR}/images --output-dir cache/depth_maps/${SCENE}
python script/run_feature_field_segmentation.py --image-dir ${DATA_DIR}/images --output-dir ${FF_DIR} \
    --sam-checkpoint sam_vit_h_4b8939.pth --dino-cache-dir cache/dino_features/${SCENE} --depth-cache-dir cache/depth_maps/${SCENE}

# 3. 3DGS with the feature field
python train.py -s ${DATA_DIR} -m ${MODEL_DIR} --iterations 30000 --feature_field_dir ${FF_DIR} --config_file ${CONFIG}

# 4. 3D consensus IDs (writes mask_id into the PLY)
python script/assign_consensus_ids.py -s ${DATA_DIR} -m ${MODEL_DIR} --feature_field_dir ${FF_DIR} --overwrite_point_cloud

# 5. Part / object levels
python script/sam_hierarchy.py -s ${DATA_DIR} --views_from ${IDS}/view_labels.json --out_dir ${OUTPUT_DIR}/sam_hierarchy \
    --checkpoint sam_vit_h_4b8939.pth --device cuda
python script/object_level_ids.py -s ${DATA_DIR} -m ${MODEL_DIR} --hierarchy_dir ${OUTPUT_DIR}/sam_hierarchy

# 6. Per-view object masks (+ capture-order video), viewer models, novel-view consistency video
python script/write_object_masks.py -s ${DATA_DIR} -m ${MODEL_DIR} --feature_field_dir ${FF_DIR} \
    --mask_ids_npy ${IDS}/part_ids.npy --coarse_ids_npy ${IDS}/object_ids.npy --labels_npy ${IDS}/view_labels.npy \
    --fuse --complete --out_dir ${OUTPUT_DIR}/object_masks --video ${OUTPUT_DIR}/object_masks/views.mp4
python script/export_object_viewer_model.py -s ${DATA_DIR} -m ${MODEL_DIR} --feature_field_dir ${FF_DIR} \
    --mask_ids_npy ${IDS}/object_ids.npy --labels_npy ${IDS}/view_labels.npy --output_root ${OUTPUT_DIR}/object_viewer
python script/make_consistency_video.py -s ${DATA_DIR} -m ${MODEL_DIR} --feature_field_dir ${FF_DIR} \
    --ids ${IDS}/object_ids.npy --labels ${IDS}/view_labels.npy --path arc --out ${OUTPUT_DIR}/consistency.mp4
```

`--path`: `orbit` for 360° captures (Mip-NeRF 360, Tanks & Temples), `arc` for hand-held object-centric captures (LERF), `interp` to follow the training cameras. `--deg_per_frame 0.6` moves the camera at a constant 0.6° per frame (a full orbit in 20 s at 30 fps) and sets the frame count from the path length.

</div>
</details>

### Filling pixels no SAM mask covers

MCM only merges SAM's masks, so pixels outside every mask stay unassigned (walls, floors, objects SAM's automatic
generator dropped). With `mcm.fill_unassigned: true` (or `MCM_FILL_UNASSIGNED=1`) small gaps join the nearest mask,
larger uncovered regions are split with SAM point prompts, and each piece joins one adjacent, larger region if
S(i, j) > τ or stays an object of its own. Existing results can be refilled without re-running SAM:

```bash
MCM_FILL_UNASSIGNED=1 python script/refill_masks.py --feature_field_dir ${FF_DIR} --image_dir ${DATA_DIR}/images \
    --dino_cache_dir cache/dino_features/${SCENE} --out_dir ${OUTPUT_DIR}/feature_field_fill
```

### Editing and evaluation

```bash
# Remove (or --mode isolate) objects by 3D ID and render every view
python script/edit_objects.py -s ${DATA_DIR} -m ${MODEL_DIR} --ids ${IDS}/object_ids.npy --mode remove --objects 12 40

# 2D MCM masks vs. GT masks (mIoU, boundary IoU)
python script/eval_2d_masks.py --feature-field-dir ${FF_DIR} --gt-mask-dir ${DATA_DIR}/test_mask

# Rendered 3D ID field vs. GT masks (LERF-Mask style <gt_mask_dir>/<k>/<object>.png)
python script/eval_3d_ids.py -s ${DATA_DIR} -m ${MODEL_DIR} --iteration 30000 --gt_mask_dir ${DATA_DIR}/test_mask
```

### Tests

```bash
for t in tests/test_*.py; do python $t; done   # CPU only
```

## 📚 Citation

```bibtex
@inproceedings{park2026consistent,
        title={Consistent Scene Understanding in 3D Gaussian Splatting via Multi-Cue Mask Refinement},
        author={Park, Hyunjoon and Cho, Donghyeon},
        booktitle={International Conference on Pattern Recognition (ICPR)},
        year={2026},
        url={https://hjpark83.github.io/consisGS.github.io/}
      }
```

## Acknowledgement
This codebase builds on [GaussianGrouping](https://github.com/lkeab/gaussian-grouping), [SAM](https://github.com/facebookresearch/segment-anything), [DINOv2](https://github.com/facebookresearch/dinov2), [DepthAnythingv2](https://github.com/DepthAnything/Depth-Anything-V2).

We thanks for authors for releasing their codes.

## LICENSE
This repository is released under the MIT License ([LICENSE](https://github.com/hjpark83/Consistent-Scene-Understanding-in-3DGS-via-MCM/blob/main/LICENSE)).

