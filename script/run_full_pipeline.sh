#!/bin/bash
# ConsisGS full pipeline:
#   depth maps -> MCM masks -> 3DGS + feature field -> 3D consensus IDs -> object level -> per-view masks / viewer / video
#
#   GPU_ID=0 bash script/run_full_pipeline.sh --config config/pipeline/base.yaml <scene> [data_dir] [output_dir] [extra consensus args]
#
# Hyperparameters come from config/pipeline/base.yaml with the --config file deep-merged on top
# (script/load_pipeline_config.py). Finished stages are reused; FORCE_FEATURE_FIELD=1 / FORCE_TRAIN=1 rebuild them.
set -e
log() { echo -e "\n[ConsisGS] $*"; }

if [ "${1:-}" != "--config" ] || [ -z "${2:-}" ]; then
    echo "usage: bash script/run_full_pipeline.sh --config <config.yaml|json> <scene> [data_dir] [output_dir]"
    exit 1
fi
CONFIG=$2
shift 2
ENV_GPU_ID=${GPU_ID:-}
eval "$(python script/load_pipeline_config.py "${CONFIG}")"
GPU_ID=${ENV_GPU_ID:-${GPU_ID:-0}}

SCENE=${1:-${DATASET_NAME:?scene name required}}
DATA_DIR=${2:-${DATA_DIR:-data/${SCENE}}}
OUT=${3:-${OUTPUT_BASE:-output/${SCENE}}}
EXTRA_ARGS=("${@:4}")

IMAGE_DIR=${DATA_DIR}/images
DEPTH_DIR=cache/depth_maps/${SCENE}
DINO_DIR=cache/dino_features/${SCENE}
FF_DIR=${OUT}/feature_field
MODEL=${OUT}/depth_aware
IDS=${MODEL}/consensus
RES_ARGS=${TRAIN_RESOLUTION:+-r ${TRAIN_RESOLUTION}}

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MAX_INIT_POINTS MCM_FEATURE_WEIGHT MCM_DEPTH_WEIGHT MCM_EDGE_PENALTY MCM_DEPTH_BOUNDARY_WEIGHT \
       MCM_DEPTH_DIFF_THRESHOLD MCM_DEPTH_AFFINITY_SIGMA2 MCM_MERGE_SCORE_THRESHOLD MCM_MAX_MERGE_ITERATIONS \
       MCM_CONTAINMENT_RATIO MCM_CONTAINMENT_FEATURE
[ "${MCM_FILL_UNASSIGNED:-0}" = "1" ] && export MCM_FILL_UNASSIGNED   # only when on: keeps existing MCM stamps valid
export CUDA_VISIBLE_DEVICES=$(python script/resolve_cuda_device.py "${GPU_ID}")

[ -d "${DATA_DIR}/sparse" ] && [ -d "${IMAGE_DIR}" ] || { echo "Error: ${DATA_DIR} needs images/ and sparse/"; exit 1; }
NUM_IMAGES=$(ls "${IMAGE_DIR}" | grep -ciE '\.(jpg|jpeg|png)$' || true)
log "scene=${SCENE} images=${NUM_IMAGES} data=${DATA_DIR} output=${OUT} gpu=${CUDA_VISIBLE_DEVICES}"

# ----------------------------------------------------------------------------- 1. depth
log "1/6 Depth maps (Depth Anything V2)"
if ! ls "${DEPTH_DIR}"/*.npy > /dev/null 2>&1; then
    python script/precompute_depth_maps.py --image-dir "${IMAGE_DIR}" --output-dir "${DEPTH_DIR}" --device "${DEPTH_DEVICE:-cuda}"
fi

# ----------------------------------------------------------------------------- 2. MCM
# The masks are only valid for the MCM parameters / code that made them: a stamp records both and
# a mismatch forces a rebuild.
log "2/6 MCM mask refinement"
STAMP_FILE=${FF_DIR}/mcm_config_stamp.txt
STAMP=$(env | grep -E '^MCM_' | sort
        echo "SAM_CHECKPOINT=${SAM_CHECKPOINT}"
        echo "SEGMENTATION_TREE=$(git rev-parse HEAD:segmentation 2>/dev/null || echo unknown)" \
             "dirty=$(git status --porcelain -- segmentation utils/dino_utils.py 2>/dev/null | wc -l)")
NUM_MASKS=$(ls "${FF_DIR}"/*.npz 2>/dev/null | wc -l)
if [ "${RUN_FEATURE_FIELD:-1}" = "1" ] && { [ "${FORCE_FEATURE_FIELD:-0}" = "1" ] || [ "${NUM_MASKS}" -lt "${NUM_IMAGES}" ] \
        || { [ -f "${STAMP_FILE}" ] && [ "$(cat "${STAMP_FILE}")" != "${STAMP}" ]; }; }; then
    rm -f "${FF_DIR}"/*.npz "${STAMP_FILE}"
    python script/run_feature_field_segmentation.py --image-dir "${IMAGE_DIR}" --output-dir "${FF_DIR}" \
        --sam-checkpoint "${SAM_CHECKPOINT}" --dino-cache-dir "${DINO_DIR}" --depth-cache-dir "${DEPTH_DIR}"
    echo "${STAMP}" > "${STAMP_FILE}"
fi

# ----------------------------------------------------------------------------- 3. 3DGS
log "3/6 3DGS + feature field (${ITERATIONS} iterations)"
if [ "${FORCE_TRAIN:-0}" = "1" ] || [ ! -f "${MODEL}/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" ]; then
    RESUME=()
    LAST=$(ls "${MODEL}"/chkpnt_auto_*.pth 2>/dev/null | sed -E 's/.*_([0-9]+)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    [ "${FORCE_TRAIN:-0}" != "1" ] && [ -n "${LAST}" ] && RESUME=(--start_checkpoint "${LAST}")
    python train.py -s "${DATA_DIR}" -m "${MODEL}" --iterations "${ITERATIONS}" ${RES_ARGS} \
        --feature_field_dir "${FF_DIR}" --config_file "${CONFIG}" "${RESUME[@]}"
fi

# ----------------------------------------------------------------------------- 4. 3D IDs
log "4/6 3D consensus object IDs"
python script/assign_consensus_ids.py -s "${DATA_DIR}" -m "${MODEL}" --iteration "${ITERATIONS}" \
    --feature_field_dir "${FF_DIR}" --tau "${CONSENSUS_TAU}" \
    --zbuffer_abs_tolerance "${ZBUFFER_ABS_TOLERANCE}" --zbuffer_rel_tolerance "${ZBUFFER_REL_TOLERANCE}" \
    --overwrite_point_cloud "${EXTRA_ARGS[@]}"

# ----------------------------------------------------------------------------- 5. object level
log "5/6 Object level (multi-granularity SAM masks)"
python script/sam_hierarchy.py -s "${DATA_DIR}" --views_from "${IDS}/view_labels.json" \
    --out_dir "${OUT}/sam_hierarchy" --checkpoint "${SAM_CHECKPOINT}" --device cuda
python script/object_level_ids.py -s "${DATA_DIR}" -m "${MODEL}" --iteration "${ITERATIONS}" --hierarchy_dir "${OUT}/sam_hierarchy"

# ----------------------------------------------------------------------------- 6. outputs
log "6/6 Per-view object masks, viewer models, view-consistency video"
python script/write_object_masks.py -s "${DATA_DIR}" -m "${MODEL}" --iteration "${ITERATIONS}" --feature_field_dir "${FF_DIR}" \
    --mask_ids_npy "${IDS}/part_ids.npy" --coarse_ids_npy "${IDS}/object_ids.npy" --labels_npy "${IDS}/view_labels.npy" \
    --fuse --complete --out_dir "${OUT}/object_masks" --video "${OUT}/object_masks/views.mp4"
python script/export_object_viewer_model.py -s "${DATA_DIR}" -m "${MODEL}" --iteration "${ITERATIONS}" \
    --feature_field_dir "${FF_DIR}" --mask_ids_npy "${IDS}/object_ids.npy" --labels_npy "${IDS}/view_labels.npy" \
    --output_root "${OUT}/object_viewer"
python script/make_consistency_video.py -s "${DATA_DIR}" -m "${MODEL}" --iteration "${ITERATIONS}" --feature_field_dir "${FF_DIR}" \
    --ids "${IDS}/object_ids.npy" --labels "${IDS}/view_labels.npy" \
    --path "${VIDEO_PATH:-interp}" --frames "${VIDEO_FRAMES:-240}" --out "${OUT}/consistency.mp4"

log "Done: ${OUT}/{object_masks,object_viewer,consistency.mp4}"
