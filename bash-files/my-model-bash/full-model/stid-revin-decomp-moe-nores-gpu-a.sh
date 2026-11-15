#!/bin/bash
# FULL MODEL (C1+C2+C3) -- STID + C-RevIN(+mask) + federated decomposition + federated MoE
# GPU A: PEMS08 -> PEMS-BAY, 5 seeds each, run sequentially.
#
# Companion script: stid-revin-decomp-moe-nores-gpu-b.sh
# Launch the two on separate GPUs to finish the grid in one night:
#     GPU=0 bash stid-revin-decomp-moe-nores-gpu-a.sh
#     GPU=1 bash stid-revin-decomp-moe-nores-gpu-b.sh
#
# These fill the "FedGTFP (full model)" row of the main comparison table. Flags are
# the union of the C1+C2 and C1+C3 runs and are otherwise byte-identical to the
# locked C1 configuration -- seeds, partition seed, K=10 geographic_kmeans, local
# evaluation, no residual head. Do not vary anything else: the ablation ladder is
# only readable if every rung shares one protocol.
#
# MoE multiplies encoder compute by the number of experts, so each dataset runs
# slower than its C1+C2 counterpart. Budget accordingly.

export CUDA_VISIBLE_DEVICES=${GPU:-0}

module unload openmpi 2>/dev/null || true
module unload hpcx 2>/dev/null || true
export LD_PRELOAD=
unset LD_LIBRARY_PATH

cd /opt/data/private/projects
source /opt/data/private/projects/venv/bin/activate
cd paper2/fedgtfp
mkdir -p logs


# ---------------------------------------------------------------------------
# PEMS08   (best baseline CNFGNN 13.94)
#   C1    (RevIN+mask)        12.0518
#   C1+C2 (+ decomposition)   12.0613
#   C1+C3 (+ MoE)             12.0841
#
#   Both components mildly negative (+0.0095, +0.0323) but 1.89 MAE of headroom
#   absorbs them. Confirm the full model stays well under 13.94.
# ---------------------------------------------------------------------------
echo "=================================================="
echo "FULL MODEL (C1+C2+C3)  --  PEMS08  --  seeds 42 123 456 789 2024"
echo "=================================================="

python -u fedgtfp.py \
    --config configurations/PEMS08_fedgtfp.conf \
    --seeds 42 123 456 789 2024 \
    --backbone stid \
    --st_embed --st_emb_dim 16 \
    --stid_node_dim 32 --stid_temp_dim 32 --stid_embed_dim 32 --stid_layers 3 \
    --stid_revin --stid_revin_mask \
    --stid_decomp --stid_decomp_kernel 5 \
    --stid_moe --stid_moe_experts 4 \
    --batch_size 64 \
    --compile false \
    --inter_client none \
    --disable_boundary_fill --disable_block_diagonal --disable_node_vector_recon \
    --disable_sbac --disable_halo --disable_agf \
    --run_tag STID_REVIN_DECOMP_MOE_NORES \
    2>&1 | tee logs/stid_revin_decomp_moe_nores_PEMS08.log

echo "PEMS08 done. C1 12.0518 | C1+C2 12.0613 | C1+C3 12.0841 | baseline CNFGNN 13.94"


# ---------------------------------------------------------------------------
# PEMS-BAY   (best baseline FedGRU/CNFGNN 1.61)
#   C1    (RevIN+mask)        1.5738
#   C1+C2 (+ decomposition)   1.5738
#   C1+C3 (+ MoE)             1.5818
#
#   C2 helps on 5/5 seeds, C3 hurts slightly. 0.03 of headroom; expected to hold.
# ---------------------------------------------------------------------------
echo "=================================================="
echo "FULL MODEL (C1+C2+C3)  --  PEMS-BAY  --  seeds 42 123 456 789 2024"
echo "=================================================="

python -u fedgtfp.py \
    --config configurations/PEMS-BAY_fedgtfp.conf \
    --seeds 42 123 456 789 2024 \
    --backbone stid \
    --st_embed --st_emb_dim 16 \
    --stid_node_dim 32 --stid_temp_dim 32 --stid_embed_dim 32 --stid_layers 3 \
    --stid_revin --stid_revin_mask \
    --stid_decomp --stid_decomp_kernel 5 \
    --stid_moe --stid_moe_experts 4 \
    --batch_size 64 \
    --compile false \
    --inter_client none \
    --disable_boundary_fill --disable_block_diagonal --disable_node_vector_recon \
    --disable_sbac --disable_halo --disable_agf \
    --run_tag STID_REVIN_DECOMP_MOE_NORES \
    2>&1 | tee logs/stid_revin_decomp_moe_nores_PEMS-BAY.log

echo "PEMS-BAY done. C1 1.5738 | C1+C2 1.5738 | C1+C3 1.5818 | baseline FedGRU/CNFGNN 1.61"


echo ""
echo "=================================================="
echo "GPU A complete: PEMS08 -> PEMS-BAY"
echo "Read 5-seed means from the .json artifacts, NOT the .log"
echo "(the log rounds MAPE to 2dp, which corrupts averages)."
echo "=================================================="
