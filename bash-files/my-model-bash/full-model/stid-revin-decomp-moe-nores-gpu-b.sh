#!/bin/bash
# FULL MODEL (C1+C2+C3) -- STID + C-RevIN(+mask) + federated decomposition + federated MoE
# GPU B: METR-LA -> PEMS04, 5 seeds each, run sequentially.
#
# Companion script: stid-revin-decomp-moe-nores-gpu-a.sh
# Launch the two on separate GPUs to finish the grid in one night:
#     GPU=0 bash stid-revin-decomp-moe-nores-gpu-b.sh
#     GPU=1 bash stid-revin-decomp-moe-nores-gpu-a.sh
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
# METR-LA   (best baseline FedGRU 4.52)
#   C1    (RevIN+mask)        4.4916
#   C1+C2 (+ decomposition)   4.4814
#   C1+C3 (+ MoE)             4.5263
#
#   DECISION CELL -- run first. C2 helps (-0.0102), C3 hurts (+0.0347), and C1+C3
#   alone already LOSES at 4.5263. If additive, the full model lands near 4.516,
#   under 4.52 by only 0.004. The whole three-contribution claim rests here.
# ---------------------------------------------------------------------------
echo "=================================================="
echo "FULL MODEL (C1+C2+C3)  --  METR-LA  --  seeds 42 123 456 789 2024"
echo "=================================================="

python -u fedgtfp.py \
    --config configurations/METR-LA_fedgtfp.conf \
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
    2>&1 | tee logs/stid_revin_decomp_moe_nores_METR-LA.log

echo "METR-LA done. C1 4.4916 | C1+C2 4.4814 | C1+C3 4.5263 | baseline FedGRU 4.52"


# ---------------------------------------------------------------------------
# PEMS04   (best baseline CNFGNN 18.68)
#   C1    (RevIN+mask)        17.8153
#   C1+C2 (+ decomposition)   17.7778
#   C1+C3 (+ MoE)             17.6782
#
#   Both components help; C3 helps most (-0.137). Expect the best PEMS04 number in
#   the paper. 0.86 MAE of headroom, so no risk to the cell.
# ---------------------------------------------------------------------------
echo "=================================================="
echo "FULL MODEL (C1+C2+C3)  --  PEMS04  --  seeds 42 123 456 789 2024"
echo "=================================================="

python -u fedgtfp.py \
    --config configurations/PEMS04_fedgtfp.conf \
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
    2>&1 | tee logs/stid_revin_decomp_moe_nores_PEMS04.log

echo "PEMS04 done. C1 17.8153 | C1+C2 17.7778 | C1+C3 17.6782 | baseline CNFGNN 18.68"


echo ""
echo "=================================================="
echo "GPU B complete: METR-LA -> PEMS04"
echo "Read 5-seed means from the .json artifacts, NOT the .log"
echo "(the log rounds MAPE to 2dp, which corrupts averages)."
echo "=================================================="
