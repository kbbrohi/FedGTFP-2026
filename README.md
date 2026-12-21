# FedGTFP: Graph-Free Federated Traffic Forecasting under Geographic Partitioning

Code, saved client assignments, launch scripts, per-run results and analysis scripts for the
revised manuscript KNOSYS-D-26-26195 (Knowledge-Based Systems). Every table and figure of the
paper is mapped to its runs and scripts in [REPRODUCE.md](REPRODUCE.md).

The raw per-seed test predictions (more than 60 GB) are archived separately because of their size:
**[link to be added]**. Extracting every archive in the repository root puts each prediction file
next to the result files of its run (see "Large files" below).

## Contents

| Path | What it holds |
|---|---|
| `fedgtfp.py` | FedGTFP training and evaluation (STID backbone, C-RevIN, optional decomposition and mixture of experts, the federated loop) |
| `model/` | STID backbone with C-RevIN; the ASTGCN and AGCRN backbones of earlier configurations and of the boundary study |
| `lib/` | data loading, geographic partitioning, scoring (`lib/scoring.py`), result files (`lib/results_io.py`), boundary mechanisms |
| `configurations/` | one configuration file per dataset (and per horizon for the long-horizon runs) |
| `partitions/` | the saved client assignment of every benchmark (`<DATASET>_kmeans_c10.json`) |
| `baselines/` | `run_baselines.py`, one adapter per baseline (`adapters/`) and the baseline models (`implementations/`, `models/`) |
| `tools/` | data and timestamp audit, rescoring from predictions, per-horizon rescoring, partition export, Table A.4 |
| `bash-files/` | the exact launch scripts: `fedgtfp-bash/` and `baseline-bash/` for the submitted version, `revision/` for the revision runs |
| `results/` | per-run outputs of the paper (result JSONs, logs, per-horizon files), rescoring tables, analysis and plot scripts |
| `logs/` | run logs of the boundary-reconstruction study (Table A.4) |
| root `analyze_*.py`, `recompute_*.py`, `make_metrla_rows.py`, `check_archives.py` | analyses of the submitted version that the revised paper still draws on (see REPRODUCE.md) |

## Environment

Python 3.8 to 3.11, PyTorch 2.4.1 with CUDA 12.1. Every run used one GPU, an NVIDIA RTX 3090
(24 GB) or an NVIDIA A800 (80 GB).

```bash
pip install -r requirements.txt
```

## Data

The four public benchmarks go under `data/raw/<DATASET>/`:

| Dataset | Files |
|---|---|
| PEMS04 | `PEMS04.npz`, `distance.csv` |
| PEMS08 | `PEMS08.npz`, `distance.csv` |
| METR-LA | `metr-la.h5`, `adj_mx.pkl`, `graph_sensor_locations.csv`, `graph_sensor_ids.txt`, `distances_la_2012.csv` |
| PEMS-BAY | `pems-bay.h5`, `adj_mx_bay.pkl`, `graph_sensor_locations_bay.csv`, `distances_bay_2017.csv` |

PEMS04 and PEMS08 are distributed with ASTGCN and STSGCN, METR-LA and PEMS-BAY with DCRNN.
Then build the adjacency matrices and the windowed archives (36-step input made of three 12-step
blocks, 12-step horizon, 60/20/20 chronological split):

```bash
python generate_adj_npy.py                                       # PEMS04, PEMS08 adjacency
python prepareData.py --config configurations/PEMS04_fedgtfp.conf
python prepareData.py --config configurations/PEMS08_fedgtfp.conf
python prepareDataMETR.py
python prepareDataBAY.py
python tools/audit_data.py --datasets PEMS04 PEMS08 METR-LA PEMS-BAY   # timestamp and missing-value audit
```

For the 48- and 72-step runs, build the archives of PEMS04 and PEMS08 with `prepareData.py` and
the `*_p48.conf` or `*_p72.conf` configuration, and those of METR-LA and PEMS-BAY with
`NUM_FOR_PREDICT=48` (or `72`) in the environment; train with the same configurations.

## Running

Every revision run loads the saved client assignments, so all methods and seeds share them:

```bash
export FEDGTFP_PARTITION_DIR=$PWD/partitions
```

The default configuration of the revised paper (STID backbone with C-RevIN and mask-aware window
statistics), five seeds, on PEMS04:

```bash
python fedgtfp.py --config configurations/PEMS04_fedgtfp.conf --seeds 42 123 456 789 2024 \
  --backbone stid --st_embed --st_emb_dim 16 --stid_node_dim 32 --stid_temp_dim 32 \
  --stid_embed_dim 32 --stid_layers 3 --batch_size 64 --compile false --inter_client none \
  --disable_boundary_fill --disable_block_diagonal --disable_node_vector_recon --disable_sbac \
  --disable_halo --disable_agf --eval_model broadcast \
  --run_tag REV_CREVIN_MASK --stid_revin --stid_revin_mask
```

Drop `--stid_revin --stid_revin_mask` for the plain backbone, add `--stid_decomp
--stid_decomp_kernel 5` for the configuration with decomposition, and `--masked_loss
--select_masked` for the loss restricted to valid targets. The launchers in
`bash-files/revision/` hold the exact command of every revision run.

Baselines, for example five of them on PEMS08 with ten clients:

```bash
cd baselines
FEDGTFP_RUN_TAG=REV_RERUN python run_baselines.py --dataset PEMS08 --seeds 42 123 456 789 2024 \
  --rounds 100 --num_clients 10 --local_epochs 1 --models fedgru bfrt neighborfl cnfgnn pfedctp
```

`--graph identity` replaces CNFGNN's road adjacency with the identity (Table 3). FedGODE runs the
authors' ODE backbone and needs their repository in `baselines/repositories/FedGODE`; see
[baselines/repositories/README.md](baselines/repositories/README.md).

## Outputs and scoring

A run writes to `fedgtfp_results/` (ours) or `baseline_results/` (baselines) in the repository
root: `logs/`, `results/` (one JSON per run and seed with the full configuration and the test
scores under four rules in `result.scores`), `prediction/` (per-seed test predictions in physical
units), `horizon/` and `per-client-horizon/`. The file name encodes the model, dataset, partition,
number of clients, run tag and seed, for example
`fedgtfp-pems04-geographic_kmeans-c10-REV_CREVIN_MASK-seed42.json`.

The headline rule of the paper pools absolute and squared errors over all observed test entries of
all clients (`pooled_masked`: entries with |y| > 0.1; MAPE over y > 10). `lib/scoring.py` implements
the four rules and `tools/rescore_predictions.py` recomputes them from the prediction files.

## Large files

The per-seed predictions are archived as one tar per dataset and run group, each with a
`.files.tsv` list (member, size, SHA-256) and a `SHA256SUMS` file:

* `fedgtfp-preds-submitted-<dataset>.tar` (server1) and `fedgtfp-preds-submitted-s2-<dataset>.tar`
  (server2): the runs of the submitted version that the revised paper rescores, extracted to
  `results/fedgtfp_results/` and `results/baseline_results/`. These are the nine baselines and
  three of our configurations of the main comparison and Table 7, the 12-, 48- and 72-step runs
  of Table 6 and the client-count sweep at K=5 and K=20;
* `fedgtfp-preds-revision-s1-<dataset>.tar` and `fedgtfp-preds-revision-s2-<dataset>.tar`: every
  revision run, extracted to `results/revision/server1/rev-s1/` and `results/revision/server2/rev-s2/`;
* `fedgtfp-preds-submitted-fedgode-metr-la-lr1e-3.tar`: FedGODE on METR-LA at the learning rate of
  the submitted table, the source of `results/metrla_masked.json`.

```bash
for f in fedgtfp-preds-*.tar; do tar xf "$f"; done
python tools/rescore_predictions.py --roots results/revision/server1/rev-s1/fedgtfp_results \
    results/revision/server1/rev-s1/baseline_results --out_dir /tmp/rescore
```

## Licence and citation

To be added.
