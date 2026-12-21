# Reproducing the tables and figures

Every number in the revised manuscript (KNOSYS-D-26-26195) is computed from the files in this
repository. This page maps each table, figure and in-text result to the runs it uses and the
script that computes it.

## How the scores are produced

1. **Training.** The launchers in `bash-files/` hold the exact command of every run, with
   `bash-files/revision/README-revision-runs.txt` listing the revision runs by server. A run writes
   its result JSON, log, per-horizon file and per-seed predictions (see README.md, "Outputs and
   scoring").
2. **Rescoring.** `tools/rescore_predictions.py` scores every per-seed prediction file under the four
   rules (pooled or client-averaged, masked or unmasked), and `tools/horizon_rescore.py` scores
   them per forecast step. These ran on both servers through
   `bash-files/revision/server{1,2}/rev-s{1,2}-audit.sh` and `rev-s1-horizon.sh`. Their outputs are
   in this repository:
   * `results/revision/server1/rev-s1/results/revision/rescored_runs.csv` (server1)
   * `results/revision/server2/rev-s2/results/revision/rescored_runs.csv` (server2)
   * `results/revision/server1/horizon/` (per-horizon rescoring of the submitted baseline runs)
   * `results/revision/local/` (FedGODE on METR-LA at the learning rate of the submitted table,
     rescored from the copy of its original predictions; see the README there)
3. **Analysis.** The scripts below read only these tables and the result JSONs, so they run without
   a GPU and without the prediction archives. Run them from `results/revision` (analysis) or
   `results/plots` (figures). The output each one produced for the paper is stored next to it.

The headline rule of the paper is `pooled_masked`: errors pooled over all clients, entries with
|y| > 0.1, MAPE over y > 10. Means and standard deviations are over seeds 42, 123, 456, 789 and
2024 (population standard deviation).

## Tables

| Paper item | Runs (tag) | Script | Stored output |
|---|---|---|---|
| Table 1, datasets and invalid entries | the four archives | `tools/audit_data.py` | `results/revision/server1/rev-s1/results/revision/audit_<DATASET>.json` |
| Table 2, main comparison | ours `REV_CREVIN_MASK`, backbone `REV_BACKBONE`, references `REV_CENTRAL(_CREVIN)`, `REV_LOCAL(_CREVIN)`; baselines: PEMS04 `REV_FROZEN` (FedDis: the submitted run), PEMS08 / METR-LA / PEMS-BAY the submitted runs (`geographic_kmeans-c10`), FedGODE as in the table notes | `results/revision/analysis/paper_numbers.py`, sections MAIN TABLE, WHO IS BEST, OURS vs EACH BASELINE, COMPARATOR RE-RUNS | `results/revision/analysis/paper_numbers.txt` |
| Table 3, CNFGNN with and without the road graph | graph off `REV_GRAPHOFF` (K=10 and K=1); graph on at K=10 as in Table 2 (METR-LA `REV_GRAPHON`), at K=1 `REV_K1` | `paper_numbers.py`, section CNFGNN GRAPH ON vs OFF | `paper_numbers.txt` |
| Table 4, MAE at 15, 30, 45 and 60 minutes | as Table 2 | `results/revision/analysis/horizon_numbers.py` | `results/revision/analysis/horizon_numbers.json` |
| Table 5, ablation | `REV_BACKBONE`, `REV_CREVIN_NOMASK`, `REV_CREVIN_MASK`, `REV_DECOMP`, `REV_CREVIN_MOE`, `REV_FEDGTFP*` (with `_NOMASK`, `_MOE`, `_TAU1`, `_TAU5`, `_FROZEN`), masked-loss variants `*_MASKLOSS` and `*_MASKLOSS_MSEL` | `paper_numbers.py`, sections ABLATION and PAIRED CONTRASTS | `paper_numbers.txt` |
| Table 6, 12, 48 and 72 steps | submitted runs `STID_REVIN_DECOMP_NORES` (server1), `STID_REVIN_DECOMP_NORES_P48` and `_P72` (server2) | `results/revision/analysis/longhorizon_table.py` | `longhorizon_table.txt` |
| Table 7, shared affine parameters | submitted runs `STID_REVIN_NORES` (arm A), `AFFINE_LOCAL` (B), `AFFINE_FROZEN` (C); revision runs `REV_FEDGTFP` and `REV_FEDGTFP_FROZEN` | `results/revision/analysis/affine_table.py` | printed |
| Table 8, gain under three partition regimes | none (K=1) `REV_CENTRAL` and `REV_CENTRAL_CREVIN`; statistical `REV_STAT_BACKBONE` and `REV_STAT_CREVIN`; geographic `REV_BACKBONE` and `REV_CREVIN_MASK` | `paper_numbers.py`, section PARTITION REGIMES | `paper_numbers.txt` |
| Table A.1, four scoring rules | as Table 2 | `results/revision/analysis/rules_table.py` | `rules_table.txt` |
| Table A.2, C-RevIN against the backbone, Holm | as Table 2 | `paper_numbers.py`, section APPENDIX | `paper_numbers.txt` |
| Table A.3, decomposition contrasts, Holm | as Table 5 | `paper_numbers.py`, section APPENDIX | `paper_numbers.txt` |
| Table A.4, boundary reconstruction | submitted runs, logs in `logs/test8/` and `logs/blockB_*` | `tools/boundary_table.py` | printed |

## Figures

| Paper item | Script (in `results/plots`) | Data |
|---|---|---|
| Figure 1, framework | schematic, no script | |
| Figure 2, validation MAE against round | `rev_fig2_convergence.py` | result JSONs of the Table 2 runs |
| Figure 3, spread over seeds | `rev_fig3_stability.py` | `results/revision/analysis/main_table_seeds.json` (written by `paper_numbers.py`) |
| Figure 4, MAE against training time | `rev_fig4_cost_accuracy.py` (also prints the training-time ratios quoted in Section 5) | Table 2 MAE; training time from the submitted runs of each method |
| Figure 5, MAE per forecast step | `rev_fig5_horizon.py` | `horizon_numbers.json` |
| Figure 6, longer horizons | `rev_fig6_longhorizon.py` | as Table 6 |

The figures of the submitted version are drawn by the scripts without the `rev_` prefix
(`fig1_convergence.py` and so on) and are kept for comparison.

## Results in the text

| Section | Result | Source |
|---|---|---|
| 4.1 | temporal separation of the splits, overlap of eleven target steps, recent block ending before the first target | `tools/audit_data.py`, `audit_<DATASET>.json` |
| 4.1 | windowing gate for the long-horizon archives | `check_archives.py` |
| 4.4 | effect of the scoring rule on each method | `rules_table.py`, `paper_numbers.py` section SCORING-RULE ROBUSTNESS |
| 4.4 | ensembling gain of a seed-averaged prediction (about 0.037 MAE on METR-LA) | `analyze_metrla_masked.py` (submitted version) |
| 5 | centralised and local STID references, federation cost | `paper_numbers.py`, sections MAIN TABLE and PAIRED CONTRASTS |
| 5 | graph models at K=1 against centralised STID | `paper_numbers.py`, section K=1 |
| 5 | margin over the strongest baseline by horizon | `horizon_numbers.json` |
| 5.1.1 | learned scale gamma | `paper_numbers.py`, section GAMMA |
| 5.2 | client-count sweep (K = 5, 10, 20), submitted rule | `analyze_partition_sweep.py` (submitted version) |
| 5.2 | the same sweep at K = 5 and K = 20 under the headline rule, Welch contrast | `results/revision/analysis/ksweep_table.py`, `ksweep_table.txt` |
| Appendix A | provenance of every cell | `paper_numbers.py` docstring, `results/revision/local/README.txt` |

## FedGODE on PEMS08 and PEMS-BAY

These cells of Tables 2, 4 and A.1, and the FedGODE marks of Figures 3 and 4, come from the
re-run tagged `REV_RERUN` on server2 (five seeds each, at the submitted learning rate of
`1e-3` on the saved partitions); its runs are in `results/revision/server2/rev-s2`.
