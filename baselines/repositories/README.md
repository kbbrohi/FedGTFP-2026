# Third-party baseline repositories

The baselines are reimplemented as single-process adapters against the common protocol of the
paper (`baselines/adapters/`, `baselines/implementations/`, `baselines/models/`), built from the
authors' public code where it exists. The authors' repositories are not redistributed here, because most of
them carry no licence. Two adapters import the authors' code at run time, and their
repositories must be placed in this folder under the names below:

| Folder | Used by | What is imported |
|---|---|---|
| `FedGODE/` | `baselines/adapters/run_fedgode.py` | `models/model.py` (the ODE backbone `ODEGCN`) |
| `FedDis/` | `baselines/models/feddis.py` | `lib/utils.py` and `models/` (`AGCRN.py`, `AGCRNCell.py`, `InterAGCN.py`, `layers.py`, `CLUB.py`, `our_model.py` and what they import) |

Every other baseline (FedGRU, BFRT, NeighborFL, CNFGNN, FedGTP, AutoFed, pFedCTP) runs from the
files in this repository alone. The source file of each implementation names the repository it
follows and what it keeps or reduces (Section 4.2 of the paper).

Upstream repositories:

| Baseline | Repository |
|---|---|
| BFRT | https://github.com/hanglearning/BFRT |
| NeighborFL | https://github.com/hanglearning/NeighborFL |
| FedGODE | **[link to be added]** |
| FedDis | **[link to be added]** |
| FedGTP | https://github.com/LarryHawkingYoung/KDD2024_FedGTP |
| AutoFed | https://github.com/RS2002/AutoFed |
| CNFGNN | https://github.com/mengcz13/KDD2021_CNFGNN |
| pFedCTP | **[link to be added]** |
| FedGRU | none used; implemented from the paper |
