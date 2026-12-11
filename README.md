# Budget-aware sampling for AI agent traces

COMP 3106 final project, Group 100. We study which execution traces to retain for debugging when storage is limited. The sampler uses 32 MiniBatchKMeans clusters and selects inexpensive traces from different benchmark-cluster groups. An optional quota prioritizes examples of recorded diagnostic statuses.

## Set up a virtual environment

Use Python 3.10 or later. Run the commands for your system from the repository root.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` when installing dependencies and running the experiment.

### Linux (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Reactivate the environment when you open a new terminal.

## Run the experiment

With the environment active and the Parquet shards in `data/`, run:

```bash
python -m src.main
```

The runner logs progress as it reads each shard and evaluates each seed. Add `--verbose` to see the fitting and sampling stages within each split.

The experiment evaluates six sampling methods on 10,056 traces across six benchmarks. It uses five run-grouped splits, four byte caps (5%, 10%, 20%, and 30%), and two allocations. A shared cap covers the whole held-out pool. Separate caps apply the same percentage to each benchmark's own bytes. The runner writes 240 evaluations to `results/experiment.json`.

## Run the demo

Open [project_demo.ipynb](project_demo.ipynb) in Jupyter or VS Code. Select the `.venv` Python interpreter as the kernel and choose **Run All**. The demo runs on one Parquet shard, replays trace selection in batches, and shows the saved full-dataset results.

## Results

At the 10% shared byte cap, numerical + behaviour with quota retained **62.0% of recorded failures** and covered **88.9% of trace groups**, compared with **10.3%** and **72.7%** for random sampling. In the all-features comparison, adding the quota increased diagnostic-status coverage from **66.7% to 100.0%**, while failure recall changed from **62.3% to 62.1%**.

[Per-split results](results/experiment.json) | [Figures](results/figures/)
