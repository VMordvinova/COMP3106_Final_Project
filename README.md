# COMP3106 Final Project

Group 100's COMP3106 F26 project evaluates how to retain a broad, diagnostically useful sample of AI-agent execution traces under a fixed storage budget. The experiment compares a cluster-based sampler with seeded random sampling and tests how the feature representation and a diagnostic-status quota affect coverage.

## Run the experiment

Use Python 3.10 or later. From the repository root, with the Parquet shards in `data/`:

```powershell
python -m pip install -r requirements.txt
python -X utf8 src/main.py
```

The default run uses **32 selection clusters** and evaluates six methods across five seeds, four byte caps, and two budget allocations. It writes 240 evaluations to `results/experiment.json`. The scoring references remain fixed at 32 and 64 clusters for comparability across runs.

To run one seed and write to a separate directory:

```powershell
python -X utf8 src/main.py --seeds 42 --output-dir results-smoke
```

Use `--data-dir` to point to another directory of Parquet shards.

Add `--plot-clusters` to save a three-panel view of the fitted all-feature clusters for each seed in the output directory's `figures/` folder. It shows cluster assignments and fitted centers, traces retained at the 10% shared byte cap, and coverage by benchmark and cluster.

## Run the demo notebook

Open `project_demo.ipynb` in VS Code with its Jupyter extension or in a Jupyter interface. Select the Python environment where you installed `requirements.txt`, then run the cells from the top.

Project modules can be imported as `src` from the repository root, for example `from src.evaluation import run_demo`. To use the same imports from another directory, install the package with `python -m pip install -e .` from the repository root.

The trace preview and live run read `data/0000.parquet`. The full-dataset comparison reads the saved experiment and figures from `results/`.

Run `python -X utf8 src/plot_results.py` to regenerate the saved-results plots. For Figure 05, run `python -X utf8 src/plot_clusters.py reconstruct` with a matching feature cache supplied through `--cache`, then run `python -X utf8 src/plot_clusters.py draw`. Both scripts use `results/` by default and accept `--results-dir`. The default projection is `.venv/cluster_projection.npz`; use `--projection` for an explicit path.

## Experimental design

The dataset contains 10,056 execution traces across six benchmarks. Each split holds out 30% of run IDs, keeping all sessions from the same run together. Preprocessing and MiniBatchKMeans are fitted on historical traces. Held-out success and failure labels are used for evaluation.

The cluster sampler groups held-out traces by benchmark and cluster. It first selects inexpensive traces from uncovered groups, then fills the remaining space with small traces. The status-quota variants first use up to 10% of the applicable cap for the smallest available example of each recorded diagnostic status that fits (`error`, `unfinished`, and `limit_reached`). Unused quota bytes go back into the cluster pass.

| Comparison | Methods |
| --- | --- |
| Random baseline | Scan a seeded random ordering and retain each trace that fits. |
| Feature ablations with the status quota | Numerical only, numerical + context, numerical + behaviour, and all features. |
| Status-quota ablation | Use all features and omit the status quota. |

Numerical features include duration, steps, actions, tokens, and LLM span count. Context features encode benchmark and subset. Behaviour features summarize tool requests, repeated requests, finish-reason changes, and span errors. Benchmark identity still defines the sampling groups in every cluster variant.

Each trace costs the UTF-8 byte length of its complete compact JSON record, including the terminating newline. The experiment tests caps of 5%, 10%, 20%, and 30% of held-out bytes. A shared cap lets all benchmarks compete for storage. Separate caps apply the same percentage to each benchmark's own bytes. All methods use the same split, caps, and evaluation groups.

## Latest results

At the 10% shared byte cap, numerical + behaviour with the quota retained 62.0% of recorded failures and covered 82.6% of failure groups and 88.9% of all trace groups. Random achieved 10.3%, 59.9%, and 72.7%, respectively. In the matched all-features comparison, the quota increased diagnostic-status coverage from 66.7% to 100.0%, while failure recall changed from 62.3% to 62.1%.

- [Reference tables](results/status_quota_comparison/reference_tables.md)
- [Full per-split results](results/experiment.json)
- [Figures](results/figures/)
- [Experiment summary](results/status_quota_comparison/summary.md)
