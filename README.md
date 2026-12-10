# COMP3106 Final Project

Group 100's COMP3106 F26 project evaluates how to retain a broad, diagnostically useful sample of AI-agent execution traces under a fixed storage budget. The experiment compares a cluster-based sampler with seeded random sampling and tests how the feature representation and a diagnostic-status quota affect coverage.

## Run the experiment

Use Python 3.10 or later. From the repository root, with the Parquet shards in `data/`:

```powershell
python -m pip install -r requirements.txt
python -X utf8 src/main.py
```

The default run evaluates six methods across five seeds, four byte caps, and two budget allocations. It writes 240 evaluations to `results/status_quota_comparison/experiment.json`. Loading features and measuring serialized trace sizes took about 15 minutes in the latest full run. The runner does this once per invocation.

To run one seed and write to a separate directory:

```powershell
python -X utf8 src/main.py --seeds 42 --output-dir results-smoke
```

Use `--data-dir` to point to another directory of Parquet shards.

Add `--plot-clusters` to save a three-panel view of the fitted all-feature clusters for each seed in the output directory's `figures/` folder. It shows cluster assignments and fitted centers, traces retained at the 10% shared byte cap, and coverage by benchmark and cluster.

## Run the demo notebook

Open `project_demo.ipynb` in VS Code with its Jupyter extension or in a Jupyter interface. Select the Python environment where you installed `requirements.txt`, then run the cells from the top.

The trace preview and live run read `data/0000.parquet`. The full-dataset comparison and saved plots read the experiment JSON and figures under `results/`.

The optional cluster reconstruction script, `src/plot_clusters.py`, also needs a feature cache supplied with `--cache`. Its `draw` mode reads a projection supplied with `--projection`. These inputs are separate from the notebook and main experiment.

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

At the **10% shared byte cap**, numerical + behaviour with the status quota retained **62.0% of held-out failures**, covered **88.9% of all trace groups** under the original 64-cluster reference, and covered **100% of observed diagnostic statuses**. Random sampling reached **10.3% failure recall**, **72.7% all-trace group coverage**, and **73.3% status coverage**.

The quota ablation isolates the effect of reserving space for diagnostic statuses. At the same cap, adding the quota to the full-feature model raised status coverage from **66.7% to 100%**, while failure recall changed from **62.3% to 62.1%**. Cluster coverage measures diversity in the recorded trace features and serves as a proxy for diagnostic diversity.

- [Results summary and findings](results/status_quota_comparison/summary.md)
- [Per-split metrics and retained session IDs](results/status_quota_comparison/experiment.json)
- [Experiment runner](src/main.py)
