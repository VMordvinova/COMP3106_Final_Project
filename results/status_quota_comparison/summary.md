# Status-quota sampler and ablations

This rerun evaluated six methods on 10,056 traces across the original five
run-grouped splits (17, 42, 101, 202, and 3106). All 240 evaluations respected
their caps. The full-feature status-quota variant reproduced all 40 previously
saved evaluation rows, including retained session IDs.

## Experiment setup

- Each split holds out 30% of run IDs. Feature preprocessing and clustering fit on historical traces. The success/failure outcome is used for evaluation.
- The random method scans a seeded random ordering and keeps each trace that fits. The other methods prioritize inexpensive representatives of uncovered benchmark?cluster groups, then fill remaining space with small traces.
- The feature ablations use numerical, numerical plus context, numerical plus behaviour, or all features. Context features encode benchmark and subset. Every cluster variant still uses benchmark IDs to define groups and, under separate caps, budgets.
- The quota variants use up to 10% of each applicable cap for the cheapest available examples of recorded diagnostic statuses. The all-feature no-quota variant isolates that selection step.
- Evaluation uses the same historical reference groups for every method within a split. Groups pair a benchmark with a cluster in the original feature space or the transition-augmented feature space.

## Results

Values are five-split means. Each coverage cell is failure group coverage /
all-trace group coverage when both values are shown. Failure recall is the
share of held-out failures retained. Failure precision is the share of
retained traces that failed. Status and benchmark coverage require at least
one retained example of the corresponding category. Cap used is the fraction
of available storage used by the sample.

### Shared byte cap

| Budget | Method | Failure recall | Failure precision | Failure groups (32) | Original groups (64) | Transition groups (64) | Status | Benchmark | Cap used |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | Random | 5.0% | 42.0% | 44.9% | 44.9% / 61.8% | 42.8% / 56.9% | 66.7% | 100.0% | 100.0% |
| 5% | All features, no status quota | 47.0% | 46.7% | 87.1% | 70.2% / 79.3% | 68.1% / 75.8% | 66.7% | 100.0% | 99.9% |
| 5% | Numerical + quota | 44.8% | 47.4% | 76.7% | 74.6% / 83.1% | 68.6% / 76.3% | 100.0% | 100.0% | 99.9% |
| 5% | Numerical + context + quota | 47.2% | 46.4% | 75.1% | 70.8% / 76.7% | 67.1% / 71.6% | 100.0% | 100.0% | 99.9% |
| 5% | Numerical + behaviour + quota | 46.1% | 47.1% | 78.3% | 75.0% / 86.8% | 69.8% / 79.1% | 100.0% | 100.0% | 100.0% |
| 5% | All features + quota | 46.6% | 46.8% | 87.1% | 70.5% / 79.6% | 67.8% / 75.7% | 100.0% | 100.0% | 99.9% |
| 10% | Random | 10.3% | 44.7% | 60.2% | 59.9% / 72.7% | 57.5% / 69.4% | 73.3% | 100.0% | 100.0% |
| 10% | All features, no status quota | 62.3% | 45.3% | 89.6% | 79.4% / 84.5% | 78.8% / 83.6% | 66.7% | 100.0% | 100.0% |
| 10% | Numerical + quota | 61.1% | 45.3% | 83.1% | 81.3% / 86.0% | 79.0% / 83.9% | 100.0% | 100.0% | 100.0% |
| 10% | Numerical + context + quota | 62.4% | 45.3% | 82.6% | 79.7% / 83.2% | 78.7% / 82.4% | 100.0% | 100.0% | 99.9% |
| 10% | Numerical + behaviour + quota | 62.0% | 45.4% | 85.1% | 82.6% / 88.9% | 80.2% / 85.9% | 100.0% | 100.0% | 99.9% |
| 10% | All features + quota | 62.1% | 45.3% | 89.6% | 79.0% / 84.5% | 78.1% / 83.3% | 100.0% | 100.0% | 99.9% |
| 20% | Random | 20.1% | 44.6% | 72.0% | 73.4% / 82.7% | 68.7% / 78.1% | 80.0% | 100.0% | 100.0% |
| 20% | All features, no status quota | 75.1% | 43.8% | 93.4% | 87.1% / 90.6% | 87.4% / 90.8% | 80.0% | 100.0% | 99.9% |
| 20% | Numerical + quota | 74.9% | 43.8% | 89.5% | 87.2% / 90.4% | 87.4% / 90.6% | 100.0% | 100.0% | 99.9% |
| 20% | Numerical + context + quota | 75.1% | 43.8% | 89.0% | 87.9% / 90.4% | 88.0% / 90.6% | 100.0% | 100.0% | 99.9% |
| 20% | Numerical + behaviour + quota | 75.1% | 43.8% | 90.1% | 87.8% / 92.3% | 87.4% / 92.3% | 100.0% | 100.0% | 99.9% |
| 20% | All features + quota | 75.1% | 43.8% | 93.4% | 86.8% / 90.3% | 87.4% / 90.6% | 100.0% | 100.0% | 99.9% |
| 30% | Random | 31.0% | 45.4% | 80.8% | 82.0% / 87.5% | 77.2% / 85.4% | 93.3% | 100.0% | 100.0% |
| 30% | All features, no status quota | 82.3% | 43.9% | 97.2% | 92.3% / 94.7% | 93.7% / 95.9% | 86.7% | 100.0% | 99.9% |
| 30% | Numerical + quota | 82.3% | 43.9% | 93.2% | 92.0% / 94.5% | 94.0% / 95.4% | 100.0% | 100.0% | 99.9% |
| 30% | Numerical + context + quota | 82.3% | 43.9% | 94.4% | 92.0% / 95.3% | 94.0% / 95.7% | 100.0% | 100.0% | 99.9% |
| 30% | Numerical + behaviour + quota | 82.4% | 43.9% | 95.2% | 93.2% / 96.1% | 94.0% / 96.2% | 100.0% | 100.0% | 99.9% |
| 30% | All features + quota | 82.3% | 43.9% | 97.2% | 92.6% / 95.0% | 93.7% / 95.9% | 100.0% | 100.0% | 99.9% |

### Separate benchmark byte caps

| Budget | Method | Failure recall | Failure precision | Failure groups (32) | Original groups (64) | Transition groups (64) | Status | Benchmark | Cap used |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | Random | 6.7% | 46.5% | 51.7% | 49.2% / 65.8% | 47.0% / 60.4% | 66.7% | 100.0% | 100.0% |
| 5% | All features, no status quota | 40.2% | 58.5% | 69.6% | 58.0% / 75.1% | 56.3% / 72.4% | 73.3% | 100.0% | 99.3% |
| 5% | Numerical + quota | 36.8% | 59.0% | 66.5% | 62.5% / 77.3% | 63.7% / 74.9% | 93.3% | 100.0% | 99.5% |
| 5% | Numerical + context + quota | 40.6% | 57.6% | 62.2% | 58.9% / 70.8% | 57.6% / 67.3% | 93.3% | 100.0% | 99.4% |
| 5% | Numerical + behaviour + quota | 37.6% | 58.5% | 67.6% | 63.4% / 81.1% | 62.6% / 77.7% | 93.3% | 100.0% | 99.4% |
| 5% | All features + quota | 40.2% | 58.5% | 70.0% | 58.3% / 75.1% | 56.6% / 72.4% | 93.3% | 100.0% | 99.4% |
| 10% | Random | 11.5% | 45.9% | 63.1% | 61.6% / 75.7% | 57.9% / 71.2% | 73.3% | 100.0% | 100.0% |
| 10% | All features, no status quota | 51.5% | 51.7% | 76.9% | 68.3% / 80.4% | 68.8% / 81.4% | 86.7% | 100.0% | 99.4% |
| 10% | Numerical + quota | 50.6% | 52.1% | 73.3% | 71.6% / 83.1% | 72.5% / 81.4% | 100.0% | 100.0% | 99.4% |
| 10% | Numerical + context + quota | 51.7% | 51.3% | 69.8% | 70.0% / 78.3% | 67.8% / 76.2% | 100.0% | 100.0% | 99.4% |
| 10% | Numerical + behaviour + quota | 51.3% | 52.2% | 73.2% | 73.6% / 85.2% | 72.1% / 84.7% | 100.0% | 100.0% | 99.6% |
| 10% | All features + quota | 51.5% | 51.9% | 77.3% | 68.6% / 80.4% | 69.1% / 81.4% | 100.0% | 100.0% | 99.4% |
| 20% | Random | 21.9% | 45.7% | 74.6% | 76.0% / 84.9% | 69.8% / 79.1% | 80.0% | 100.0% | 100.0% |
| 20% | All features, no status quota | 64.9% | 47.6% | 84.1% | 79.5% / 88.2% | 79.2% / 86.4% | 86.7% | 100.0% | 99.7% |
| 20% | Numerical + quota | 64.6% | 47.6% | 80.1% | 83.2% / 90.3% | 80.7% / 86.7% | 100.0% | 100.0% | 99.6% |
| 20% | Numerical + context + quota | 65.1% | 47.5% | 77.5% | 80.6% / 87.2% | 77.6% / 83.3% | 100.0% | 100.0% | 99.6% |
| 20% | Numerical + behaviour + quota | 64.9% | 47.8% | 80.4% | 82.6% / 90.3% | 81.9% / 89.1% | 100.0% | 100.0% | 99.7% |
| 20% | All features + quota | 64.8% | 47.6% | 84.6% | 79.8% / 88.5% | 79.2% / 86.4% | 100.0% | 100.0% | 99.7% |
| 30% | Random | 32.3% | 46.1% | 82.1% | 83.0% / 88.5% | 77.9% / 86.2% | 93.3% | 100.0% | 100.0% |
| 30% | All features, no status quota | 74.2% | 46.4% | 90.9% | 87.8% / 92.9% | 85.8% / 90.3% | 86.7% | 100.0% | 99.6% |
| 30% | Numerical + quota | 74.5% | 46.7% | 85.1% | 89.5% / 93.5% | 86.0% / 89.8% | 100.0% | 100.0% | 99.6% |
| 30% | Numerical + context + quota | 74.4% | 46.5% | 84.2% | 88.3% / 92.2% | 84.4% / 88.8% | 100.0% | 100.0% | 99.5% |
| 30% | Numerical + behaviour + quota | 74.3% | 46.5% | 85.9% | 89.2% / 94.1% | 86.8% / 92.0% | 100.0% | 100.0% | 99.5% |
| 30% | All features + quota | 74.1% | 46.4% | 90.9% | 87.8% / 92.9% | 85.8% / 90.3% | 100.0% | 100.0% | 99.6% |

## Findings

- **Random baseline.** At the 10% shared cap, the full-feature sampler with the quota raised failure recall from 10.3% to 62.1%, original 64-cluster failure coverage from 59.9% to 79.0%, and all-trace coverage from 72.7% to 84.5%.
- **Status quota.** With the full feature set and a 10% shared cap, adding the quota increased recorded-status coverage from 66.7% to 100%. Failure recall moved from 62.3% to 62.1% and original 64-cluster failure coverage moved from 79.4% to 79.0%. Every quota variant achieved 100% status coverage at every shared cap.
- **Behaviour features.** At the 10% shared cap, adding behaviour to the numerical-only quota variant raised recall from 61.1% to 62.0%, original 64-cluster failure coverage from 81.3% to 82.6%, and all-trace coverage from 86.0% to 88.9%.
- **Context features.** Adding one-hot benchmark and subset features to numerical plus behaviour reduced original 64-cluster failure coverage from 82.6% to 79.0% and all-trace coverage from 88.9% to 84.5% at the 10% shared cap. Recall moved from 62.0% to 62.1%. The numerical-plus-behaviour variant had the highest original 64-cluster all-trace coverage at every shared cap. The ablation measures the effect of context features in the clustering representation. The sampling groups still incorporate benchmark identity.

The differences are descriptive across five overlapping splits of one dataset. Cluster coverage measures similarity in the chosen trace features and serves as a proxy for diagnostic diversity.

## Reproduction

Run `python -X utf8 src/main.py` from the repository root.

[Raw per-split results](experiment.json) ? [Experiment runner](../../src/main.py)
