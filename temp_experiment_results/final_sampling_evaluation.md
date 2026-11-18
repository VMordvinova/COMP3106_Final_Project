# Final trace sampling comparison

This report covers the ten methods in the final sampling follow-up. The comparison uses 10,056 traces and five train/test splits grouped by run. Each split tests four storage caps, at 5%, 10%, 20%, and 30% of held-out serialized JSON bytes. A shared cap lets benchmarks compete for storage. A separate cap gives each benchmark the same percentage of its own held-out bytes. All 400 evaluations stayed within their applicable caps.

## Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Failure group coverage | Fraction of benchmark–cluster groups containing a held-out failure for which the sample retained at least one failure. |
| All-trace group coverage | Fraction of occupied benchmark–cluster groups for which the sample retained at least one trace of any outcome. |
| Failure recall | Fraction of all held-out failures retained. |
| Failure precision | Fraction of retained traces that failed. |
| Failure F1 | Harmonic mean of failure precision and recall, calculated per split before averaging. |
| Status coverage | Fraction of observed diagnostic statuses represented at least once. The tracked statuses are `error`, `unfinished`, and `limit_reached`. |
| Benchmark coverage | Fraction of benchmarks with held-out failures for which at least one failure was retained. |
| Cap used | Retained serialized bytes divided by the applicable byte cap. For separate caps, this is the ratio of the two totals. Each benchmark's cap was also checked individually. |

The tables report means across five splits. Each group coverage cell shows **failure / all-trace coverage**. The three reference groupings use 32 or 64 clusters on the original features, or 64 clusters on features augmented with tool transitions and span error types. The 64-cluster groupings were fitted independently of the 32-cluster models used by the cluster selectors. These groupings measure similarity in the trace features. They serve as proxies for distinct failure causes.

The final run saved selections, sizes, and outcome metrics. Shannon entropy and cluster redundancy would additionally require per-trace group assignments or group counts. Distribution fidelity would require the underlying trace features to compare duration or token percentiles. Direct diagnostic accuracy would require known causes or a downstream diagnostic task. The saved run also lacks comparable per-method timings.

## Results by storage budget

### Shared byte caps

#### 5% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 44.9% / 57.9% | 44.9% / 61.8% | 42.8% / 56.9% | 5.0% | 42.0% | 8.9% | 66.7% | 100.0% | 100.0% |
| Diversity-aware PCA | 55.2% / 68.0% | 50.9% / 62.2% | 49.4% / 61.2% | 6.1% | 50.5% | 10.8% | 86.7% | 100.0% | 100.0% |
| Cluster representatives | 87.1% / 100.0% | 70.2% / 79.3% | 68.1% / 75.8% | 47.0% | 46.7% | 46.7% | 66.7% | 100.0% | 99.9% |
| Logistic-weighted clusters | 93.2% / 100.0% | 68.6% / 81.4% | 65.0% / 75.6% | 14.4% | 43.9% | 21.4% | 66.7% | 96.7% | 100.0% |
| Cluster representatives + status quota | 87.1% / 100.0% | 70.5% / 79.6% | 67.8% / 75.7% | 46.6% | 46.8% | 46.6% | 100.0% | 100.0% | 99.9% |
| Centroid representatives | 86.3% / 100.0% | 74.0% / 85.2% | 68.2% / 77.1% | 44.4% | 47.9% | 46.0% | 66.7% | 100.0% | 100.0% |
| Transition groups | 72.1% / 78.0% | 69.2% / 75.5% | 70.0% / 79.0% | 47.5% | 46.1% | 46.7% | 66.7% | 100.0% | 99.9% |
| Transition groups + status quota | 71.7% / 77.3% | 69.8% / 76.1% | 70.0% / 78.6% | 47.1% | 46.1% | 46.6% | 100.0% | 100.0% | 99.9% |
| Fixed-quota PCA | 68.8% / 75.4% | 61.3% / 70.5% | 58.7% / 67.9% | 10.2% | 47.1% | 16.7% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 68.8% / 76.5% | 61.3% / 71.1% | 58.4% / 68.5% | 10.4% | 46.2% | 16.9% | 93.3% | 100.0% | 100.0% |

#### 10% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 60.2% / 68.2% | 59.9% / 72.7% | 57.5% / 69.4% | 10.3% | 44.7% | 16.7% | 73.3% | 100.0% | 100.0% |
| Diversity-aware PCA | 65.4% / 75.1% | 62.5% / 72.8% | 59.4% / 70.8% | 14.2% | 49.2% | 21.4% | 93.3% | 100.0% | 100.0% |
| Cluster representatives | 89.6% / 100.0% | 79.4% / 84.5% | 78.8% / 83.6% | 62.3% | 45.3% | 52.4% | 66.7% | 100.0% | 100.0% |
| Logistic-weighted clusters | 96.3% / 100.0% | 78.5% / 86.1% | 72.2% / 80.2% | 21.2% | 42.9% | 28.0% | 66.7% | 100.0% | 100.0% |
| Cluster representatives + status quota | 89.6% / 100.0% | 79.0% / 84.5% | 78.1% / 83.3% | 62.1% | 45.3% | 52.3% | 100.0% | 100.0% | 99.9% |
| Centroid representatives | 92.1% / 100.0% | 83.9% / 88.7% | 79.5% / 84.7% | 60.9% | 45.6% | 52.1% | 66.7% | 100.0% | 99.9% |
| Transition groups | 79.5% / 85.1% | 77.5% / 81.8% | 79.7% / 86.6% | 62.5% | 45.1% | 52.3% | 66.7% | 100.0% | 99.9% |
| Transition groups + status quota | 80.0% / 85.5% | 77.8% / 82.0% | 79.4% / 86.4% | 62.3% | 45.1% | 52.3% | 100.0% | 100.0% | 99.9% |
| Fixed-quota PCA | 73.0% / 80.1% | 67.0% / 76.1% | 65.9% / 73.9% | 15.9% | 45.5% | 23.4% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 73.3% / 80.4% | 66.4% / 75.0% | 65.6% / 73.3% | 16.2% | 45.9% | 23.8% | 93.3% | 100.0% | 100.0% |

#### 20% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 72.0% / 78.5% | 73.4% / 82.7% | 68.7% / 78.1% | 20.1% | 44.6% | 27.7% | 80.0% | 100.0% | 100.0% |
| Diversity-aware PCA | 79.4% / 86.7% | 77.3% / 87.2% | 71.2% / 79.5% | 29.5% | 49.6% | 35.7% | 93.3% | 100.0% | 100.0% |
| Cluster representatives | 93.4% / 100.0% | 87.1% / 90.6% | 87.4% / 90.8% | 75.1% | 43.8% | 55.2% | 80.0% | 100.0% | 99.9% |
| Logistic-weighted clusters | 99.6% / 100.0% | 87.3% / 92.8% | 80.2% / 87.0% | 32.4% | 42.3% | 36.2% | 73.3% | 100.0% | 100.0% |
| Cluster representatives + status quota | 93.4% / 100.0% | 86.8% / 90.3% | 87.4% / 90.6% | 75.1% | 43.8% | 55.3% | 100.0% | 100.0% | 99.9% |
| Centroid representatives | 96.3% / 100.0% | 89.4% / 92.0% | 88.4% / 91.5% | 75.0% | 44.0% | 55.4% | 80.0% | 100.0% | 99.9% |
| Transition groups | 86.7% / 91.2% | 86.2% / 89.2% | 88.7% / 93.9% | 75.2% | 43.7% | 55.2% | 80.0% | 100.0% | 99.9% |
| Transition groups + status quota | 87.2% / 91.6% | 86.2% / 89.2% | 88.7% / 93.9% | 75.2% | 43.8% | 55.2% | 100.0% | 100.0% | 99.9% |
| Fixed-quota PCA | 80.5% / 86.9% | 76.6% / 84.8% | 72.5% / 78.7% | 27.8% | 47.7% | 34.4% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 82.1% / 88.0% | 75.7% / 83.1% | 72.2% / 79.0% | 28.3% | 48.0% | 34.9% | 93.3% | 100.0% | 100.0% |

#### 30% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 80.8% / 84.2% | 82.0% / 87.5% | 77.2% / 85.4% | 31.0% | 45.4% | 36.8% | 93.3% | 100.0% | 100.0% |
| Diversity-aware PCA | 85.2% / 92.5% | 82.1% / 90.1% | 76.5% / 83.3% | 36.2% | 49.4% | 40.7% | 93.3% | 100.0% | 100.0% |
| Cluster representatives | 97.2% / 100.0% | 92.3% / 94.7% | 93.7% / 95.9% | 82.3% | 43.9% | 57.1% | 86.7% | 100.0% | 99.9% |
| Logistic-weighted clusters | 100.0% / 100.0% | 92.2% / 95.0% | 85.5% / 89.7% | 41.4% | 42.0% | 41.1% | 80.0% | 100.0% | 100.0% |
| Cluster representatives + status quota | 97.2% / 100.0% | 92.6% / 95.0% | 93.7% / 95.9% | 82.3% | 43.9% | 57.1% | 100.0% | 100.0% | 99.9% |
| Centroid representatives | 98.4% / 100.0% | 92.6% / 96.2% | 94.4% / 96.5% | 82.1% | 43.9% | 57.1% | 86.7% | 100.0% | 99.9% |
| Transition groups | 94.0% / 96.9% | 91.6% / 94.4% | 94.0% / 97.0% | 82.4% | 43.9% | 57.2% | 86.7% | 100.0% | 99.9% |
| Transition groups + status quota | 93.6% / 96.5% | 92.0% / 94.7% | 94.0% / 97.0% | 82.4% | 43.9% | 57.2% | 100.0% | 100.0% | 99.9% |
| Fixed-quota PCA | 85.8% / 90.7% | 83.3% / 89.6% | 78.4% / 84.1% | 36.7% | 47.5% | 40.6% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 86.9% / 91.0% | 82.6% / 88.3% | 77.8% / 83.0% | 38.0% | 48.3% | 41.7% | 93.3% | 100.0% | 100.0% |

### Separate benchmark byte caps

#### 5% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 51.7% / 62.0% | 49.2% / 65.8% | 47.0% / 60.4% | 6.7% | 46.5% | 11.7% | 66.7% | 100.0% | 100.0% |
| Diversity-aware PCA | 55.9% / 68.2% | 51.6% / 66.8% | 48.6% / 63.2% | 10.8% | 59.1% | 18.0% | 86.7% | 100.0% | 100.0% |
| Cluster representatives | 69.6% / 97.0% | 58.0% / 75.1% | 56.3% / 72.4% | 40.2% | 58.5% | 47.6% | 73.3% | 100.0% | 99.3% |
| Logistic-weighted clusters | 80.3% / 94.5% | 61.7% / 78.1% | 58.6% / 72.5% | 14.3% | 47.9% | 21.9% | 73.3% | 96.7% | 99.9% |
| Cluster representatives + status quota | 70.0% / 97.0% | 58.3% / 75.1% | 56.6% / 72.4% | 40.2% | 58.5% | 47.6% | 93.3% | 100.0% | 99.4% |
| Centroid representatives | 71.4% / 96.7% | 61.0% / 80.4% | 60.0% / 75.2% | 36.2% | 58.8% | 44.6% | 66.7% | 100.0% | 99.4% |
| Transition groups | 58.8% / 72.9% | 55.8% / 69.8% | 61.6% / 77.9% | 41.6% | 58.5% | 48.6% | 73.3% | 100.0% | 99.4% |
| Transition groups + status quota | 59.2% / 73.3% | 56.1% / 70.1% | 61.9% / 78.1% | 41.6% | 58.6% | 48.6% | 93.3% | 100.0% | 99.5% |
| Fixed-quota PCA | 63.4% / 72.7% | 58.9% / 71.7% | 53.8% / 65.0% | 13.3% | 57.6% | 21.4% | 86.7% | 100.0% | 100.0% |
| Adaptive-quota PCA | 61.7% / 72.6% | 57.1% / 73.5% | 53.9% / 66.3% | 13.6% | 57.5% | 21.8% | 86.7% | 100.0% | 100.0% |

#### 10% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 63.1% / 72.3% | 61.6% / 75.7% | 57.9% / 71.2% | 11.5% | 45.9% | 18.3% | 73.3% | 100.0% | 100.0% |
| Diversity-aware PCA | 65.2% / 74.8% | 63.3% / 75.3% | 58.0% / 69.7% | 16.2% | 56.1% | 24.7% | 93.3% | 100.0% | 100.0% |
| Cluster representatives | 76.9% / 99.3% | 68.3% / 80.4% | 68.8% / 81.4% | 51.5% | 51.7% | 51.6% | 86.7% | 100.0% | 99.4% |
| Logistic-weighted clusters | 89.8% / 98.5% | 71.5% / 83.3% | 68.4% / 80.3% | 19.8% | 44.9% | 27.2% | 80.0% | 100.0% | 99.9% |
| Cluster representatives + status quota | 77.3% / 99.3% | 68.6% / 80.4% | 69.1% / 81.4% | 51.5% | 51.9% | 51.7% | 100.0% | 100.0% | 99.4% |
| Centroid representatives | 79.0% / 98.9% | 70.4% / 85.8% | 70.8% / 83.6% | 49.8% | 52.7% | 51.2% | 86.7% | 100.0% | 99.6% |
| Transition groups | 67.3% / 78.1% | 69.0% / 78.5% | 70.4% / 83.5% | 52.6% | 51.5% | 52.0% | 86.7% | 100.0% | 99.4% |
| Transition groups + status quota | 67.7% / 78.4% | 69.3% / 78.5% | 70.7% / 83.8% | 52.6% | 51.6% | 52.1% | 100.0% | 100.0% | 99.4% |
| Fixed-quota PCA | 68.9% / 77.5% | 67.5% / 79.1% | 62.8% / 72.5% | 18.5% | 54.1% | 27.3% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 69.8% / 77.2% | 67.0% / 79.6% | 63.2% / 72.9% | 19.0% | 54.5% | 27.9% | 93.3% | 100.0% | 100.0% |

#### 20% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 74.6% / 80.3% | 76.0% / 84.9% | 69.8% / 79.1% | 21.9% | 45.7% | 29.6% | 80.0% | 100.0% | 100.0% |
| Diversity-aware PCA | 72.3% / 83.0% | 73.5% / 82.3% | 67.7% / 78.4% | 23.8% | 50.7% | 31.4% | 93.3% | 100.0% | 100.0% |
| Cluster representatives | 84.1% / 100.0% | 79.5% / 88.2% | 79.2% / 86.4% | 64.9% | 47.6% | 54.9% | 86.7% | 100.0% | 99.7% |
| Logistic-weighted clusters | 96.2% / 99.7% | 83.1% / 90.5% | 79.7% / 86.1% | 30.9% | 42.9% | 35.6% | 80.0% | 100.0% | 99.9% |
| Cluster representatives + status quota | 84.6% / 100.0% | 79.8% / 88.5% | 79.2% / 86.4% | 64.8% | 47.6% | 54.9% | 100.0% | 100.0% | 99.7% |
| Centroid representatives | 88.3% / 100.0% | 81.6% / 91.4% | 81.2% / 88.3% | 64.2% | 48.0% | 54.9% | 86.7% | 100.0% | 99.6% |
| Transition groups | 74.8% / 82.4% | 79.9% / 86.5% | 79.8% / 88.7% | 65.6% | 47.6% | 55.1% | 86.7% | 100.0% | 99.5% |
| Transition groups + status quota | 74.8% / 82.4% | 80.2% / 86.7% | 79.8% / 88.7% | 65.5% | 47.6% | 55.1% | 100.0% | 100.0% | 99.5% |
| Fixed-quota PCA | 77.5% / 85.2% | 76.2% / 85.0% | 69.4% / 79.1% | 26.1% | 50.0% | 33.5% | 93.3% | 100.0% | 100.0% |
| Adaptive-quota PCA | 77.4% / 84.8% | 76.9% / 86.4% | 70.7% / 79.3% | 26.6% | 51.1% | 34.4% | 93.3% | 100.0% | 100.0% |

#### 30% byte cap

| Method | Original 32 | Original 64 | Transition 64 | Recall | Precision | F1 | Status | Benchmark | Cap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 82.1% / 85.7% | 83.0% / 88.5% | 77.9% / 86.2% | 32.3% | 46.1% | 37.9% | 93.3% | 100.0% | 100.0% |
| Diversity-aware PCA | 78.7% / 86.6% | 78.2% / 88.3% | 75.6% / 85.9% | 31.4% | 49.0% | 37.4% | 100.0% | 100.0% | 100.0% |
| Cluster representatives | 90.9% / 100.0% | 87.8% / 92.9% | 85.8% / 90.3% | 74.2% | 46.4% | 57.1% | 86.7% | 100.0% | 99.6% |
| Logistic-weighted clusters | 97.9% / 100.0% | 90.0% / 95.0% | 84.6% / 90.0% | 40.7% | 42.8% | 41.4% | 80.0% | 100.0% | 99.9% |
| Cluster representatives + status quota | 90.9% / 100.0% | 87.8% / 92.9% | 85.8% / 90.3% | 74.1% | 46.4% | 57.0% | 100.0% | 100.0% | 99.6% |
| Centroid representatives | 93.5% / 100.0% | 89.9% / 96.4% | 86.5% / 91.2% | 73.5% | 46.4% | 56.8% | 86.7% | 100.0% | 99.6% |
| Transition groups | 81.7% / 87.2% | 86.6% / 92.1% | 84.8% / 91.0% | 74.6% | 46.5% | 57.2% | 86.7% | 100.0% | 99.6% |
| Transition groups + status quota | 81.7% / 87.2% | 86.6% / 92.1% | 84.8% / 91.0% | 74.6% | 46.5% | 57.2% | 100.0% | 100.0% | 99.6% |
| Fixed-quota PCA | 82.0% / 89.0% | 80.4% / 89.1% | 77.3% / 86.2% | 33.1% | 48.6% | 38.6% | 100.0% | 100.0% | 100.0% |
| Adaptive-quota PCA | 81.2% / 87.3% | 79.8% / 88.3% | 76.9% / 84.9% | 33.8% | 49.0% | 39.2% | 93.3% | 100.0% | 100.0% |

## Method workflows and related work

All methods select whole traces subject to the byte cap. Held-out success/failure outcomes are used for evaluation. The logistic method trains on historical labels, and the status-quota methods use recorded statuses available at selection time.

### 1. Random

```mermaid
flowchart LR
  traces["Held-out traces"] --> shuffle["Shuffle with a fixed seed"]
  shuffle --> keep["Keep each trace that fits"]
```

Uniform random sampling is a comparison baseline in trace-sampling studies. Here, the random ordering is followed by a byte-constrained selection pass. [SampleHST-X](https://link.springer.com/article/10.1007/s10922-024-09818-8) · [Project ranking and selection](src/main.py)

### 2. Diversity-aware PCA hybrid

```mermaid
flowchart LR
  history["Historical features"] --> pca["Fit PCA to explain 90% of variance"]
  pca --> novelty["Score held-out reconstruction error"]
  novelty --> shortlist["Shortlist up to 48 novel traces per benchmark"]
  shortlist --> diversity["Rank shortlist by facility-location gain"]
  random["Seeded random pass using up to 20% of cap"] --> keep["Fill remaining space in diversity order, then novelty order"]
  diversity --> keep
```

Sifter motivates ranking traces by how poorly a learned reference represents them. Wei et al. motivate facility location to select representative subsets. The local hybrid combines PCA reconstruction, a random pass, and a diversity ranking. [Sifter](https://www.microsoft.com/en-us/research/publication/sifter-scalable-sampling-for-distributed-traces-without-feature-engineering/) · [Wei et al.](https://proceedings.mlr.press/v37/wei15.html) · [Project diversity ranking](src/extended.py)

### 3. Cluster representatives

```mermaid
flowchart LR
  history["Historical features"] --> fit["Fit 32-cluster MiniBatchKMeans"]
  fit --> groups["Assign held-out traces to benchmark–cluster groups"]
  groups --> first["Select small traces from uncovered groups"]
  first --> fill["Fill remaining space with small traces"]
```

Sculley supplies the clustering method. TracePicker is related work on retaining a broad set of trace types under a storage constraint. The local selector uses the cheapest available example of each uncovered group. [Sculley](https://doi.org/10.1145/1772690.1772862) · [TracePicker](https://doi.org/10.1145/3729351) · [Project cluster selector](src/coverage_experiment.py)

### 4. Logistic-weighted cluster sampling

```mermaid
flowchart LR
  labels["5% of historical outcome labels and numerical features"] --> logistic["Fit logistic regression"]
  logistic --> probability["Predict held-out failure probabilities"]
  history["Historical full features"] --> groups["Fit 32 clusters and group by benchmark"]
  probability --> choose["Pick highest estimated coverage gain per byte"]
  groups --> choose
  choose --> update["Reduce group gain after each pick"]
  update --> choose
  update --> keep["Retained sample"]
```

The local heuristic combines failure prediction with diminishing returns for repeated picks from one group. It draws on budget-constrained coverage optimization. The probability calculation estimates the chance a group still lacks a failure by multiplying the predicted nonfailure probabilities of its selected traces. [Sviridenko](https://thibaut.horel.org/submodularity/papers/sviridenko2004.pdf) · [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [Project cluster selector](src/coverage_experiment.py)

### 5. Cluster representatives with status quota

```mermaid
flowchart LR
  statuses["Observed diagnostic statuses and trace sizes"] --> quota["Use up to 10% of cap for the cheapest trace of each status"]
  groups["Original benchmark–cluster groups"] --> coverage["Pick cheap traces from groups still uncovered"]
  quota --> coverage
  coverage --> fill["Fill remaining space with small traces"]
```

TracePicker allocates quotas across trace types and separately prioritizes anomalous traces. The local adaptation reserves bytes for recorded statuses before choosing cluster representatives. [TracePicker](https://doi.org/10.1145/3729351) · [Replication code](https://github.com/WHU-AISE/TracePicker) · [Project status selector](src/sampling_followup.py)

### 6. Centroid representatives

```mermaid
flowchart LR
  history["Historical features"] --> fit["Fit 32 clusters and retain centroids"]
  fit --> groups["Group held-out traces by benchmark and cluster"]
  groups --> near["Pick the affordable trace closest to each centroid"]
  near --> fill["Fill remaining space with small traces"]
```

The trajectory-aware benchmark subset selection preprint examines centroid-based selection in trajectory embedding space. The local adaptation uses historical centers in engineered feature space and selects archived traces under a byte cap. [Trajectory-Aware Benchmark Subset Selection](https://arxiv.org/abs/2609.24928) · [Project centroid selector](src/sampling_followup.py)

### 7. Transition groups

```mermaid
flowchart LR
  traces["Trace features and spans"] --> edges["Count adjacent tool pairs and normalized error types"]
  edges --> features["Combine normalized feature blocks"]
  features --> fit["Fit 32 clusters on historical traces"]
  fit --> groups["Assign held-out benchmark–cluster groups"]
  groups --> keep["Select small representatives, then fill by size"]
```

Gleaner represents microservice traces with a bag of edges and log semantics. The local adaptation counts consecutive tool calls and normalized span error types to capture aspects of agent behaviour. [Gleaner](https://arxiv.org/abs/2604.16810) · [Project trace features](src/features.py) · [Project transition representation](src/sampling_followup.py)

### 8. Transition groups with status quota

```mermaid
flowchart LR
  features["Tool transitions, error types, and original features"] --> groups["Fit historical clusters and assign held-out groups"]
  statuses["Recorded statuses and trace sizes"] --> quota["Reserve up to 10% of cap for status examples"]
  quota --> coverage["Select small traces from uncovered groups"]
  groups --> coverage
  coverage --> fill["Fill remaining space by size"]
```

This combines Gleaner's motivation for richer trace representations with TracePicker's quota idea. It tests whether transition-based grouping and explicit status coverage work together. [Gleaner](https://arxiv.org/abs/2604.16810) · [TracePicker](https://doi.org/10.1145/3729351) · [Project follow-up runner](src/sampling_followup.py)

### 9. PCA hybrid with fixed quota

```mermaid
flowchart LR
  pca["Rank traces by historical PCA reconstruction error"] --> shortlist["Shortlist up to 96 traces per benchmark"]
  random["Use up to 20% of cap for random traces"] --> pick["Pick shortlist traces by added similarity coverage per byte"]
  shortlist --> pick
  pick --> fill["Fill remaining space in novelty order"]
```

This is the fixed-share control for adaptive PCA. The facility-location step accounts for representatives already selected by the random pass. The greedy gain-per-byte rule draws on the budgeted coverage formulation. [Sifter](https://www.microsoft.com/en-us/research/publication/sifter-scalable-sampling-for-distributed-traces-without-feature-engineering/) · [Wei et al.](https://proceedings.mlr.press/v37/wei15.html) · [Sviridenko](https://thibaut.horel.org/submodularity/papers/sviridenko2004.pdf) · [Project facility selector](src/coverage_experiment.py)

### 10. PCA hybrid with adaptive quota

```mermaid
flowchart LR
  history["Historical reconstruction errors"] --> threshold["Set novelty threshold at the 90th percentile"]
  threshold --> rate["Measure held-out fraction exceeding the threshold"]
  rate --> quota["Set random share between 10% and 40%"]
  quota --> random["Select random traces within that share"]
  shortlist["Up to 96 novel traces per benchmark"] --> pick["Select by added similarity coverage per byte"]
  random --> pick
  pick --> fill["Fill remaining space in novelty order"]
```

SampleHST-X motivates adjusting the allocation between ordinary and unusual traces. The local implementation uses PCA tail scores to increase the novelty share when more traces exceed the historical threshold. [SampleHST-X](https://link.springer.com/article/10.1007/s10922-024-09818-8) · [Project adaptive allocation](src/sampling_followup.py)

## Sources and reproduction

Run `python -X utf8 src/sampling_followup.py` from the repository root. The runner uses the original trace shards and the saved baseline results. [Experiment summary](experiment_summary.md) · [Final runner](src/sampling_followup.py) · [Saved run](results/sampling_followup/experiment.json) · [Original result tables](results/sampling_followup/summary.md)
