# Agent trace sampling experiment

This experiment measured how many failed agent executions each sampling method retained under a fixed storage budget. It implements the global and benchmark-conditioned Isolation Forest methods from the [proposal](COMP3106_Final_Project_Proposal.pdf) and compares them with random sampling, novelty-mode Local Outlier Factor (LOF), PCA reconstruction, logistic self-training, and Label Spreading.

## Data and implementation

- The nine local Parquet shards contained 10,056 sessions from 115 runs across AppWorld, BrowseCompPlus, SWE-bench, and the Tau2 Airline, Retail, and Telecom benchmarks. Each of five seeds (17, 42, 101, 202, 3106) held out 35 run IDs and used the remaining 80 for training. This kept sessions from the same run together. The evaluation sets ranged from 2,753 to 3,190 sessions.
- [Feature extraction](src/features.py) reads the Parquet shards directly. The [preprocessing notebook](src/dataset/preprocessing.ipynb) served as a schema reference and is independent of the runnable experiment.
- Numerical features cover duration, steps, actions, total and maximum tokens, and LLM span count. Context features use benchmark and subset. Behaviour features capture the share of spans with tool requests, adjacent tool-name repetition, finish-reason transitions, the share of spans with errors, and distinct requested tools. The experiment fits median imputation and robust scaling for log-transformed numerical and behavioural inputs, and learns one-hot context encodings from historical rows.
- [The experiment runner](src/main.py) evaluates four global Isolation Forest representations using 150 trees each. The benchmark-conditioned variant fits forests within benchmarks on numerical and behavioural features and ranks held-out traces by historical anomaly-score percentile. LOF uses 35 neighbours and the full feature representation. Self-training ranks by estimated failure probability, starting with about 5% of each historical outcome class and accepting pseudo-labels at confidence above 90%. Across seeds, it started with 343–365 known labels and added 1,312–6,318 pseudo-labels. All methods reserve held-out outcomes for evaluation.
- PCA reconstruction is unsupervised. It retains enough components to explain 90% of the historical variance (seven in every split with all features) and ranks held-out traces by mean squared reconstruction error. Semi-supervised Label Spreading uses the same historical labels as logistic self-training. It spreads labels on a 15-neighbour graph, then ranks held-out traces by the failure probability estimated from historical neighbours. When those neighbours carry no label evidence, it uses the observed historical label prior.
- Trace cost is the UTF-8 byte count of the full compact JSON record, including all spans and the final newline. At 5%, 10%, 20%, and 30% of the held-out pool's bytes, each method traverses its ranking and admits each trace that fits. Within each seed and budget, the byte cap is identical across methods.

## Results

Failure recall divides the number of failed sessions retained by the total number of failed sessions in the held-out pool. Failure precision divides the same numerator by the total number of sessions retained. For example, retaining 20 failed sessions out of 25 retained sessions from a pool with 100 failures gives 20% recall and 80% precision. The recall table reports the mean and population standard deviation across five seeds.

| Method | Recall at 5% | Recall at 10% | Recall at 20% | Recall at 30% |
| --- | ---: | ---: | ---: | ---: |
| Random sampling | 5.0% ± 0.6 pp | 10.3% ± 0.5 pp | 20.1% ± 1.0 pp | 31.0% ± 0.6 pp |
| Global Isolation Forest, numerical | 5.1% ± 2.9 pp | 17.4% ± 11.4 pp | 23.6% ± 9.5 pp | 27.8% ± 10.0 pp |
| Global Isolation Forest, numerical + context | 17.3% ± 8.9 pp | 23.2% ± 11.4 pp | 29.6% ± 11.2 pp | 35.9% ± 9.4 pp |
| Global Isolation Forest, numerical + behaviour | 1.9% ± 0.7 pp | 3.3% ± 0.8 pp | 6.0% ± 1.6 pp | 9.7% ± 1.7 pp |
| Global Isolation Forest, all features | 4.7% ± 3.4 pp | 6.4% ± 3.9 pp | 13.4% ± 9.8 pp | 24.6% ± 11.8 pp |
| Benchmark-conditioned Isolation Forest | 5.3% ± 7.1 pp | 8.6% ± 6.6 pp | 13.7% ± 7.1 pp | 23.2% ± 10.8 pp |
| Local Outlier Factor | **21.1% ± 9.4 pp** | **24.5% ± 9.4 pp** | **31.2% ± 8.3 pp** | **38.2% ± 9.2 pp** |
| Semi-supervised logistic self-training | 7.0% ± 3.7 pp | 11.9% ± 5.7 pp | 20.9% ± 10.1 pp | 30.9% ± 11.5 pp |
| PCA reconstruction | 13.3% ± 5.9 pp | 21.6% ± 7.9 pp | 29.0% ± 9.0 pp | 37.5% ± 5.9 pp |
| Semi-supervised Label Spreading | 18.3% ± 3.2 pp | 23.3% ± 6.4 pp | 30.1% ± 6.9 pp | 35.6% ± 7.3 pp |

- LOF had the highest mean failure recall among the original eight variants at all four budgets. At 5% storage, it retained 21.1% of failures on average, compared with 5.0% for random sampling. At 10% storage, its mean recall ranged from 2.7% on AppWorld to 48.6% on Tau2 Retail. Each benchmark's recall comes from the same global byte budget.
- Global Isolation Forest with numerical and context features had the highest mean failure precision among the Isolation Forest variants at all four budgets. Adding the tested behaviour features to that representation lowered mean failure recall at each budget. On seed 42 at 10% storage, the full-feature forest retained 149 traces and the numerical-plus-context forest retained 396 at nearly identical byte usage.
- Self-training was close to random in aggregate recall at 30% storage (30.9% versus 31.0%) and retained a higher share of failures among its selected traces (70.8% versus 45.4%). At 10% storage, its mean failure recall was 41.5% on AppWorld and 6.6% or lower on each other benchmark.
- Full-feature PCA reconstruction outperformed random sampling in mean failure recall at all four budgets. At 30% storage it came within 0.7 percentage points of LOF (37.5% versus 38.2%). Its mean ranking time was 0.10 seconds per seed, compared with 1.81 seconds for LOF.
- Full-feature Label Spreading improved mean recall and precision over logistic self-training at every budget with the same 343–365 historical labels per seed. At the 10% budget, it raised recall from 11.9% to 23.3% and precision from 69.9% to 81.6%. It took 1.58 seconds per seed to rank traces, compared with 0.67 seconds for self-training.
- All 320 evaluations in the expanded run stayed within their byte caps. Feature extraction and trace sizing took 975 seconds once for the entire run. Ranking times include model preprocessing, fitting, and scoring.

## PCA and Label Spreading feature ablations

The table above reports the full-feature PCA and Label Spreading models. The ablation reran both models with the four representations used for the global Isolation Forest comparison. For each model, the feature sets shared identical run splits, byte caps, and hyperparameters. All Label Spreading variants used the same historical label assignments within a seed. Values below are five-seed means.

| Model | Features | Recall at 5% | Recall at 10% | Recall at 20% | Recall at 30% |
| --- | --- | ---: | ---: | ---: | ---: |
| PCA reconstruction | Numerical | 3.1% | 5.2% | 10.2% | 16.0% |
| PCA reconstruction | Numerical + context | 11.5% | 17.3% | 24.0% | 30.3% |
| PCA reconstruction | Numerical + behaviour | 2.8% | 4.2% | 8.7% | 13.9% |
| PCA reconstruction | All features | **13.3%** | **21.6%** | **29.0%** | **37.5%** |
| Label Spreading | Numerical | **22.1%** | **26.2%** | **33.6%** | **40.4%** |
| Label Spreading | Numerical + context | 19.2% | 22.8% | 28.2% | 35.3% |
| Label Spreading | Numerical + behaviour | 20.7% | 23.8% | 30.9% | 38.0% |
| Label Spreading | All features | 18.3% | 23.3% | 30.1% | 35.6% |

- PCA gained recall from context at every budget. Adding behaviour to numerical features alone lowered recall at every budget. Adding behaviour to numerical plus context increased recall at every budget, from 17.3% to 21.6% at the 10% budget.
- Numerical-only Label Spreading had the highest mean failure recall among all tested methods at every budget. At 10% storage, adding context raised precision from 75.6% to 83.2% while recall fell from 26.2% to 22.8%. Adding behaviour to the numerical-only variant also lowered recall at every budget.
- With context already included, adding behaviour to Label Spreading changed mean failure recall by −0.9 to +1.9 percentage points across budgets.

## Failure precision by storage budget

Each cell is the mean share of retained sessions that failed across the five seeds.

| Method | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| Random sampling | 42.0% | 44.7% | 44.6% | 45.4% |
| Global Isolation Forest, numerical | 69.9% | 70.5% | 70.3% | 63.3% |
| Global Isolation Forest, numerical + context | 83.4% | 82.1% | 76.7% | 71.5% |
| Global Isolation Forest, numerical + behaviour | 69.5% | 67.3% | 59.8% | 54.3% |
| Global Isolation Forest, all features | 69.2% | 69.7% | 64.7% | 64.3% |
| Benchmark-conditioned Isolation Forest | 61.4% | 59.9% | 51.8% | 51.3% |
| Local Outlier Factor | 66.4% | 60.5% | 56.2% | 52.7% |
| Semi-supervised logistic self-training | 66.7% | 69.9% | 70.6% | 70.8% |
| PCA, numerical | 52.2% | 44.2% | 40.4% | 37.9% |
| PCA, numerical + context | 62.8% | 60.0% | 53.4% | 51.7% |
| PCA, numerical + behaviour | 55.2% | 46.9% | 49.0% | 49.5% |
| PCA, all features | 53.1% | 56.0% | 53.2% | 52.2% |
| Label Spreading, numerical | 83.1% | 75.6% | 68.9% | 65.4% |
| Label Spreading, numerical + context | 86.4% | 83.2% | 80.0% | 78.7% |
| Label Spreading, numerical + behaviour | 89.8% | 81.0% | 68.5% | 63.2% |
| Label Spreading, all features | 82.4% | 81.6% | 80.5% | 76.3% |

## Common and unusual traces

Sifter learns a low-dimensional model of common execution behaviour from an unbiased trace stream and samples preferentially from traces the model represents poorly. Our offline PCA experiment uses a related idea. It learns a reference from all historical training traces, including both successes and failures, and ranks held-out traces by reconstruction error. It uses engineered features and a fixed historical split. A high reconstruction error indicates unusual behaviour relative to that reference, and a benchmark failure is a separate outcome. [Sifter paper overview](https://www.microsoft.com/en-us/research/publication/sifter-scalable-sampling-for-distributed-traces-without-feature-engineering/)

The saved results let us measure two forms of coarse diagnostic coverage. Benchmark coverage is the share of benchmarks with at least one held-out failure for which the sample retains at least one failure. Status coverage is the share of observed `error`, `unfinished`, and `limit_reached` statuses for which the sample retains at least one trace. Each cell gives mean benchmark coverage / mean status coverage across the five seeds. [Per-seed metrics](results/experiment.json)

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | 100.0% / 66.7% | 100.0% / 73.3% | 100.0% / 80.0% | 100.0% / 93.3% |
| Full-feature PCA | 86.7% / 73.3% | 93.3% / 80.0% | 96.7% / 86.7% | 96.7% / 86.7% |
| Local Outlier Factor | 93.3% / 53.3% | 96.7% / 66.7% | 100.0% / 80.0% | 100.0% / 80.0% |
| Numerical Label Spreading | 86.7% / 73.3% | 90.0% / 73.3% | 96.7% / 80.0% | 100.0% / 86.7% |

At 10% of bytes, PCA increased failure recall and status coverage over random sampling, while random retained a failure from every benchmark on every seed. Benchmarks and recorded statuses are coarse categories, so this coverage analysis cannot establish how many distinct root causes were retained.

## Hybrid random and novelty sampling

The follow-up compared random sampling, two PCA novelty rankings, and the hybrid version of each ranking. I allocated one fifth of each byte cap to the seeded random ranking and spent the remaining bytes on the highest-ranked novel traces that fit, skipping any already selected. Unused bytes from the random pass went to the novelty pass. Global PCA used all features. Benchmark-conditioned PCA fitted separate preprocessors and PCA models on numerical and behavioural features within each benchmark, then compared reconstruction-error percentiles against each benchmark's historical traces. Benchmarks with fewer than 32 historical traces use the global reference. Both PCA variants retained enough components to explain 90% of historical variance.

The follow-up used the original 10,056 sessions, five run splits, and four byte budgets. All 100 evaluations stayed within their caps and contained unique session IDs. Both hybrid variants respected the random allocation.

Each cell below gives mean failure recall / failure precision across seeds. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | 5.0% / 42.0% | 10.3% / 44.7% | 20.1% / 44.6% | 31.0% / 45.4% |
| Global PCA | **13.3%** / 53.1% | **21.6%** / **56.0%** | 29.0% / **53.2%** | 37.5% / **52.2%** |
| Global hybrid | 11.0% / 52.4% | 21.5% / 53.8% | **29.8%** / 51.9% | **38.3%** / 51.3% |
| Benchmark-conditioned PCA | 2.5% / **53.2%** | 5.1% / 47.5% | 12.8% / 46.4% | 18.3% / 44.8% |
| Benchmark-conditioned hybrid | 3.6% / 50.7% | 5.8% / 45.2% | 12.1% / 42.5% | 20.9% / 44.9% |

Each cell below gives mean benchmark failure coverage / recorded status coverage across seeds. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | **100.0%** / 66.7% | **100.0%** / 73.3% | **100.0%** / 80.0% | **100.0%** / **93.3%** |
| Global PCA | 86.7% / 73.3% | 93.3% / 80.0% | 96.7% / 86.7% | 96.7% / 86.7% |
| Global hybrid | 96.7% / **86.7%** | **100.0%** / **93.3%** | **100.0%** / **93.3%** | **100.0%** / **93.3%** |
| Benchmark-conditioned PCA | 86.7% / 40.0% | **100.0%** / 66.7% | **100.0%** / 80.0% | **100.0%** / **93.3%** |
| Benchmark-conditioned hybrid | **100.0%** / 60.0% | **100.0%** / 73.3% | **100.0%** / 86.7% | **100.0%** / **93.3%** |

The global hybrid improved both coverage measures over global PCA at every budget. At 10% storage, recall held close to global PCA while benchmark coverage rose from 93.3% to 100% and status coverage rose from 80.0% to 93.3%. At 5% storage it traded 2.3 percentage points of recall for broader coverage. Benchmark-conditioned sampling generally covered more benchmarks than global PCA, and both conditioned variants had lower mean recall than random sampling at every budget. The conditioned variants also change the feature representation and the score calibration, so that comparison does not isolate the effect of conditioning alone.

Reproduce with `python -X utf8 src/hybrid.py`. [Follow-up runner](src/hybrid.py) · [Shared byte-budget evaluation](src/main.py) · [Generated metrics](results/hybrid/summary.md) · [Per-seed results and retained session IDs](results/hybrid/experiment.json)

### Performance by benchmark under the shared budget

Each number is the mean share of that benchmark's held-out failures retained across five seeds at a 10% byte cap for the combined pool. Each benchmark competes for the same storage. Bold marks the highest mean within each benchmark.

| Benchmark | Random | Global PCA | Global hybrid | Conditioned PCA | Conditioned hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| AppWorld | 10.7% | **13.0%** | 12.5% | 4.4% | 5.3% |
| BrowseCompPlus | 9.5% | **22.5%** | 20.9% | 5.0% | 6.4% |
| SWE-bench | 13.3% | 11.1% | 10.2% | **19.6%** | 18.9% |
| Tau2 Airline | 9.8% | **87.1%** | 84.0% | 8.5% | 8.1% |
| Tau2 Retail | **11.9%** | 2.4% | 4.7% | 3.2% | 4.5% |
| Tau2 Telecom | **10.0%** | 1.0% | 3.0% | 2.2% | 3.2% |

The global hybrid retained failures from every benchmark at this budget, but its recall still ranged from 3.0% on Tau2 Telecom to 84.0% on Tau2 Airline. Coverage records whether a benchmark has an example, and the per-benchmark recall shows how uneven retention is after that first example.

### Separate storage budgets by benchmark

The separate-budget test reused the five run splits and the same scoring methods. For each benchmark, we restricted each ranking to that benchmark and applied a cap of 5%, 10%, 20%, or 30% of its held-out serialized bytes. The hybrids reserved 20% of each benchmark's cap for the random pass. We then combined the six retained sets for the overall metrics. All 600 benchmark allocations stayed within their caps.

Each cell gives mean failure recall / failure precision across the five seeds. Bold marks the best displayed value for each metric at each budget.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | 6.7% / 46.5% | 11.5% / 45.9% | 21.9% / 45.7% | **32.3%** / 46.1% |
| Global PCA | 10.5% / **64.9%** | 15.1% / **59.2%** | 22.2% / **51.7%** | 28.3% / **49.8%** |
| Global hybrid | **11.2%** / 61.3% | **15.9%** / 56.2% | **23.4%** / 51.1% | 30.9% / 49.3% |
| Conditioned PCA | 4.2% / 51.3% | 6.3% / 48.4% | 11.7% / 46.0% | 19.5% / 45.8% |
| Conditioned hybrid | 5.8% / 49.5% | 8.3% / 45.9% | 15.1% / 45.9% | 21.8% / 45.3% |

At the 10% benchmark-local cap, each cell below gives mean recall / precision within that benchmark. Bold marks the best displayed value for each metric within each benchmark.

| Benchmark | Random | Global PCA | Global hybrid | Conditioned PCA | Conditioned hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| AppWorld | 12.1% / 71.5% | **21.1%** / **83.7%** | 19.4% / 80.7% | 9.9% / 74.7% | 10.1% / 72.7% |
| BrowseCompPlus | 10.5% / 56.5% | **24.9%** / **81.8%** | 23.9% / 77.8% | 4.0% / 62.4% | 6.9% / 56.8% |
| SWE-bench | 13.8% / 9.1% | 26.4% / 18.0% | **29.1%** / 15.6% | 26.2% / **23.6%** | 27.9% / 20.1% |
| Tau2 Airline | **12.3%** / 49.5% | 4.1% / 42.2% | 9.6% / 56.1% | 4.5% / 48.3% | 9.3% / **58.3%** |
| Tau2 Retail | **12.7%** / 42.8% | 2.5% / 44.5% | 6.2% / **46.4%** | 4.1% / 39.0% | 7.1% / 43.3% |
| Tau2 Telecom | **11.6%** / 44.6% | 5.9% / **47.1%** | 7.3% / 46.2% | 5.9% / 42.9% | 7.3% / 43.5% |

Every method retained at least one failure from every benchmark on every seed and budget. The global hybrid covered 86.7%, 93.3%, 93.3%, and 100% of recorded status categories at the four budgets respectively. It tied for the highest status coverage at 5% and 30% and led at 10% and 20%.

For the global hybrid at 10%, moving from the shared cap to benchmark-local caps raised recall on SWE-bench from 10.2% to 29.1% and on Tau2 Telecom from 3.0% to 7.3%. Tau2 Airline recall fell from 84.0% to 9.6%, and overall recall fell from 21.5% to 15.9%. The budget allocation changed how failures were distributed across benchmarks, even though both allocations achieved full benchmark coverage.

Reproduce with `python -X utf8 src/hybrid.py --separate-budgets`. [Shared budget evaluator](src/main.py) · [Aggregate metrics for all budgets](results/hybrid/separate_budgets/summary.md) · [Per-seed and per-benchmark metrics and byte caps](results/hybrid/separate_budgets/experiment.json)

### One-class SVM and Gaussian mixture

Two additional unsupervised models used the same full representation as global PCA, the original five run splits, and the separate benchmark byte caps. The one-class SVM used an RBF kernel, scale-based gamma, and `nu=0.10`. It ranked traces by increasing model score. The Gaussian mixture model used five components with diagonal covariances and three initializations per split. It ranked traces by increasing log likelihood and converged on all five splits. Each model learned from the historical pool, with outcome labels reserved for evaluation. All 840 benchmark allocations stayed within their caps, and the five earlier methods reproduced their retained session IDs.

Each cell gives mean failure recall / failure precision across seeds. The one-class SVM led on both metrics at every budget among the seven methods evaluated with separate benchmark caps.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| One-class SVM | **12.2% / 68.4%** | **19.1% / 67.0%** | **29.1% / 61.4%** | **40.1% / 58.2%** |
| Gaussian mixture | 8.3% / 55.5% | 11.2% / 54.4% | 17.1% / 51.6% | 23.0% / 49.7% |

Both added methods covered every benchmark on every seed and budget. At 10%, the SVM captured 32.6% of Tau2 Retail failures and 36.4% of Tau2 Telecom failures, compared with 6.2% and 7.3% for the global hybrid. Its recorded-status coverage at 5%, 10%, 20%, and 30% was 73.3%, 80.0%, 93.3%, and 93.3%. The global hybrid still covered more recorded statuses at 5%, 10%, and 30%, and tied at 20%. The mixture model had lower mean recall than random sampling at 10%, 20%, and 30%, and higher mean precision at all four budgets. Mean ranking time was 1.56 seconds per seed for the SVM and 0.66 seconds for the mixture, compared with 0.12 seconds for the global hybrid. These results describe one feature representation and one parameter setting per new model.

Reproduce with `python -X utf8 src/novelty.py --separate-budgets`. [Novelty model runner](src/novelty.py) · [Aggregate results for all seven methods](results/novelty/separate_budgets/summary.md) · [Per-seed and per-benchmark results](results/novelty/separate_budgets/experiment.json)

## Matched PCA and Isolation Forest hybrids

This comparison used the original five splits and shared byte caps. Each hybrid used the same random traces within a seed and budget, reserving 20% of the cap for that pass. It filled the remaining bytes using either PCA reconstruction error or Isolation Forest anomaly scores. Both novelty models were fitted globally on historical traces, using either all features or numerical plus context features. The PCA retained 90% of historical variance. Isolation Forest used 150 trees and ranked by the historical anomaly-score percentile. All 100 evaluations stayed within the byte caps. Random sampling and full-feature PCA reproduced the earlier retained session IDs.

Each cell gives mean failure recall / precision across five seeds. Bold marks the highest value for each metric at each budget.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | 5.0% / 42.0% | 10.3% / 44.7% | 20.1% / 44.6% | 31.0% / 45.4% |
| PCA hybrid, all features | 11.0% / 52.4% | 21.5% / 53.8% | 29.8% / 51.9% | **38.3%** / 51.3% |
| Isolation Forest hybrid, all features | 5.2% / 57.9% | 7.6% / 53.6% | 13.0% / 53.2% | 25.6% / 57.7% |
| PCA hybrid, numerical + context | 9.5% / 59.1% | 16.7% / 54.7% | 25.2% / 51.8% | 31.8% / 50.2% |
| Isolation Forest hybrid, numerical + context | **18.8%** / **75.4%** | **24.1%** / **72.4%** | **30.2%** / **67.2%** | 37.2% / **64.2%** |

Each cell gives mean benchmark failure coverage / recorded status coverage. Bold marks the highest value for each metric at each budget, including ties.

| Method | 5% bytes | 10% bytes | 20% bytes | 30% bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | **100.0%** / 66.7% | **100.0%** / 73.3% | **100.0%** / 80.0% | **100.0%** / 93.3% |
| PCA hybrid, all features | 96.7% / **86.7%** | **100.0%** / **93.3%** | **100.0%** / 93.3% | **100.0%** / 93.3% |
| Isolation Forest hybrid, all features | 90.0% / 66.7% | **100.0%** / 73.3% | **100.0%** / 80.0% | **100.0%** / 86.7% |
| PCA hybrid, numerical + context | 96.7% / 73.3% | **100.0%** / **93.3%** | **100.0%** / 93.3% | **100.0%** / 93.3% |
| Isolation Forest hybrid, numerical + context | 90.0% / 60.0% | **100.0%** / 73.3% | **100.0%** / **100.0%** | **100.0%** / **100.0%** |

With identical full features, PCA had higher mean recall and status coverage at every budget. With identical numerical and context features, Isolation Forest had higher mean recall and precision at every budget. Its status coverage overtook PCA at 20% and 30%. At 10%, full-feature PCA covered 93.3% of recorded statuses while numerical-plus-context Isolation Forest covered 73.3%, with both reaching full benchmark coverage. PCA hybrids averaged 0.10–0.12 seconds per seed to rank traces, and Isolation Forest hybrids averaged 0.99–1.03 seconds, including preprocessing.

Reproduce with `python -X utf8 src/hybrid_comparison.py`. [Comparison runner](src/hybrid_comparison.py) · [Generated metrics](results/hybrid_comparison/summary.md) · [Per-seed results and retained session IDs](results/hybrid_comparison/experiment.json)

## Expanded benchmark

This run compared 42 configurations across the same five run splits and four serialized-byte caps, under both shared and benchmark-local allocation. The four new approaches each used numerical-only, numerical plus context, numerical plus behaviour, and full feature representations. Selections for both budget allocations used the same scores. All 1,680 evaluations stayed within their caps.

- **Diversity-aware PCA hybrid.** After the same 20% random pass as the matched PCA hybrid, the novelty pass prioritizes a shortlist of up to 48 high-reconstruction-error traces per benchmark. Greedy facility-location ranking favours candidates that increase the shortlist's coverage in feature space. Remaining traces follow the original PCA order. The shortlist and its distances use held-out features for batch selection. No held-out outcomes enter the ranking. [Facility-location subset selection](https://proceedings.mlr.press/v37/wei15-supp.pdf)
- **ECOD.** The tail scorer uses left, right, and skewness-selected tail probabilities from the historical feature distributions. A pseudocount gives finite scores to held-out observations beyond the historical range. [ECOD paper](https://arxiv.org/abs/2201.00382)
- **5%-label logistic regression.** This supervised control uses the same 343–365 visible historical labels per seed as self-training and Label Spreading. It scores traces by predicted failure probability.
- **Gradient-boosted trees.** Histogram gradient boosting ranks by predicted failure probability and uses all historical outcomes. Its results are a reference for a larger label budget.

### Recall and precision across feature sets

Each cell gives mean failure recall / precision across the five seeds. The tables show all four feature variants for each new approach. The generated reports include all 42 configurations, recall variability, storage use, and ranking time.

#### Shared byte caps

| Method | Features | 5% | 10% | 20% | 30% |
| --- | --- | ---: | ---: | ---: | ---: |
| Diversity hybrid | Numerical | 4.8% / 48.3% | 8.9% / 44.9% | 15.1% / 41.2% | 20.7% / 40.2% |
| Diversity hybrid | Numerical + context | 5.7% / 50.7% | 12.9% / 48.0% | 23.6% / 48.4% | 32.6% / 47.6% |
| Diversity hybrid | Numerical + behaviour | 4.1% / 45.0% | 7.3% / 43.1% | 13.3% / 42.7% | 19.0% / 44.0% |
| Diversity hybrid | All features | 6.1% / 50.5% | 14.2% / 49.2% | 29.5% / 49.6% | 36.2% / 49.4% |
| ECOD | Numerical | 1.7% / 62.4% | 2.5% / 57.7% | 5.6% / 56.3% | 8.3% / 51.3% |
| ECOD | Numerical + context | 1.5% / 61.8% | 2.3% / 61.6% | 4.7% / 56.8% | 7.6% / 53.5% |
| ECOD | Numerical + behaviour | 1.2% / 59.8% | 2.6% / 70.1% | 4.2% / 66.4% | 6.7% / 62.4% |
| ECOD | All features | 1.1% / 68.6% | 2.0% / 67.7% | 3.9% / 72.0% | 6.8% / 64.1% |
| 5%-label logistic | Numerical | 23.0% / 80.3% | 29.8% / 72.9% | 42.5% / 66.1% | 51.5% / 59.4% |
| 5%-label logistic | Numerical + context | 6.4% / 66.4% | 11.6% / 69.2% | 18.0% / 68.6% | 26.8% / 69.2% |
| 5%-label logistic | Numerical + behaviour | 19.4% / 78.2% | 26.1% / 75.6% | 36.0% / 66.4% | 47.1% / 60.5% |
| 5%-label logistic | All features | 8.2% / 74.7% | 12.0% / 73.2% | 18.9% / 72.8% | 27.7% / 71.4% |
| Gradient boosting | Numerical | 21.1% / 97.0% | 23.3% / 92.8% | 29.2% / 87.6% | 35.6% / 84.4% |
| Gradient boosting | Numerical + context | 20.9% / 98.2% | 23.7% / 96.6% | 30.4% / 92.2% | 36.3% / 89.3% |
| Gradient boosting | Numerical + behaviour | 21.4% / 98.0% | 23.8% / 95.4% | 29.4% / 89.8% | 35.8% / 85.3% |
| Gradient boosting | All features | 20.1% / 97.7% | 23.5% / 96.2% | 29.2% / 92.5% | 37.4% / 89.7% |

#### Separate benchmark byte caps

| Method | Features | 5% | 10% | 20% | 30% |
| --- | --- | ---: | ---: | ---: | ---: |
| Diversity hybrid | Numerical | 6.8% / 48.3% | 10.6% / 46.4% | 18.3% / 43.8% | 25.0% / 42.9% |
| Diversity hybrid | Numerical + context | 8.6% / 52.5% | 14.6% / 50.4% | 23.5% / 47.4% | 32.1% / 47.4% |
| Diversity hybrid | Numerical + behaviour | 5.7% / 47.0% | 9.6% / 46.0% | 15.8% / 45.7% | 22.8% / 45.9% |
| Diversity hybrid | All features | 10.8% / 59.1% | 16.2% / 56.1% | 23.8% / 50.7% | 31.4% / 49.0% |
| ECOD | Numerical | 17.0% / 63.5% | 22.3% / 63.7% | 29.1% / 59.7% | 34.3% / 55.8% |
| ECOD | Numerical + context | 16.1% / 66.0% | 20.7% / 66.9% | 28.2% / 61.5% | 33.4% / 57.2% |
| ECOD | Numerical + behaviour | 10.6% / 65.0% | 17.6% / 67.7% | 24.4% / 63.1% | 31.9% / 60.5% |
| ECOD | All features | 8.1% / 61.8% | 10.5% / 57.4% | 21.2% / 62.1% | 27.0% / 59.6% |
| 5%-label logistic | Numerical | 26.9% / 68.0% | 33.6% / 62.7% | 42.0% / 57.2% | 52.6% / 54.1% |
| 5%-label logistic | Numerical + context | 25.5% / 72.1% | 33.6% / 66.7% | 43.8% / 59.6% | 52.2% / 55.2% |
| 5%-label logistic | Numerical + behaviour | 25.5% / 68.0% | 31.6% / 62.3% | 40.4% / 56.7% | 49.3% / 53.5% |
| 5%-label logistic | All features | 27.4% / 76.9% | 34.7% / 68.2% | 44.5% / 61.1% | 53.6% / 57.3% |
| Gradient boosting | Numerical | 22.8% / 80.5% | 26.0% / 72.8% | 33.7% / 64.3% | 41.4% / 59.5% |
| Gradient boosting | Numerical + context | 23.3% / 87.5% | 28.0% / 80.1% | 35.8% / 72.4% | 41.7% / 66.4% |
| Gradient boosting | Numerical + behaviour | 23.1% / 87.5% | 26.5% / 79.6% | 32.8% / 70.2% | 40.1% / 65.1% |
| Gradient boosting | All features | 23.0% / 90.8% | 27.3% / 86.4% | 34.8% / 77.8% | 41.2% / 71.1% |

### Coverage and label-budget comparisons

For a common coverage measure, a 32-cluster MiniBatchKMeans model was fitted on full-feature historical traces in each split. A group is a benchmark and cluster pair. Failure cluster coverage is the share of groups with held-out failures that have at least one retained failure. Redundancy is the share of retained failures beyond the first in each represented group. This proxy depends on cluster granularity and the number of failures retained. It measures similarity in the engineered features. Root-cause labels would be needed to measure diagnostic diversity directly.

At the 10% shared cap, the full-feature diversity hybrid had the highest failure cluster coverage (65.4%). Its matched PCA hybrid covered 63.7%. The diversity pass reduced redundancy from 87.5% to 80.5% and kept status coverage at 93.3%, while overall failure recall fell from 21.5% to 14.2%. At the 10% separate caps, the same diversity pass increased cluster coverage from 61.3% to 65.2% with similar recall (15.9% to 16.2%). The numerical-plus-context Isolation Forest hybrid reached 66.7% cluster coverage under the separate caps.

Numerical-only logistic regression had the highest mean recall at all four shared caps. At 10% it retained 29.8% of failures, compared with 26.2% for numerical-only Label Spreading with the same visible labels. Under separate caps, full-feature self-training led recall at every budget. At 10% it reached 38.4%, compared with 34.7% for full-feature logistic regression. The value of adding pseudo-labels thus depended on the allocation and feature set tested.

Gradient boosting led precision at every budget under both allocations. At 10% the best variant reached 96.6% precision under the shared cap and 86.4% under the separate caps. These comparisons reflect its larger label budget. Full-feature ECOD had 2.0% shared-cap recall and 10.5% separate-cap recall at 10%, compared with 10.3% and 11.5% for random sampling.

Reproduce with `python -X utf8 src/extended.py`. [Benchmark runner](src/extended.py) · [Shared-cap results](results/extended/shared.md) · [Separate-cap results](results/extended/separate.md) · [Per-seed and per-benchmark results, coverage, and retained session IDs](results/extended/experiment.json)

## Coverage follow-up and method references

The follow-up tested whether selecting traces for coverage directly would represent more types of failure under the same storage caps. It reused the original five run splits and 5%, 10%, 20%, and 30% byte budgets. Random sampling provided a baseline, and the saved standard and diversity-aware PCA hybrids and numerical-plus-context Isolation Forest hybrid carried forward the earlier comparisons.

| Method or design choice | Reference, implementation, and reason for testing it |
| --- | --- |
| **PCA reconstruction and random pass** | Las-Casas et al. (2019), *Sifter*, is the trace-sampling precedent for prioritizing traces that a model of common behaviour represents poorly. Our implementation uses scikit-learn PCA on engineered features and a fixed historical split. We kept the existing 90% variance target and 20% random allocation in the PCA variants so the comparison would focus on the selection step. [Sifter](https://www.microsoft.com/en-us/research/publication/sifter-scalable-sampling-for-distributed-traces-without-feature-engineering/) · [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [Local PCA hybrid](src/hybrid.py) |
| **Facility location after the random pass** | Wei, Iyer, and Bilmes (2015) describe facility location for selecting representative subsets. The local variant measures how much a candidate improves the best similarity to any selected trace across the PCA shortlist within each benchmark. It accounts for traces already picked by the random pass and selects only candidates that fit. This tested whether the novelty pass could fill gaps left by the existing sample. [Wei et al.](https://proceedings.mlr.press/v37/wei15.html) · [Earlier diversity selector](src/extended.py) |
| **Facility location per byte, with standard and wider shortlists** | Sviridenko (2004) provides the reference for maximizing a coverage objective under a knapsack constraint. The project uses a simpler greedy heuristic that divides marginal similarity gain by serialized trace bytes. The 48-candidate version tests cost-aware selection with the shortlist held fixed. The 96-candidate version tests whether a wider shortlist helps reach cases missed by the original PCA cutoff. These are local heuristics. Sviridenko's approximation guarantee applies to the algorithm in the paper. [Sviridenko](https://thibaut.horel.org/submodularity/papers/sviridenko2004.pdf) · [Local implementation](src/coverage_experiment.py) |
| **Cluster representatives without labels** | Sculley (2010) introduced mini-batch k-means, which we use through scikit-learn. We reused the expanded benchmark's 32-cluster model and paired each cluster assignment with the benchmark. The local selector picks inexpensive traces from uncovered groups first, then uses the remaining bytes on additional small traces. This tests direct coverage of trace groups, including groups outside the PCA shortlist, without requiring outcome labels. [Sculley](https://doi.org/10.1145/1772690.1772862) · [scikit-learn MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html) · [Local implementation](src/coverage_experiment.py) |
| **Cluster sampling weighted by logistic failure probability** | We reused the earlier scikit-learn logistic regression with numerical features and the same 5% stratified sample of historical labels. This model had the highest mean recall at every shared cap in the expanded benchmark, which made it a useful low-label starting point. The local selector scores each candidate by its predicted failure probability times the estimated chance that its group still lacks a selected failure, divided by trace bytes. It tests whether failure prediction improves coverage when combined with diminishing returns for repeated picks in the same group. [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [Earlier logistic model](src/extended.py) · [Local selector](src/coverage_experiment.py) |

The papers provide the method references. The coverage selectors are implemented in the project runner using scikit-learn estimators and NumPy. The 32-cluster grouping was used for both selection and evaluation by the cluster samplers, so the follow-up also evaluated on a separately fitted 64-cluster grouping. Both groupings use the same existing trace features. Held-out outcomes were used only for evaluation. The logistic variant uses model probabilities as a heuristic for expected coverage. The experiment did not test probability calibration or within-group independence.

At the 10% shared cap, failure coverage on the 32- and 64-cluster groupings was 65.4% and 62.5% for the previous diversity-aware PCA hybrid, 73.0% and 67.0% for the wider byte-aware PCA hybrid, 89.6% and 79.4% for cluster representatives, and 96.3% and 78.5% for logistic-weighted cluster sampling. The two cluster samplers reached 66.7% recorded-status coverage, compared with 93.3% for both PCA hybrids. All 300 evaluations stayed within their byte caps.

Reproduce with `python -X utf8 src/coverage_experiment.py` from the repository root. The runner loads comparison samples from the expanded benchmark's saved results. [Runner](src/coverage_experiment.py) · [Coverage tables](results/coverage/summary.md) · [Per-split results](results/coverage/experiment.json)

### Recent papers for future implementation

These references were identified after the coverage run. The adaptations below are proposed experiments.

| Reference | Implementation idea for agent traces |
| --- | --- |
| **TracePicker** (FSE 2025) | Uses batch quotas to retain a broad and balanced set of trace types and a separate anomaly detector to preserve diagnostic traces. Adapt its quota idea to serialized bytes and benchmark–cluster groups. Test whether reserving part of the cap for rare recorded statuses recovers the status coverage lost by cluster sampling. The quota experiment assumes statuses are available at sampling time. [Paper](https://doi.org/10.1145/3729351) · [Replication code](https://github.com/WHU-AISE/TracePicker) |
| **Gleaner** (2026) | Groups microservice traces using a bag of edges augmented with log semantics and allocates quota for unusual and rare traces. For agent traces, try a sparse representation of adjacent tool-call transitions and normalized error categories. Keep the byte-aware selector fixed to measure the effect of changing the representation. [Paper and author-linked code](https://arxiv.org/abs/2604.16810) |
| **SampleHST-X** (2024) | Uses streaming Half-Space Trees and graph-derived features to detect individual and collective trace anomalies, with storage quotas for normal and anomalous traces. Its adaptive quota is a reference for testing whether the random or novelty share should vary by batch. [Paper](https://link.springer.com/article/10.1007/s10922-024-09818-8) |
| **Trajectory-Aware Benchmark Subset Selection for Cost-Efficient Software Engineering Agent Regression Testing** (2026 preprint) | Compares trajectory embeddings and centroid-based selection to estimate benchmark performance from a smaller set of rerun tasks. The transferable idea is to try selecting centrally located traces within trajectory groups and compare them with the smallest representatives we currently select. The paper evaluates regression-test estimation, while the proposed adaptation would measure archived trace coverage under a byte cap. [Preprint](https://arxiv.org/abs/2609.24928) |

### Sampling workflow

```mermaid
flowchart TD
  input[/"Execution traces in Parquet"/] --> extract["Extract features, recorded status, and JSON byte size"]
  extract --> split["Split by run across five seeds"]
  split -->|"Historical traces"| fit["Fit preprocessing and 32-cluster MiniBatchKMeans"]
  split -->|"Held-out traces"| assign["Assign each trace to a benchmark and cluster group"]
  fit --> assign
  assign --> budget["Apply a shared or per-benchmark byte cap"]
  budget ==> quota["Reserve up to 10% of the cap for the smallest example of each observed diagnostic status"]
  quota ==> cover["Use remaining bytes to pick small traces from uncovered groups"]
  cover ==> fill["Fill remaining space with additional small traces that fit"]
  budget -.-> variants["Compare baseline, transition, centroid, and PCA variants"]
  fill --> evaluate["Measure failure recall and cluster, status, and benchmark coverage"]
  variants --> evaluate
  split -.->|"Held-out outcomes"| evaluate
  evaluate --> report[/"Aggregate results across five splits"/]
```

### Sampling adaptations evaluated

The follow-up retained the original five grouped splits and four serialized-byte caps, using both shared and per-benchmark budgets. The four papers informed specific changes to the local sampler.

- **TracePicker-inspired status quota.** Reserve up to 10% of the cap to select the least expensive example of each observed diagnostic status. Seed the ordinary cluster selector with those picks and let it use any reserve left over. This policy requires the recorded status at selection time.
- **Gleaner-inspired transition groups.** Add counts of adjacent tool-call pairs and normalized span error types. Fit the sparse feature vocabulary on historical traces and normalize the existing features and the new feature block separately before clustering. Compare the transition groups with and without the status quota.
- **SampleHST-X-inspired adaptive allocation.** Use the historical 90th percentile of PCA reconstruction error to estimate the fraction of novel traces in each evaluation pool. Increase the novelty share when more traces exceed that threshold, with the random share bounded between 10% and 40%. Compare with the same selector using a fixed 20% random share.
- **Trajectory-inspired centroid representatives.** Within each original benchmark–cluster group, prioritize the trace nearest the historical centroid that fits. Compare with the size-first cluster policy using the same grouping.

Evaluation uses the original 32- and 64-cluster groupings plus a separate 64-cluster grouping fitted on the augmented transition features. The third grouping checks coverage under a different notion of trace similarity. The experiment also reports failure recall, benchmark coverage, and recorded-status coverage. Outcome labels from held-out traces enter the evaluation. The status-quota policies additionally use recorded status as a selection feature.

### Sampling follow-up results

#### Shared byte caps

Each cell gives mean failure cluster coverage using the original 32-cluster / 64-cluster groupings across five splits. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| Random | 44.9% / 44.9% | 60.2% / 59.9% | 72.0% / 73.4% | 80.8% / 82.0% |
| Diversity-aware PCA hybrid | 55.2% / 50.9% | 65.4% / 62.5% | 79.4% / 77.3% | 85.2% / 82.1% |
| Cluster representatives | 87.1% / 70.2% | 89.6% / 79.4% | 93.4% / 87.1% | 97.2% / 92.3% |
| Logistic-weighted cluster sampling | **93.2%** / 68.6% | **96.3%** / 78.5% | **99.6%** / 87.3% | **100.0%** / 92.2% |
| Cluster representatives + status quota | 87.1% / 70.5% | 89.6% / 79.0% | 93.4% / 86.8% | 97.2% / **92.6%** |
| Centroid representatives | 86.3% / **74.0%** | 92.1% / **83.9%** | 96.3% / **89.4%** | 98.4% / **92.6%** |
| Transition groups | 72.1% / 69.2% | 79.5% / 77.5% | 86.7% / 86.2% | 94.0% / 91.6% |
| Transition groups + status quota | 71.7% / 69.8% | 80.0% / 77.8% | 87.2% / 86.2% | 93.6% / 92.0% |
| PCA hybrid, fixed quota | 68.8% / 61.3% | 73.0% / 67.0% | 80.5% / 76.6% | 85.8% / 83.3% |
| PCA hybrid, adaptive quota | 68.8% / 61.3% | 73.3% / 66.4% | 82.1% / 75.7% | 86.9% / 82.6% |

Each cell gives mean failure recall / recorded-status coverage across five splits. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| Random | 5.0% / 66.7% | 10.3% / 73.3% | 20.1% / 80.0% | 31.0% / 93.3% |
| Diversity-aware PCA hybrid | 6.1% / 86.7% | 14.2% / 93.3% | 29.5% / 93.3% | 36.2% / 93.3% |
| Cluster representatives | 47.0% / 66.7% | 62.3% / 66.7% | 75.1% / 80.0% | 82.3% / 86.7% |
| Logistic-weighted cluster sampling | 14.4% / 66.7% | 21.2% / 66.7% | 32.4% / 73.3% | 41.4% / 80.0% |
| Cluster representatives + status quota | 46.6% / **100.0%** | 62.1% / **100.0%** | 75.1% / **100.0%** | 82.3% / **100.0%** |
| Centroid representatives | 44.4% / 66.7% | 60.9% / 66.7% | 75.0% / 80.0% | 82.1% / 86.7% |
| Transition groups | **47.5%** / 66.7% | **62.5%** / 66.7% | **75.2%** / 80.0% | **82.4%** / 86.7% |
| Transition groups + status quota | 47.1% / **100.0%** | 62.3% / **100.0%** | **75.2%** / **100.0%** | **82.4%** / **100.0%** |
| PCA hybrid, fixed quota | 10.2% / 93.3% | 15.9% / 93.3% | 27.8% / 93.3% | 36.7% / 93.3% |
| PCA hybrid, adaptive quota | 10.4% / 93.3% | 16.2% / 93.3% | 28.3% / 93.3% | 38.0% / 93.3% |

#### Separate benchmark byte caps

Each cell gives mean failure cluster coverage using the original 32-cluster / 64-cluster groupings across five splits. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| Random | 51.7% / 49.2% | 63.1% / 61.6% | 74.6% / 76.0% | 82.1% / 83.0% |
| Diversity-aware PCA hybrid | 55.9% / 51.6% | 65.2% / 63.3% | 72.3% / 73.5% | 78.7% / 78.2% |
| Cluster representatives | 69.6% / 58.0% | 76.9% / 68.3% | 84.1% / 79.5% | 90.9% / 87.8% |
| Logistic-weighted cluster sampling | **80.3%** / **61.7%** | **89.8%** / **71.5%** | **96.2%** / **83.1%** | **97.9%** / **90.0%** |
| Cluster representatives + status quota | 70.0% / 58.3% | 77.3% / 68.6% | 84.6% / 79.8% | 90.9% / 87.8% |
| Centroid representatives | 71.4% / 61.0% | 79.0% / 70.4% | 88.3% / 81.6% | 93.5% / 89.9% |
| Transition groups | 58.8% / 55.8% | 67.3% / 69.0% | 74.8% / 79.9% | 81.7% / 86.6% |
| Transition groups + status quota | 59.2% / 56.1% | 67.7% / 69.3% | 74.8% / 80.2% | 81.7% / 86.6% |
| PCA hybrid, fixed quota | 63.4% / 58.9% | 68.9% / 67.5% | 77.5% / 76.2% | 82.0% / 80.4% |
| PCA hybrid, adaptive quota | 61.7% / 57.1% | 69.8% / 67.0% | 77.4% / 76.9% | 81.2% / 79.8% |

Each cell gives mean failure recall / recorded-status coverage across five splits. Bold marks the highest displayed value for each metric at that budget, including ties.

| Method | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| Random | 6.7% / 66.7% | 11.5% / 73.3% | 21.9% / 80.0% | 32.3% / 93.3% |
| Diversity-aware PCA hybrid | 10.8% / 86.7% | 16.2% / 93.3% | 23.8% / 93.3% | 31.4% / **100.0%** |
| Cluster representatives | 40.2% / 73.3% | 51.5% / 86.7% | 64.9% / 86.7% | 74.2% / 86.7% |
| Logistic-weighted cluster sampling | 14.3% / 73.3% | 19.8% / 80.0% | 30.9% / 80.0% | 40.7% / 80.0% |
| Cluster representatives + status quota | 40.2% / **93.3%** | 51.5% / **100.0%** | 64.8% / **100.0%** | 74.1% / **100.0%** |
| Centroid representatives | 36.2% / 66.7% | 49.8% / 86.7% | 64.2% / 86.7% | 73.5% / 86.7% |
| Transition groups | **41.6%** / 73.3% | **52.6%** / 86.7% | **65.6%** / 86.7% | **74.6%** / 86.7% |
| Transition groups + status quota | **41.6%** / **93.3%** | **52.6%** / **100.0%** | 65.5% / **100.0%** | **74.6%** / **100.0%** |
| PCA hybrid, fixed quota | 13.3% / 86.7% | 18.5% / 93.3% | 26.1% / 93.3% | 33.1% / **100.0%** |
| PCA hybrid, adaptive quota | 13.6% / 86.7% | 19.0% / 93.3% | 26.6% / 93.3% | 33.8% / 93.3% |

At the 10% shared cap, the status quota raised recorded-status coverage from 66.7% to 100%, with 32-cluster failure coverage at 89.6% for both variants and recall changing from 62.3% to 62.1%. It reached 100% status coverage at every shared cap. Centroid selection improved failure coverage from 79.4% to 83.9% on the original 64-cluster grouping, with 60.9% recall and 66.7% recorded-status coverage.

Transition groups plus the status quota reached 86.4% all-trace coverage on the 64-cluster transition grouping, compared with 83.3% for the status quota with the original grouping. On the original 32-cluster grouping, failure coverage dropped from 89.6% to 80.0%. The fixed and adaptive PCA quotas gave similar coverage, and the adaptive variant did not consistently improve it across budgets. All 400 evaluations respected their byte caps.

Reproduce with `python -X utf8 src/sampling_followup.py`. [Runner](src/sampling_followup.py) · [Aggregate results](results/sampling_followup/summary.md) · [Per-split results](results/sampling_followup/experiment.json)

## Interpretation and reproduction

Failure outcomes and the recorded `error`, `unfinished`, and `limit_reached` statuses serve as proxies for diagnostic usefulness. Task context uses structured benchmark metadata. Tool requests describe model behaviour, and the trace spans capture only the available LLM interactions. The byte counts represent uncompressed JSON Lines storage. The self-training label sample is a class-stratified simulation of limited annotation. The recall differences are descriptive across five splits of one dataset.

Run `python -X utf8 src/main.py` from the repository root after installing the [requirements](requirements.txt). The [generated summary](results/summary.md) has precision, storage, and ranking time for every budget. The [raw results](results/experiment.json) include per-seed and per-benchmark metrics, status recall, training-label counts, and retained session IDs.
