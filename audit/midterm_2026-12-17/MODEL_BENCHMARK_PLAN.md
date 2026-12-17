**Proposed minimum distinct-model comparison — not implemented or evaluated**

The existing work compares six circuit instantiations of one Shiu LIF model. Retain that experiment and its negative selection. A separate Phase 2 sensorimotor approximation benchmark can compare four computational model families without introducing reward learning, plasticity, brain–body coupling, or Phase 3.

Use C0 as the reference generator, not as one of four purportedly independent competitors. Its zero error against itself is a consistency check. Keep C4 as the existing LIF competitor; add the following three models in separate modules and output directories. No new model has results in this audit.

| Competitor | Dynamics and interpretation | What differs scientifically | Calibration and limitations |
|---|---|---|---|
| Existing C4 Shiu LIF | Fixed signed v630 connections; membrane/synaptic state, thresholds, resets and refractory periods | Event-based recurrent spiking circuit | Keep all original parameters and inputs unchanged. It already fails the original reduction acceptance rule. |
| Nonlinear recurrent firing-rate network | A sparse v630-derived circuit with continuous rates, explicit time constants, inhibitory/excitatory coupling, and a saturating transfer function | Tests whether continuous population activity preserves the sensorimotor response without individual spikes | Fit only a small, predeclared set of gains/time constants on calibration trials; document graph normalization and rate units. A Wilson–Cowan-inspired extension, not a reproduction of their original two-population model. |
| Stable linear dynamical system | State-space filter `x[t+1] = A x[t] + B u[t]`; linear output prediction `y[t] = C x[t] + d` | Tests whether linear temporal propagation suffices; no thresholds, spikes or nonlinear recurrent transfer | Use a low-dimensional stable state and regularization; select state dimension using calibration-only validation. Declare any nonnegative output projection before evaluation; inspect raw negative predictions as a limitation. |
| Stimulus-driven Poisson GLM | Lagged external pulse features with a log-link predict each output neuron’s expected bin count | Statistical encoding model rather than a mechanistic circuit; nonlinear input-output count likelihood without hidden recurrent neural states | Regularization and temporal basis selected on calibration only. For the minimum version, exclude observed neural-history features entirely, preventing teacher forcing at test time. Fit with at least two stimulus modalities represented in calibration. |

Nonlinear firing-rate dynamics have a well-established scientific basis ([Wilson and Cowan, 1972](https://www.sciencedirect.com/science/article/pii/S0006349572860685)). Point-process encoding models relate filtered stimuli to spike probabilities ([Neuronal Dynamics, encoding models](https://neuronaldynamics.epfl.ch/online/Ch11.S2.html), discussing Pillow et al.). These references motivate model families; they do not supply FlyJackpot validation.

**One common task and data contract**

Predict the two v630 MN9 neurons’ responses to the same externally supplied sugar/water pulse schedules, using the unchanged C0 outputs as computational targets. Report whole-trial firing rates and expected counts in the same 20 ms bins. Use exact original IDs `720575940660219265` and `720575940645521262`. The scientific question is whether simpler dynamics preserve feeding-related sensorimotor responses. It is not a test of reward learning or biological generalization.

The proposed primary target has two neurons × 50 bins per one-second trial. This is deliberately separate from the existing 16,716-neuron evaluation. Preserve and report the existing whole-population results. A model producing only MN9 outputs cannot be advertised as a validated whole-circuit replacement or as passing the original coverage/core acceptance requirements.

Give every competitor the same exogenous pulse arrays. C0 may generate those arrays, but no reference-brain spikes, boundary activity, future output bins or states may become candidate inputs. Define causal filtering identically: a model at time t may only access pulses already delivered. Preserve original v630 sign conventions; any population aggregation must be documented. Version 783 is excluded from functional joins.

**A new split is necessary**

The existing water160 and sugar200 results have been inspected. They remain held-out for the original frozen reduction experiment, but cannot provide a pristine test for newly designed models. Keep their labels unchanged in the old results and mark them as historical diagnostics for the new study.

Before implementing or fitting alternatives, write a separate benchmark specification listing stimulus conditions, exact seed allocations, output definitions, tuning budget and metrics. Suggested initial scale: 30 calibration trials, 15 calibration-validation trials, and 15 locked test trials, with five test trials per chosen condition. Use nonoverlapping seeds outside the existing 0/1/2, 10, and 11/12/13 sets; keep all bins from a trial in one split. The counts are a proposed exploratory budget, not a power calculation or a promise of adequate precision. Include sugar and water in calibration if fitting modality-specific stimulus coefficients; reserve new seeds and, if scientifically intended, an additional stimulus frequency for extrapolation. Verify all IDs and allowed stimulus frequencies before freezing the plan.

Freeze models and hyperparameters before producing or inspecting new test targets. Save a dated protocol and hashes. Do not select a model, transfer function, dimension, or stopping point by inspecting locked test errors. Fit scalers and regularization using calibration data only. Synthetic C0 trials remain computational samples from the same biological connectome.

**Evaluation methods shared by all four**

| Method | Common measurements | Reporting rules |
|---|---|---|
| Output fidelity | Per-MN9 whole-trial rate MAE/RMSE; 20 ms bin-count MAE/RMSE; integrated count bias | Report both cells, including silent targets; report per-condition/per-trial results and zero-response failures. Aggregate across computational trials, not time bins as independent replicates. |
| Generalization and uncertainty | Frozen test conditions/seeds; trial-level intervals and paired differences under identical stimulus arrays | Show all five test trials per condition and uncertainty; n=5 remains exploratory. No biological significance claim. |
| Computational cost | Initialization, compilation, inference, training wall time and peak RSS; inference speedup versus C0 | Same hardware, serial trials, documented cache state; training cost separate. Repeat timing enough to characterize variability. |

The original onset threshold is 5 ms, while 20 ms output bins are coarser. Do not apply a claimed 5 ms pass/fail to those binned predictions. Keep the existing LIF onset results intact. If precise onset is essential for the new benchmark, predefine a finer common temporal representation and onset definition for every model before fitting; otherwise state that the new benchmark tests rate/bin fidelity only. Do not relax or replace the old acceptance rule.

Add a constant calibration-mean or zero-response predictor as a diagnostic sanity baseline, not a fifth sophisticated model. A sophisticated candidate should be interpreted against that baseline, especially where targets are silent.

**Minimum completion evidence**

Four runnable, separately identified implementations; one frozen protocol; split manifests and hashes; all calibration and test predictions; metric computation code; one table with four measured rows; resource measurements; and documented failures. No placeholder values or expected outcomes count as experiments. If any alternative fails, report its failure instead of retuning on test data. Satisfaction of the university’s precise model-definition rubric still belongs to the instructor; the current labels alone do not establish compliance.

Bennett, Springer and Jiang are scientifically relevant related work, but their learning/conditioning tasks differ from the current fixed-weight sensorimotor task. Implementing them as a last-minute comparison would require a new common learning dataset and protocol, would be more work, and would cross the current Phase 2 scope. Merely listing those papers does not meet the four-model experimental requirement.
