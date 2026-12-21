# Mushroom Body assay evidence

**Synthetic activation demonstrated. Odor pathway NO-GO.** All 242 planned trials completed: two frozen references, 60 calibration trials and 180 held-out trials. All 112 direct controls produced the intended target spike on the next tick for every delivered pulse. All 14 blank and sham runs stayed silent. Both visual controls left the MB core silent. Direct PPL101 and DPM stimulation evoked MBON spikes, while direct ALPN, KC, APL, PAM and MBON stimulation could remain confined to the stimulated class.

All trials use the 127,400-neuron, 14,687,178-edge C0 graph and 0.1 ms integration step. The [frozen protocol](assay_protocol.json) fixes 42 conditions, target IDs, type and side, two calibration seeds and five separate held-out seeds. The synthetic window is 200–600 ms in a 1 s trial. Synthetic inputs add a 68.75 mV voltage kick at the synapses slot and retain the original target refractory guard. The two odor labels encode a partial receptor pattern with an assumed cross-drive. Neither model input has a concentration unit. The reference taste trials retain upstream Poisson drive and its target refractory rule. [Or42b/DM1 and Or92a/VA2 assignment](https://www.nature.com/articles/nature07983) · [Ligand response measurements](https://doi.org/10.1111/ejn.70036)

The v630 manifest includes 68 DM1 ORNs, 67 VA2 ORNs, and one annotated PN of each type per side. The protocol verifies ipsilateral ORN→PN and PN→KC edges for each type. PAM01, PAM11, PPL101, MBON01, MBON07 and MBON11 compartment labels are published type-level assignments applied to exact annotation labels. Functional transfer across animals remains unvalidated. C0 itself uses point neurons. [MB anatomy and types](https://doi.org/10.7554/eLife.62576)

Both frozen positive taste trials matched exact pulse and spike-ID/tick hashes. Sugar100 seed 0 produced 9,609 total spikes and 122 MN9 spikes. Water160 seed 11 produced 5,578 total spikes and 10 MN9 spikes. The KC, PAM, PPL1, APL, DPM and MBON groups produced zero spikes in both cases. In 63 sampled cells, frozen water moved a KCab-s from −52 to −49.44 mV, a KCg-s3 to −50.43 mV and one APL to −51.80 mV. Those peaks stayed below the −45 mV threshold. Sampled sugar responses included PPL101 at −51.91 mV and MBON01 at −51.96 mV. The measured traces show subthreshold recruitment in some silent cells. They do not establish how many unmonitored cells received input.

The 20, 50 and 100 Hz synthetic calibration runs recruited about 63% of KCs even at the lowest dose. The reviewed PNs fired and the two separate PN bypasses also recruited KCs and MBONs. At 20 Hz on seed 31101, DM1 and VA2 produced 181,527 and 182,593 total spikes after the drive ended. Both had spikes at tick 9,999, the last measured tick. Each unilateral and bilateral condition showed similarly broad recruitment in held-out seeds (63.25–63.45% KCs on average). Turner et al. observed odor responses in 6 ± 5% of sampled KCs and 59 ± 14% of sampled PNs. Their animals, firing criterion and response window differ from this model's one-spike screen, so the numbers supply context for sparsity. The KC physiology DOI in the frozen protocol metadata contains a citation typo. [Turner et al., Figure 2 and Results](https://doi.org/10.1152/jn.01283.2007)

| Held-out condition | KC responder fraction | MBON responder fraction | Mean spikes in 400 ms recovery, full C0 |
| --- | ---: | ---: | ---: |
| Ethyl propionate pattern | 63.47% | 66.60% | 182,000 |
| Ethyl propionate identity shuffle | 63.46% | 68.04% | 182,164 |
| Ethyl propionate APL off | 93.97% | 94.85% | 263,768 |
| 2,3-butanedione pattern | 63.74% | 67.63% | 182,160 |
| 2,3-butanedione identity shuffle | 63.32% | 68.45% | 182,382 |
| 2,3-butanedione APL off | 93.97% | 94.64% | 263,541 |

Cognate PN rates exceeded matched identity shuffles by 31.5–52.0 Hz across the two sides and patterns, and each paired 95% interval excluded zero. The ethyl propionate fixture for seed 31201 also matched the independent monolithic replay at all 356,160 spikes. The intact KC patterns had 0.986–0.989 cross-odor Jaccard overlap. The held-out KC pattern separation against fixed calibration templates was small (mean Jaccard difference 0.00252, 95% CI [0.00144, 0.00359]). The MBON difference was 0.00573, 95% CI [−0.01499, 0.02646]. The MBON advantage over identity shuffle also crossed zero. Substantial recruitment and recovery firing persisted after shuffle, so controllability and PN preference do not establish odor-selective MBON coding.

With matched pulse streams, silencing all APL outputs increased KC stimulus-window firing by 32.84–33.11 Hz per cell, with both paired intervals above zero. KC cross-odor overlap increased by 0.01206 (95% CI [0.01045, 0.01367]). This direction agrees with the role of APL feedback in sparseness experiments. Turning off negative input to the reviewed DM1 PNs raised their mean rates by 27.5–34 Hz but changed KC population rate by only +0.39 Hz per cell. Halving reviewed DM1 PN→KC weights reduced KC population rate by 1.92 Hz per cell and left ~62% of KCs responsive. Neither explicit sensitivity variant removed firing through the final recovery tick. No variant was substituted into the baseline. [APL perturbation physiology](https://pmc.ncbi.nlm.nih.gov/articles/PMC4000970/)

Reproduce the trials and regenerate the statistics and plots from the saved recordings:

```bash
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python -m src.phase31.assay_run --split all
MPLCONFIGDIR=.cache/matplotlib configs/neural/.venv/bin/python -m src.phase31.assay_report
.venv/bin/python -m pytest -q tests/test_phase31_assays.py
```

The raw local `results/local/phase31_assays` recordings include every spike, every requested and delivered pulse, and 0.1 ms voltage and synaptic `g` traces for 63 predefined cells. Scheduled signed arrivals are reconstructed independently from delayed source spikes and exact synaptic weights. Effective `g` comes from Brian and includes refractory and reset effects. [Trial hashes and dose](assay_trials.csv) · [Population, type and side results](assay_populations.csv.gz) · [Trace extrema and signed input](assay_traces.csv.gz) · [Paired screening statistics and every silent condition](assay_results.json) · [Recorded raster and voltage](assay_activity.png) · [Recovery activity](assay_recovery.png)
