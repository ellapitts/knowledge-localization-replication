# Does Localization Inform Editing? A Replication on GPT2-XL

Code, data, results, and figures for my CS6140 (Machine Learning, Northeastern University, Fall 2026) final project. The project replicates the main analysis of Hase et al. (2023) on GPT2-XL: does causal tracing predict which layer a ROME edit works best at?

The written report is not included here. This repository holds everything needed to check or rerun the numbers in it.

## Main result

| Measure | Value |
|---|---|
| Facts / facts with defined tracing / edits analyzed | 80 / 74 / 1,036 |
| R² of rewrite score, edit layer only | 0.745 |
| R² of rewrite score, tracing only | 0.056 |
| R² of rewrite score, layer + tracing | 0.748 (gain +0.003) |
| F-test for adding tracing | F = 0.87, df = (14, 1008), p = 0.59 |
| Held-out R² (5-fold by fact, repeated 20 times), layer vs. layer + tracing | 0.737 vs. 0.721 (gain −0.016; 0 of 20 splits positive) |
| Permutation p for in-sample gain | 0.46 |
| Bootstrap 95% CI for held-out gain | [−0.161, 0.001] |
| Tracing-chosen layer vs. fixed layer 17, rewrite score | −0.020 [−0.050, −0.002] |

All values come from [`results/analysis/key_numbers.json`](results/analysis/key_numbers.json).

## What is in this repository

```
notebooks/
  0_checkpoint_smoketest.ipynb       Setup and small test run (Colab, T4 GPU)
  1_fullrun_rome_and_tracing.ipynb   Full run: causal tracing + ROME at 14 layers for 80 facts (Colab, T4 GPU)
  2_analysis_and_figures.ipynb       Regressions, held-out tests, bootstrap, permutation, all figures and tables (Kaggle, CPU)
  3_hand_checks.ipynb                Checks A-E below (Kaggle, GPU)
results/
  fullrun/                           Raw outputs of notebook 1
    config.json                      Locked settings (model, seed, relations, fact IDs, layers, noise, window)
    facts.csv                        The 80 CounterFact facts used
    context_templates.json           ROME context templates generated during the run
    tracing_effects.csv              Tracing effect per fact per layer
    trace_summary.csv                Tracing peak and blur strength per fact
    traces/case*_mlp.npz             Full tracing grids (token x layer) per fact
    rome_scores.csv                  One row per edit attempt (status "ok" or "error")
    rome_prompt_probs.csv            Probabilities for each prompt before and after each edit
    merged.csv                       Tracing joined to edit scores; input to notebook 2
    logs/                            ROME logs and error traces (all errors are CUDA out-of-memory
                                     on first attempts; every edit later finished, 1,120 "ok" rows = 80 x 14)
  analysis/
    key_numbers.json                 Every headline number in the report
    tables/table1-11*.csv            Tables behind each figure
figures/
  fig1-fig10*.png                    All report figures
hand_checks/
  checkA-E*                          Outputs of notebook 3
```

## Figures

| File | Shows |
|---|---|
| `fig1_scores_and_tracing_by_layer.png` | Rewrite, paraphrase, and neighborhood scores by edit layer; median tracing curve |
| `fig2_tracing_peak_histogram.png` | Where each fact's tracing peaks, with ROME's default layer 17 marked |
| `fig3_paraphrase.png` | Paraphrase scores by relation and agreement between the two paraphrase prompts |
| `fig4_blur_strength.png` | How much of the true-answer probability the noise removed, per fact |
| `fig5_rewrite_vs_tracing_by_layer.png` | Rewrite score vs. tracing effect, one panel per layer |
| `fig6_r2_vs_paper.png` | R² of each model next to the values reported by Hase et al. |
| `fig7_heldout.png` | Held-out R² (5 folds by fact, repeated 20 times) |
| `fig8_permutation_and_bootstrap.png` | Permutation null and bootstrap distribution of the gain from tracing |
| `fig9_per_relation.png` | The main analysis repeated for each of the four relations |
| `fig10_robustness.png` | Ten variations of the analysis (e.g. without layer 47, strong-blur facts only, other outcome scores) |

## Hand checks

| Check | What it tests | File |
|---|---|---|
| A | Which paraphrase prompts the scoring code actually uses | `checkA_paraphrase_code_lines.txt` |
| B | Four facts (1238, 231, 947, 279) edited at layer 17, predictions read before and after | `checkB_hand_check.csv` |
| C | Edits at layer 47 vs. 17 (weight change, gradient size) to explain why layer 47 edits do nothing | `checkC_layer47_edits.csv`, `checkC_gradients.csv` |
| D | Same edits on Colab and Kaggle give the same scores | `checkD_platform_edits.csv` |
| E | Rerunning tracing reproduces the saved tracing values | `checkE_tracing.csv` |

## How to reproduce

1. Open `notebooks/1_fullrun_rome_and_tracing.ipynb` in Google Colab with a T4 GPU. It clones [google/belief-localization](https://github.com/google/belief-localization) and pins it to commit [`0886d8d`](https://github.com/google/belief-localization/commit/0886d8d6b99905a23e0d726b730f68fa4eca519e). It then replaces the original authors' hard-coded paths with Colab paths. No other code changes are made.
2. The repo's loaders download CounterFact and the GPT2-XL Wikipedia covariance statistics from the ROME project server (`https://rome.baulab.info`). GPT2-XL is downloaded from Hugging Face. No account or API key is needed.
3. Settings (in `results/fullrun/config.json`): GPT2-XL, seed 0, relations P176, P103, P37, P178, 20 facts each, ROME at layers 0, 4, 8, 12, 16, 17, 20, 24, 28, 32, 36, 40, 44, 47 (0-based), MLP-only tracing with window 10 and noise 0.1 (the GPT2-XL settings from Hase et al., Appendix C).
4. Run `notebooks/2_analysis_and_figures.ipynb` on the `results/fullrun/` folder to rebuild every table, figure, and `key_numbers.json`.
5. `notebooks/3_hand_checks.ipynb` reruns the checks.

The notebooks contain paths for Colab (`/content/...`) and Kaggle (`/kaggle/...`). Change these if you run elsewhere.

## Data and code sources

- **Dataset: CounterFact** (Meng et al., 2022), built from ParaRel (Elazar et al., 2021) facts, which come from Wikidata via LAMA/T-REx. Downloaded from the ROME project server at <https://rome.baulab.info/data/dsets/counterfact.json>, as loaded by the ROME code. Project page: <https://rome.baulab.info/>. Code and dataset loader: <https://github.com/kmeng01/rome> (MIT License).
- **Model: GPT2-XL** (Radford et al., 2019), 1.5B parameters. <https://huggingface.co/openai-community/gpt2-xl>, revision `15ea56dee5df4983c59b2538573817e1667135e2`.
- **Code for tracing and editing:** <https://github.com/google/belief-localization> (Apache-2.0), the official code for Hase et al. (2023). It includes ROME from Meng et al. (2022). It is cloned at run time and not copied into this repository.
- **ROME covariance statistics:** precomputed second-moment statistics of GPT2-XL MLP keys on Wikipedia text, from the ROME project server (`wikipedia_stats/transformer.h.{layer}.mlp.c_proj_float32_mom2_100000.npz`).
- **Libraries:** PyTorch, Hugging Face Transformers (Wolf et al., 2020), NumPy, pandas, SciPy, matplotlib.

## References

- Hase, P., Bansal, M., Kim, B., and Ghandeharioun, A. (2023). Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models. *NeurIPS 2023*. [arXiv:2301.04213](https://arxiv.org/abs/2301.04213)
- Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. *NeurIPS 2022*. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
- Meng, K., Sen Sharma, A., Andonian, A., Belinkov, Y., and Bau, D. (2023). Mass-Editing Memory in a Transformer. *ICLR 2023*. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229)
- Elazar, Y., Kassner, N., Ravfogel, S., Ravichander, A., Hovy, E., Schütze, H., and Goldberg, Y. (2021). Measuring and Improving Consistency in Pretrained Language Models. *TACL*, 9, 1012–1031.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI technical report.
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020: System Demonstrations*.
- Zhang, F., and Nanda, N. (2024). Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. *ICLR 2024*. [arXiv:2309.16042](https://arxiv.org/abs/2309.16042)

BibTeX for these and for this repository is in [`CITATIONS.bib`](CITATIONS.bib).

## License

My own code, results, and figures are under the MIT License (see `LICENSE`). The belief-localization code (Apache-2.0) and the ROME code and CounterFact data (MIT) keep their own licenses. GPT2-XL is released by OpenAI under the MIT license listed on its Hugging Face model card.
