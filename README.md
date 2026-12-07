# M-FIS: Cross-Modal Fuzziness-Guided Instance Selection

Reproducibility repository for the paper
**"Cross-Modal Fuzziness-Guided Instance Selection for Data-Efficient Learning with Multimodal
Foundation Models"** (M. Manshah, R. Aamir Raza).

M-FIS extends fuzziness-based instance selection to multimodal foundation-model representations.
It scores each paired image–text sample in the frozen embedding space of a CLIP model by entropy,
margin, and boundary fuzziness together with a cross-modal fuzziness term (the Jensen–Shannon
divergence between the image-only and text-only membership vectors), retains a diversified
medium-fuzziness band, and allocates the budget across classes with a rebalancing rule (λ = 0.25).

## Main findings (leakage-free protocol)

- With 30% of the training data, M-FIS retains 96.5–96.7% of the full-data macro-F1 of an SVM probe.
- On the imbalanced benchmarks (CrisisMMD, MM-IMDb), M-FIS improves macro-F1 over random sampling
  by 0.04–0.10 for the random forest, LightGBM, and XGBoost (Holm-corrected).
- Controlled ablations show that the gains stem from the class-rebalanced allocation: random
  selection under the same allocation (Random+λ) performs on par with M-FIS, the cross-modal term
  has no measurable effect, and retaining the medium band is significantly better than retaining
  the most confident samples for linear probes.

## Repository contents

- `results/<dataset>/<dataset>_leakfree_raw.csv` — every run (seed × budget × method × classifier).
- `results/<dataset>/<dataset>_leakfree_results.xlsx` — raw runs, per-budget mean/std summaries,
  and paired statistics (95% CI, Cohen's dz, Wilcoxon, paired t, Holm) for each contrast.
- `results/all_means.csv`, `results/all_contrasts_holm.csv` — pooled means and the Holm-corrected
  contrasts across all 21 dataset–classifier pairs (source of Tables 3–5 and Table S2).
- `results/<dataset>/<dataset>_noise_results.xlsx` — label-noise study (Table S3, Figure S1).
- `figures/` — Figures 2–4 of the paper, Figure S1 (label noise), Figures S2–S4 (probe training curves).
- `code/` — reference implementation and the evaluation routine (see `code/README.md`).

## Protocol

- Frozen OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`); embeddings L2-normalized and cached.
- Datasets: MM-IMDb (10 genres), CrisisMMD (7 humanitarian categories), IU X-ray (binary,
  negation-aware rule over the R2Gen release).
- Stratified 70/30 train–test split per seed, six seeds; fusion and probe trained on the training
  partition only (no test leakage).
- Budgets 10/20/30%; baselines: Random, Random+λ, k-center greedy, Entropy, Margin, Full-data;
  controls: M-FIS with w3 = 0 and low-band selection.
- Seven classifiers: LogReg, linear SVM, random forest, MLP, LightGBM, XGBoost, FT-Transformer.
- Paired t-test with Holm correction (21 comparisons per contrast and metric); Wilcoxon as robustness check.

| Paper item | Source |
|---|---|
| Table 3 (macro-F1), Table 4 (macro-recall), Figures 2–3 | `results/all_means.csv`, `*_leakfree_raw.csv` |
| Table 5 (component isolation), Figure 4 | `results/all_contrasts_holm.csv` |
| Table S2 (full statistics) | `results/all_contrasts_holm.csv`, `*_leakfree_results.xlsx` |
| Table S3, Figure S1 (label noise) | `results/<dataset>/<dataset>_noise_results.xlsx` |

## Environment

Python 3.10+, `pip install -r requirements.txt`.

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`).
