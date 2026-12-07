# Code

- `mfis_selector.py` — reference implementation of M-FIS: entropy, margin, and boundary
  fuzziness; the cross-modal fuzziness term (normalized Jensen–Shannon divergence between
  image-only and text-only predictions); GMM (BIC) categorization; medium-band selection;
  farthest-point diversification; and the class-rebalanced budget (Eq. 8).
- `evaluate.py` — minimal reference harness (budgets 0.1/0.2/0.3, six seeds). The fusion and
  probe are trained on the training partition of each seed only.
- `leakfree_eval.py` — the exact evaluation routine used for the reported results
  (leakage-free protocol, seven classifiers, six seeds, the Random+λ, w3 = 0, and low-band
  controls, paired t-tests with Holm correction). It runs inside the authors' full pipeline,
  which provides the helper functions named in its header.

The full data pipeline (embedding extraction and dataset manifests) is available from the
authors on reasonable request.
