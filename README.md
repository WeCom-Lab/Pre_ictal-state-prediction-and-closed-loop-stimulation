# Core code accompanying the manuscript

This package contains four portable Python modules, not the complete study
repository. Numerical kernels were extracted from the analysis scripts;
wrappers and input interfaces were simplified. See `kernel_provenance.json`.
No participant names, raw EEG, fitted participant models, or local paths are
included. This is a core-methods release, not an exact figure-reproduction release.

## Files

1. `window_labeling.py`: 60-s windows with a 20-s step; whole-window labels,
   preictal interval [-20, -0.5] min. Interictal and exclusion intervals must
   be supplied explicitly from the curated annotation protocol. Missing
   seizure offsets are NOT invented. Exclusions override either class.
2. `feature_extraction.py`: 18 features per channel: six within-channel
   normalized-envelope MVL-based PAC features, six log band powers, and six
   temporal power-variance features. Flatten in channel-major order:
   six channels give 108 features; 16 contacts give 288.
3. `model_training.py`: four classifiers, fold-specific standardization,
   class weighting, equal rank fusion, causal EMA, and nested grouped CV.
4. `feature_attribution.py`: standardized Elastic-Net absolute coefficients
   and RF impurity importance, aggregated across channels and fitted folds;
   CSV-compatible tables and optional PNG/SVG/PDF figures.

## Environment and inputs

Tested with Python 3.14.0 and the versions in `requirements.txt`. These describe
the release test environment, not a claim about every historical analysis run.

```
python -m pip install -r requirements.txt
python smoke_test.py
```

Feature extraction starts AFTER artifact correction and resampling: provide
finite EEG in microvolts, shaped `(channels, samples)`, at 200 Hz. Human channel
order: Fp1, Fp2, T3, T4, F3, F4. Actual montage mapping must be validated before
calling the function. Preprocessing/ICA and acquisition are outside this scope.

```python
from window_labeling import label_windows
from feature_extraction import extract_features
from model_training import cross_validate, fit_four
from feature_attribution import summarize

# Example interval definitions only, not a participant record:
windows = label_windows(3600, [2400], [(0, 600), (3000, 3600)],
                        excluded_intervals=[(2400, 3000)])
kept = windows[windows.label >= 0]
# eeg_uv is your already cleaned continuous recording (channels x samples).
features = extract_features(eeg_uv, kept.time_start_s)
x = features.reshape(len(features), -1)
```

Combine recordings before cross-validation. `meta` must contain anonymous
`patient`, unique `file` (recording ID), and `time_start_s` columns, with rows
aligned to `x` and binary `y`. Only label 0/1 rows may enter training. Call:

```python
metrics, predictions, folds = cross_validate(x, y, meta)
metrics.to_csv('fold_metrics.csv', index=False)
predictions.to_csv('held_out_scores.csv', index=False)
folds.to_csv('split_membership.csv', index=False)
numeric = ['AUROC', 'AUPRC', 'BalancedAccuracy', 'Sensitivity',
           'Specificity', 'Precision', 'F1', 'Accuracy']
repeat_means = metrics.groupby('Repeat')[numeric].mean()
summary = repeat_means.agg(['mean', 'std'])
```

Default evaluation is 5 repeats x 5 patient-grouped outer folds, inner 3-fold
grouped validation. Both classes must be represented sufficiently across
groups; the code refuses undefined single-class test-fold AUROC. Splits are
generated anew. Exact historical results require the original frozen fold
memberships, curated cohort, feature caches, and labels, which are not bundled.
The historical patient cohort was selected during exploration; this package
does not establish that historical selection was independent of performance.

## Feature definitions and settings

- PAC: phase centers 2:2:30 Hz, bandwidth +/-1 Hz; nominal amplitude centers
  50:10:100 Hz, bandwidth +/-20 Hz, high cutoff capped at 99 Hz. Hilbert phase
  and amplitude; envelope Z-score over the processed signal; mean absolute
  complex-vector magnitude per 60-s window, then average over phase centers.
  This is NOT Tort MI and the nominal 100-Hz feature uses 80-99 Hz.
- Band power: Welch, 8-s Hann segments, default 50% overlap; trapezoidal
  integration over [2,4), [4,8), [8,16), [16,30), [30,50), [50,100) Hz;
  log10 with a 1e-20 floor. Frequency bins are spaced 0.125 Hz at 200 Hz.
- Power variance: six nonoverlapping 10-s subwindows. The historical kernel
  uses Welch with nperseg=nfft=2000 at 200 Hz, noverlap=256, and the band mean
  of 10*ln(PSD), with inclusive frequency endpoints. Population variance
  across the six subwindows is used. This differs from log integrated power;
  do not silently substitute the band-power kernel here.
- SVM: C=1, gamma='scale', balanced weights. GLM: saga, l1_ratio=.25, C=.1,
  balanced weights. LDA: lsqr, shrinkage='auto', empirical priors. RF: 500
  trees (80 for inner fits), depth 6, minimum leaf 10, sqrt candidate features,
  balanced_subsample weights. No search over base-classifier hyperparameters.
- EMA spans: 1,3,5,7,10,15,20,30 update steps; thresholds .35:.005:.65.
  Inner-validation BAcc selects span/threshold; ties use accuracy, proximity
  to .5, then shorter span, matching the archived human selection logic.
- Retrospective rank fusion uses average ranks within the held-out score set.
  It uses all held-out scores, not labels, and is NOT a prospective transform.
  `rank_fusion(..., reference_x=training_x)` provides the separate frozen
  source-reference ECDF convention for application. Do not substitute it and
  claim to reproduce the historical retrospective results unchanged.
- Filtering, Hilbert transforms, and envelope normalization cover the input
  processing segment and are offline. EMA alone does not make this pipeline
  fully causal. Apply feature extraction separately to independently processed
  recording/temporal blocks when required by the intended evaluation.
- The grouped CV routine is for the patient protocol. It does not represent
  the manuscript's different scalp-monkey random-window or sEEG block/seen-
  event experiments. No monkey augmentation or validation is silently added.

## Feature contributions

Pass fitted outer-training-fold GLM pipelines or RF objects to `summarize`.
Do not refit on test samples to explain held-out performance. GLM sums absolute
standardized coefficients across channels; RF averages impurity importances
across channels; then aggregate across fitted folds. Family percentages use
all 18 grouped features as the denominator. Rank plots may show only Top 10.
These quantities describe individual models, not causal effects or percentage
improvements in the four-model ensemble. They are not SHAP values.

The smoke test uses synthetic inputs only. It tests execution and invariants,
not clinical accuracy. Providing raw data or deidentified feature tables,
frozen splits and consent-compliant annotations is a separate data-sharing
decision. The included core code does not replace these artifacts.
