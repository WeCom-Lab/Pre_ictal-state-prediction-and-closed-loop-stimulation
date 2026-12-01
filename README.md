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
