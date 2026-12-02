# Core code accompanying the manuscript

This package contains four portable Python modules, not the complete study
repository. Numerical kernels were extracted from the analysis scripts;
wrappers and input interfaces were simplified.
No participant names, raw EEG, fitted participant models, or local paths are
included. This is a core-methods release, not an exact figure-reproduction release.

## Files

1. `window_labeling.py`: 60-s windows with a 20-s step; whole-window labels,
   preictal interval [-20, -0.5] min. Interictal windows are at least 30 min
   before the next onset and at least 5 min after the preceding offset.
   Complete onset/offset annotations are required. Ictal, postictal and custom
   exclusions override either class.
2. `feature_extraction.py`: directly processes preprocessed 1000-Hz EEG
   (microvolts), without downsampling. 18 features per channel: six within-channel
   normalized-envelope MVL-based PAC features, six log band powers, and six
   temporal power-variance features. Flatten in channel-major order:
   six channels give 108 features. Native-rate PAC includes 80-120 Hz for the
   100-Hz center; these features require retraining, not reuse of 200-Hz caches.
3. `model_training.py`: four classifiers, fold-specific standardization,
   class weighting, equal rank fusion, causal EMA, and nested grouped CV.
4. `feature_attribution.py`: standardized Elastic-Net GLM absolute coefficients,
   summed across channels and averaged across fitted folds. Feature and family
   shares use all 18 types as denominator. Exports CSV tables and Top-10/family
   PNG/SVG/PDF figures; these are not SHAP values or ensemble accuracy gains.
