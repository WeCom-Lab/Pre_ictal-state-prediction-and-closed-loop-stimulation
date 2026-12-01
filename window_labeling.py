"""Window labeling from explicit, curated state intervals (seconds)."""
import numpy as np
import pandas as pd


def label_windows(duration_s, onsets_s, interictal_intervals, excluded_intervals=(),
                  window_s=60., step_s=20., preictal_s=1200., setback_s=30.):
    """Use supplied interictal/exclusion intervals; do not infer seizure offsets.

    All intervals are half-open. Exclusions override both classes. Overlap
    between positive and negative definitions raises an error.
    """
    if not 0 <= setback_s < preictal_s or min(window_s, step_s) <= 0:
        raise ValueError('Invalid window or preictal settings')
    positive = [(max(0., t-preictal_s), min(duration_s, t-setback_s)) for t in onsets_s]
    negative = list(interictal_intervals)
    excluded = list(excluded_intervals)
    for intervals in (negative, excluded):
        if any(not 0 <= a < b <= duration_s for a,b in intervals):
            raise ValueError('Intervals must lie within recording bounds')
    rows = []
    for i, start in enumerate(np.arange(0, max(0, duration_s-window_s)+1e-8, step_s)):
        end = start+window_s
        if end > duration_s:
            continue
        blocked = any(start < b and end > a for a,b in excluded)
        pos = any(start >= a and end <= b for a,b in positive)
        neg = any(start >= a and end <= b for a,b in negative)
        if pos and neg and not blocked:
            raise ValueError('Conflicting state intervals')
        label = -1 if blocked else (1 if pos else (0 if neg else -1))
        rows.append((i,start,end,label))
    return pd.DataFrame(rows, columns=['window_index','time_start_s','time_end_s','label'])
