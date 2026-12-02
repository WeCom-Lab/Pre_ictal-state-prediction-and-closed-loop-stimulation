"""Whole-window labels from complete seizure onset/offset annotations in seconds."""
import numpy as np
import pandas as pd


def label_windows(duration_s, onsets_s, offsets_s, excluded_intervals=(),
                  window_s=60., step_s=20., preictal_s=1200., setback_s=30.,
                  interictal_before_s=1800., postictal_s=300.):
    """Preictal: onset-1200 to onset-30 s, with whole-window containment.

    Interictal: at least 1800 s before the next onset and at least 300 s
    after the preceding offset. At recording edges only the applicable
    constraint is used. Complete seizure annotations are required; missing
    offsets must not be replaced by onset times. Ictal/postictal and custom
    exclusions override both classes, including clustered-seizure preictal
    periods. All intervals are half-open; -1 denotes excluded windows.
    """
    settings = [duration_s, window_s, step_s, preictal_s, setback_s,
                interictal_before_s, postictal_s]
    if (not np.isfinite(settings).all() or duration_s <= 0 or
        not 0 <= setback_s < preictal_s or min(window_s, step_s) <= 0 or
        interictal_before_s < preictal_s or postictal_s < 0):
        raise ValueError('Invalid window or preictal settings')
    onsets_s, offsets_s = np.asarray(onsets_s, float), np.asarray(offsets_s, float)
    if (onsets_s.ndim != 1 or offsets_s.shape != onsets_s.shape or
        not np.isfinite(onsets_s).all() or not np.isfinite(offsets_s).all() or
        np.any(onsets_s < 0) or np.any(offsets_s > duration_s) or
        np.any(offsets_s <= onsets_s) or np.any(onsets_s[1:] < offsets_s[:-1])):
        raise ValueError('Supply sorted, nonoverlapping seizures with known offsets')
    positive = [(max(0., t-preictal_s), min(duration_s, t-setback_s)) for t in onsets_s]
    left = np.r_[0., offsets_s + postictal_s]
    right = np.r_[onsets_s - interictal_before_s, duration_s]
    negative = [(a,b) for a,b in zip(left,right) if a < b]
    excluded = list(excluded_intervals)
    if any(not 0 <= a < b <= duration_s for a,b in excluded):
        raise ValueError('Exclusions must lie within recording bounds')
    excluded += [(a,min(duration_s,b+postictal_s)) for a,b in zip(onsets_s,offsets_s)]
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
