"""Features directly from preprocessed 1000-Hz EEG, channels x samples in uV.

No resampling is performed. Retrain models using these features: this native-
rate implementation is not numerically interchangeable with 200-Hz caches.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch, hilbert

POWER_BANDS = [(2,4),(4,8),(8,16),(16,30),(30,50),(50,100)]
BAND_NAMES = ['delta','theta','alpha','beta','low_gamma','high_gamma']
FEATURES = ([f'pac_amp_{a}hz' for a in range(50,101,10)] +
            [f'power_{b}' for b in BAND_NAMES] + [f'power_var10_{b}' for b in BAND_NAMES])


def extract_features(data_uv, starts_s, fs=1000.):
    """Return windows x channels x 18. Entire-record filtering is offline.

    Call separately for each uninterrupted processing segment. These whole-
    segment transforms must not be represented as prospective preprocessing.
    """
    data = np.asarray(data_uv, dtype=float)
    if data.ndim != 2 or fs != 1000 or not np.isfinite(data).all() or not data.shape[0]:
        raise ValueError('Expected finite channels x samples at 1000 Hz')
    starts_s = np.asarray(starts_s, dtype=float)
    if starts_s.ndim != 1 or not np.isfinite(starts_s).all():
        raise ValueError('Window starts must be a finite one-dimensional array')
    starts = np.rint(starts_s*fs).astype(int)
    size = int(60*fs)
    if np.any(starts < 0) or np.any(starts+size > data.shape[1]):
        raise ValueError('Window outside signal')
    result = np.zeros((len(starts),data.shape[0],18))
    if len(starts) == 0:
        return result
    phases = [np.exp(1j*np.angle(hilbert(bandpass(data,fs,f-1,f+1),axis=-1))).astype(np.complex64)
              for f in range(2,31,2)]
    for k,a in enumerate(range(50,101,10)):
        envelope = np.abs(hilbert(bandpass(data,fs,a-20,a+20),axis=-1))
        envelope -= envelope.mean(axis=1,keepdims=True)
        scale = envelope.std(axis=1,keepdims=True)
        scale[scale < 1e-12] = 1
        envelope = (envelope/scale).astype(np.float32)
        for j,start in enumerate(starts):
            coupling = [np.abs(np.mean(envelope[:,start:start+size]*phase[:,start:start+size],axis=1)) for phase in phases]
            result[j,:,k] = np.mean(np.stack(coupling,axis=1),axis=1)
    for j,start in enumerate(starts):
        segment = data[:,start:start+size]
        result[j,:,6:12] = power_features(segment,fs)
        n = int(10*fs)
        powers = np.stack([subwindow_log_power(segment[:,i*n:(i+1)*n],fs) for i in range(6)])
        result[j,:,12:] = powers.var(axis=0)
    return result

def bandpass(
    data: np.ndarray, sfreq: float, low: float, high: float
) -> np.ndarray:
    # At 1000 Hz the nominal 100-Hz PAC band spans 80-120 Hz, not 80-99 Hz.
    high = min(high, sfreq / 2 - 1)
    low = max(low, 0.5)
    if low >= high:
        return np.zeros_like(data)
    sos = butter(
        2, [low, high], btype="bandpass", fs=sfreq, output="sos"
    )
    return sosfiltfilt(sos, data, axis=-1)

def power_features(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    frequencies, density = welch(
        epoch,
        fs=sfreq,
        nperseg=min(int(sfreq * 8), epoch.shape[-1]),
        axis=-1,
    )
    features = []
    for low, high in POWER_BANDS:
        selected = (frequencies >= low) & (frequencies < high)
        power = (
            np.trapezoid(
                density[:, selected], frequencies[selected], axis=-1
            )
            if np.any(selected)
            else np.zeros(epoch.shape[0])
        )
        features.append(np.log10(np.maximum(power, 1e-20)))
    return np.stack(features, axis=1)

def subwindow_log_power(epoch_uv: np.ndarray, sfreq: float) -> np.ndarray:
    """Band mean of 10*ln(PSD); preserve the old physical Welch durations.

    Each 10-s subwindow uses a full-length Hann segment (10000 samples at
    1000 Hz), 1.28-s overlap and 0.1-Hz bins. Overlap has no effect with one
    Welch segment. The subsequent variance is across six subwindows.
    """
    nperseg = min(int(round(20 * sfreq)), epoch_uv.shape[-1])
    frequencies, density = welch(
        epoch_uv,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=min(int(round(1.28 * sfreq)), nperseg - 1),
        nfft=nperseg,
        detrend="constant",
        scaling="density",
        axis=-1,
    )
    log_density = 10.0 * np.log(np.maximum(density, 1e-30))
    values = []
    for low, high in POWER_BANDS:
        selected = (frequencies >= low) & (frequencies <= high)
        values.append(log_density[:, selected].mean(axis=-1))
    return np.stack(values, axis=-1)

