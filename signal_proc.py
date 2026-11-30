"""Xử lý tín hiệu cho DroneGuard SHM: làm sạch, tách tĩnh/động, lọc nhiễu động cơ, PSD,
tần số riêng và bộ đặc trưng cho mỗi chuyến bay.

Đầu vào là record của sensor_io. Thuần numpy/scipy, không import streamlit.

Luồng xử lý một chuyến bay (extract_features):
  1. nội suy các mẫu xấu (mặt nạ bad_* của sensor_io), nhớ tỉ lệ mẫu xấu;
  2. tách thành phần TĨNH (tải, trôi chậm; lọc thông thấp) và ĐỘNG (rung; phần còn lại);
  3. lọc notch tại f_rot = rpm/60 và các hài (loại rung cưỡng bức của động cơ);
  4. chỉ lấy đoạn BAY TREO (ổn định) để so sánh công bằng giữa các chuyến;
  5. PSD Welch -> tần số riêng fn, tắt dần ζ (bán công suất), năng lượng dải, kurtosis,
     và tỉ lệ định vị theo kênh.

⚠ Các giá trị mặc định (dải tìm fn, Q của notch, ...) là [Giả định] cho khung mô phỏng
  fn ≈ 35 Hz; phải chỉnh lại theo drone thật khi có dữ liệu đo.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import stats as spstats
from scipy.ndimage import binary_erosion

import sensor_io

STATIC_CUTOFF_HZ = 2.0          # dưới tần số này coi là tĩnh (tải + trôi)
FN_SEARCH_BAND_HZ = (15.0, 60.0)  # dải tìm đỉnh cộng hưởng (tránh f_rot thấp nhất ~ 50 Hz đã bị notch)
ENERGY_BAND_HZ = (21.0, 49.0)     # dải tính năng lượng cục bộ (bao trùm fn khỏe và fn đã giảm)
NOTCH_Q = 20.0
HARMONICS = (1, 2, 3)
DRONE_MASS_KG = 8.0               # khối lượng drone không tải [Giả định]
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2.0 chưa có np.trapezoid


# --------------------------------------------------------------------------
# 1. Làm sạch
# --------------------------------------------------------------------------
def fill_bad(x, bad):
    """Nội suy tuyến tính các mẫu xấu theo từng kênh. Kênh toàn mẫu xấu -> 0.
    Trả về (x_đã_điền float64, tỉ_lệ_mẫu_xấu theo kênh)."""
    x = np.array(x, dtype=np.float64)
    frac = bad.mean(axis=1)
    idx = np.arange(x.shape[1])
    for c in range(x.shape[0]):
        b = bad[c] | ~np.isfinite(x[c])
        if b.all():
            x[c] = 0.0
        elif b.any():
            x[c, b] = np.interp(idx[b], idx[~b], x[c, ~b])
    return x, frac


# --------------------------------------------------------------------------
# 2-3. Tách tĩnh/động, lọc notch theo rpm
# --------------------------------------------------------------------------
def split_static_dynamic(x, fs, fc: float = STATIC_CUTOFF_HZ):
    """x (kênh, N) -> (static, dynamic), static = thông thấp zero-phase tại fc."""
    sos = sps.butter(4, fc, btype="low", fs=fs, output="sos")
    static = sps.sosfiltfilt(sos, x, axis=-1)
    return static, x - static


def notch_rpm(x, fs, rpm, harmonics=HARMONICS, q: float = NOTCH_Q):
    """Loại các hài f_rot = rpm/60 (zero-phase). rpm không hợp lệ -> trả về x nguyên."""
    if rpm is None or not np.isfinite(rpm) or rpm <= 0:
        return x
    y = x
    for h in harmonics:
        f0 = h * rpm / 60.0
        if f0 >= 0.45 * fs:
            continue
        b, a = sps.iirnotch(f0, q, fs=fs)
        y = sps.filtfilt(b, a, y, axis=-1)
    return y


# --------------------------------------------------------------------------
# 4. Phát hiện đoạn bay treo
# --------------------------------------------------------------------------
def hover_mask(static_strain, fs, margin_s: float = 1.0, level_frac: float = 0.9):
    """Mặt nạ bool (N,) cho đoạn bay treo: tải tĩnh trung bình ≥ level_frac × mức cao (phân vị 95),
    cắt bớt margin_s giây ở hai đầu để bỏ chuyển tiếp. Nếu quá ngắn (<3 s) lấy đoạn giữa 50%."""
    n = static_strain.shape[1]
    s = static_strain.mean(axis=0)
    ref = np.percentile(s, 95)
    mask = s >= level_frac * ref if ref > 0 else np.ones(n, bool)
    k = int(margin_s * fs)
    if k > 0 and mask.sum() > 4 * k:
        mask = binary_erosion(mask, structure=np.ones(2 * k + 1, bool))
    if mask.sum() < 3 * fs:
        mask = np.zeros(n, bool)
        mask[int(0.25 * n):int(0.75 * n)] = True
    return mask


# --------------------------------------------------------------------------
# 5. PSD, tần số riêng, tắt dần
# --------------------------------------------------------------------------
def psd(x, fs, nperseg: int = 4096):
    """PSD Welch của tín hiệu 1D. Trả về (f, p)."""
    nperseg = int(min(nperseg, len(x)))
    return sps.welch(x, fs=fs, nperseg=nperseg, noverlap=int(0.75 * nperseg),
                     detrend="constant", scaling="density")


def band_rms(f, p, band):
    m = (f >= band[0]) & (f <= band[1])
    if m.sum() < 2:
        return float("nan")
    return float(np.sqrt(_trapz(p[m], f[m])))


def natural_frequency(f, p, band=FN_SEARCH_BAND_HZ):
    """Đỉnh cộng hưởng trong `band`: fn (nội suy parabol trên log PSD) và ζ (bán công suất).
    Trả về (fn_hz, zeta); NaN nếu không thấy đỉnh rõ ràng."""
    m = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    if m.size < 5:
        return float("nan"), float("nan")
    k = m[np.argmax(p[m])]
    if k <= m[0] or k >= m[-1]:                     # đỉnh dính mép dải -> không tin cậy
        return float("nan"), float("nan")
    y0, y1, y2 = np.log(p[k - 1:k + 2] + 1e-30)
    denom = y0 - 2 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if denom < 0 else 0.0
    delta = float(np.clip(delta, -1.0, 1.0))
    fn = float(f[k] + delta * (f[1] - f[0]))
    half = p[k] / 2.0
    lo, hi = k, k
    while lo > 0 and p[lo] > half:
        lo -= 1
    while hi < len(p) - 1 and p[hi] > half:
        hi += 1
    f1 = np.interp(half, [p[lo], p[lo + 1]], [f[lo], f[lo + 1]]) if p[lo + 1] != p[lo] else f[lo]
    f2 = np.interp(half, [p[hi], p[hi - 1]], [f[hi], f[hi - 1]]) if p[hi - 1] != p[hi] else f[hi]
    zeta = float(max(f2 - f1, 0.0) / (2.0 * fn))
    return fn, zeta


# --------------------------------------------------------------------------
# Bộ đặc trưng cho một chuyến bay
# --------------------------------------------------------------------------
def feature_names():
    s, a = sensor_io.STRAIN_NAMES, sensor_io.ACCEL_NAMES
    return (["fn_strain_hz", "zeta_strain", "fn_accel_hz"]
            + [f"band_rms_{n}" for n in s]
            + [f"loc_{n}" for n in s]
            + [f"kurt_{n}" for n in s]
            + [f"static_per_kg_{n}" for n in s]
            + [f"acc_band_rms_{n}" for n in a])


def extract_features(rec, *, drone_mass_kg: float = DRONE_MASS_KG, notch: bool = True,
                     fn_band=FN_SEARCH_BAND_HZ, energy_band=ENERGY_BAND_HZ):
    """Trả về (features: dict, info: dict).

    features: các đặc trưng ở feature_names() (NaN nếu không tính được).
    info: quality (% mẫu dùng được trong đoạn bay treo), hover_s, f & psd (PSD động trung bình
          4 kênh biến dạng, để vẽ so sánh với baseline), mask (đoạn bay treo).
    """
    fs = rec["fs"]
    S, fb_s = fill_bad(rec["strain"], rec["bad_strain"])
    A, fb_a = fill_bad(rec["accel"], rec["bad_accel"])
    s_static, s_dyn = split_static_dynamic(S, fs)
    a_static, a_dyn = split_static_dynamic(A, fs)
    hov = hover_mask(s_static, fs)
    if notch:
        s_dyn = notch_rpm(s_dyn, fs, rec["rpm"])
        a_dyn = notch_rpm(a_dyn, fs, rec["rpm"])

    quality = float(100.0 * (1.0 - np.concatenate(
        [rec["bad_strain"][:, hov].ravel(), rec["bad_accel"][:, hov].ravel()]).mean()))

    feats = {n: float("nan") for n in feature_names()}
    names_s, names_a = sensor_io.STRAIN_NAMES, sensor_io.ACCEL_NAMES

    psds = []
    brms = np.zeros(sensor_io.N_STRAIN)
    f_ax = None
    for k, nm in enumerate(names_s):
        x = s_dyn[k, hov]
        f_ax, p = psd(x, fs)
        psds.append(p)
        brms[k] = band_rms(f_ax, p, energy_band)
        feats[f"band_rms_{nm}"] = float(brms[k])
        feats[f"kurt_{nm}"] = float(spstats.kurtosis(x))
        total_mass = drone_mass_kg + (rec["payload_kg"] if np.isfinite(rec["payload_kg"]) else 0.0)
        feats[f"static_per_kg_{nm}"] = float(s_static[k, hov].mean() / total_mass)
    p_mean = np.mean(psds, axis=0)
    fn, zeta = natural_frequency(f_ax, p_mean, fn_band)
    feats["fn_strain_hz"], feats["zeta_strain"] = fn, zeta

    m = float(np.mean(brms))
    for k, nm in enumerate(names_s):
        feats[f"loc_{nm}"] = float(brms[k] / m) if m > 0 else float("nan")

    fa, pa = psd(a_dyn[2, hov], fs)
    feats["fn_accel_hz"], _ = natural_frequency(fa, pa, fn_band)
    for k, nm in enumerate(names_a):
        fk, pk = psd(a_dyn[k, hov], fs)
        feats[f"acc_band_rms_{nm}"] = band_rms(fk, pk, energy_band)

    info = {"quality": quality, "hover_s": float(hov.sum() / fs), "f": f_ax, "psd": p_mean,
            "mask": hov, "frac_bad_strain": fb_s, "frac_bad_accel": fb_a}
    return feats, info


def extract_all(records, **kwargs):
    """Đặc trưng cho nhiều chuyến bay -> (DataFrame hàng theo record, list info)."""
    import pandas as pd
    rows, infos = [], []
    for r in records:
        f, i = extract_features(r, **kwargs)
        rows.append(f)
        infos.append(i)
    return pd.DataFrame(rows, columns=feature_names()), infos
