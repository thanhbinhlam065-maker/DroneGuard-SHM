"""Chỉ số sức khỏe kết cấu (Health Index) và cảnh báo nhiều cấp cho DroneGuard SHM.

Thay cho khâu "trừ ảnh + phát hiện ứng viên" của Planet X Hunter. Ý tưởng tương ứng:
  trừ nền tĩnh            ->  trừ mức kỳ vọng của baseline (có hiệu chỉnh theo tải và rpm: "phần dư")
  ngưỡng sigma            ->  z-score bền vững (median/MAD) theo từng đặc trưng
  gom các phát hiện       ->  điểm bất thường tổng hợp S (Mahalanobis co rút, quy về thang "sigma")
  tracklet liên tiếp      ->  cảnh báo chỉ được xác nhận khi lặp lại ở 2 chuyến liên tiếp

Quy trình:
  1. fit_baseline: học trên N chuyến bay khỏe đầu tiên (đặc trưng từ signal_proc).
  2. score_features: một chuyến bay mới -> z từng đặc trưng -> S -> HI (0-100) -> cấp cảnh báo.
  3. analyze_fleet: làm tất cả cho nhiều drone, mỗi drone có baseline riêng; các chuyến baseline
     được chấm theo kiểu bỏ-một-ra (leave-one-out) để điểm không bị lạc quan.

⚠ Ngưỡng cảnh báo và công thức HI là [Giả định]; phải hiệu chỉnh trên dữ liệu thật và đánh giá
  trên tập kiểm chứng độc lập trước khi tuyên bố độ chính xác. Không import streamlit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import sensor_io
import signal_proc

LEVEL_NAMES = ["Bình thường", "Chú ý", "Cảnh báo", "Dừng bay"]
# Cận dưới của S cho mỗi cấp. Trên dữ liệu mô phỏng, chuyến khỏe có S trung vị ≈ 1.6 và
# phân vị 99 ≈ 2.9, nên ngưỡng 'Chú ý' đặt trên đó. Có thể chỉnh trong sidebar.
LEVEL_THRESHOLDS = (3.0, 4.5, 7.0)
HI_S_OK = 2.0       # S dưới mức này -> HI = 100
HI_TAU = 4.0        # tốc độ giảm HI theo S
MIN_BASELINE = 5
MAD_TO_SIGMA = 1.4826


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------
@dataclass
class Baseline:
    names: list
    center: np.ndarray               # (p,) trung vị phần dư
    sigma: np.ndarray                # (p,) độ lệch bền vững
    R_inv: np.ndarray                # (p, p) nghịch đảo tương quan đã co rút
    n: int
    coef: np.ndarray | None = None   # (3, p) hồi quy theo [1, tải, rpm]; None nếu không hiệu chỉnh
    cond_mu: np.ndarray | None = None
    cond_sd: np.ndarray | None = None
    alpha: float = 0.5
    loo_S: np.ndarray = field(default_factory=lambda: np.array([]))   # điểm S của baseline (LOO)


def _cond_matrix(cond, mu=None, sd=None):
    """cond: DataFrame cột payload_kg, rpm -> ma trận [1, tải chuẩn hóa, rpm chuẩn hóa]."""
    c = cond[["payload_kg", "rpm"]].to_numpy(dtype=float)
    if mu is None:
        mu, sd = np.nanmean(c, axis=0), np.nanstd(c, axis=0)
        sd = np.where(sd > 1e-9, sd, 1.0)
    z = (c - mu) / sd
    return np.column_stack([np.ones(len(c)), z]), mu, sd


def fit_baseline(F: pd.DataFrame, cond: pd.DataFrame | None = None,
                 adjust: bool = True, ridge: float = 1e-3) -> Baseline:
    """F: DataFrame (n chuyến khỏe × p đặc trưng). cond: DataFrame có cột payload_kg, rpm.
    Hiệu chỉnh theo điều kiện bay chỉ khi n ≥ 8 và cond đủ dữ liệu (tránh quá khớp)."""
    names = list(F.columns)
    X = F.to_numpy(dtype=float)
    n, p = X.shape
    if n < MIN_BASELINE:
        raise ValueError(f"Cần ít nhất {MIN_BASELINE} chuyến bay khỏe làm baseline, mới có {n}")
    # đặc trưng NaN trong baseline -> thay bằng trung vị cột để không phá hồi quy
    col_med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, col_med)

    coef = mu = sd = None
    if adjust and cond is not None and n >= 8 and np.isfinite(
            cond[["payload_kg", "rpm"]].to_numpy(dtype=float)).all():
        C, mu, sd = _cond_matrix(cond)
        A = C.T @ C + ridge * np.eye(3)
        coef = np.linalg.solve(A, C.T @ X)
        resid = X - C @ coef
        dof = max(n - 3, 1)           # hồi quy 3 hệ số ăn mất 3 bậc tự do
    else:
        resid = X                     # không hiệu chỉnh: center = trung vị của chính đặc trưng
        dof = max(n - 1, 1)

    center = np.median(resid, axis=0)
    mad = np.median(np.abs(resid - center), axis=0) * MAD_TO_SIGMA
    rms = np.sqrt(np.sum((resid - resid.mean(axis=0)) ** 2, axis=0) / dof)
    # sàn σ: không để MAD nhỏ bất thường làm điểm bùng nổ (bảo thủ -> ít báo động giả)
    sigma = np.maximum.reduce([mad, 0.7 * rms, np.full(p, 1e-9)])
    Z = (resid - center) / sigma
    R = np.corrcoef(Z, rowvar=False) if p > 1 else np.ones((1, 1))
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    alpha = float(np.clip(p / n, 0.1, 0.9))
    R_s = (1 - alpha) * R + alpha * np.eye(p)
    return Baseline(names=names, center=center, sigma=sigma, R_inv=np.linalg.inv(R_s), n=n,
                    coef=coef, cond_mu=mu, cond_sd=sd, alpha=alpha)


def score_features(bl: Baseline, feats: dict, payload_kg=float("nan"), rpm=float("nan")):
    """Chấm điểm một chuyến bay. Trả về dict: z (Series theo đặc trưng), S, HI, level, level_name.
    Đặc trưng NaN bị bỏ khỏi điểm (S tính trên các đặc trưng còn lại); nếu quá nửa NaN -> S = NaN."""
    x = np.array([feats.get(n, np.nan) for n in bl.names], dtype=float)
    if bl.coef is not None and np.isfinite(payload_kg) and np.isfinite(rpm):
        C, _, _ = _cond_matrix(pd.DataFrame({"payload_kg": [payload_kg], "rpm": [rpm]}),
                               bl.cond_mu, bl.cond_sd)
        expected = (C @ bl.coef)[0]
    else:
        expected = np.zeros_like(x)
        if bl.coef is not None:       # thiếu điều kiện bay: dùng mức trung bình của baseline
            expected = bl.coef[0].copy()
    z = (x - expected - bl.center) / bl.sigma
    ok = np.isfinite(z)
    if ok.sum() < 0.5 * len(z):
        S = float("nan")
    else:
        zz = np.where(ok, z, 0.0)
        # bỏ đặc trưng NaN: lấy ma trận con rồi nghịch đảo lại cho đúng
        if ok.all():
            d2 = float(zz @ bl.R_inv @ zz)
        else:
            R = np.linalg.inv(bl.R_inv)[np.ix_(ok, ok)]
            d2 = float(zz[ok] @ np.linalg.inv(R) @ zz[ok])
        S = float(np.sqrt(max(d2, 0.0) / ok.sum()))
    return {"z": pd.Series(z, index=bl.names), "S": S, "HI": health_index(S),
            "level": level_of(S), "level_name": LEVEL_NAMES[level_of(S)] if np.isfinite(S) else "Không đủ dữ liệu"}


def loo_scores(F: pd.DataFrame, cond: pd.DataFrame | None, adjust: bool = True):
    """Điểm S của từng chuyến baseline khi baseline được học KHÔNG có chính nó (ước lượng
    thực tế hơn điểm trong mẫu). Dùng để biết mức S 'bình thường' và tỉ lệ báo động giả."""
    n = len(F)
    out = np.full(n, np.nan)
    if n - 1 < MIN_BASELINE:
        return out
    for i in range(n):
        keep = np.arange(n) != i
        bl = fit_baseline(F[keep], None if cond is None else cond[keep], adjust)
        r = score_features(bl, F.iloc[i].to_dict(),
                           *(cond.iloc[i][["payload_kg", "rpm"]] if cond is not None else (np.nan, np.nan)))
        out[i] = r["S"]
    return out


# --------------------------------------------------------------------------
# HI, cấp cảnh báo, giải thích
# --------------------------------------------------------------------------
def health_index(S, s_ok: float = HI_S_OK, tau: float = HI_TAU) -> float:
    """Điểm sức khỏe 0-100: 100 khi S ≤ s_ok, giảm theo hàm mũ khi S tăng."""
    if not np.isfinite(S):
        return float("nan")
    return float(100.0 * np.exp(-max(S - s_ok, 0.0) / tau))


def level_of(S, thresholds=LEVEL_THRESHOLDS) -> int:
    """0 Bình thường, 1 Chú ý, 2 Cảnh báo, 3 Dừng bay."""
    if not np.isfinite(S):
        return 0
    return int(sum(S >= t for t in thresholds))


def explain(z: pd.Series, top: int = 3, loc_z_min: float = 4.0):
    """Giải thích điểm bất thường: các đặc trưng lệch nhiều nhất và kênh nghi ngờ (nếu rõ).
    Trả về dict {top: [(tên, z), ...], suspect_channel: 'S3' hoặc None}."""
    zz = z.dropna()
    order = zz.abs().sort_values(ascending=False).index[:top]
    loc = zz[[n for n in zz.index if n.startswith("loc_")]]
    suspect = None
    if len(loc) and loc.max() >= loc_z_min:
        suspect = loc.idxmax().replace("loc_", "")
    return {"top": [(n, float(zz[n])) for n in order], "suspect_channel": suspect}


# --------------------------------------------------------------------------
# Phân tích cả đội bay
# --------------------------------------------------------------------------
def confirm_levels(levels):
    """Cấp XÁC NHẬN: cảnh báo chỉ tính khi lặp lại ở 2 chuyến liên tiếp (lấy min của chuyến này và
    chuyến trước). Chuyến đầu tiên giữ nguyên. Giảm báo động giả do một chuyến nhiễu."""
    lv = list(levels)
    return [lv[0]] + [min(lv[i], lv[i - 1]) for i in range(1, len(lv))] if lv else []


def analyze_fleet(records, n_baseline: int = 10, *, adjust: bool = True,
                  thresholds=LEVEL_THRESHOLDS, min_quality: float = 80.0, features=None):
    """Phân tích mọi record (có thể nhiều drone). Mỗi drone: baseline = n_baseline chuyến SỚM NHẤT
    đủ sạch (xem sensor_io.best_baseline_indices); giả định các chuyến đó khỏe — người dùng phải
    xác nhận điều này khi dùng dữ liệu thật.

    Trả về dict:
      table     DataFrame mỗi chuyến: index, name, drone_id, flight_hours, quality, S, HI, level,
                level_name, level_confirmed, confirmed_name, suspect_channel, top_features, is_baseline
      features  DataFrame đặc trưng (cùng thứ tự hàng với table)
      z         DataFrame z-score từng đặc trưng
      baselines {drone_id: Baseline}
      infos     list info từ signal_proc.extract_features (PSD, mặt nạ bay treo)
    `features` có thể truyền (DataFrame, infos) đã tính sẵn để tránh tính lại khi chỉnh ngưỡng.
    """
    if features is None:
        features = signal_proc.extract_all(records)
    F, infos = features
    cond = pd.DataFrame({"payload_kg": [r["payload_kg"] for r in records],
                         "rpm": [r["rpm"] for r in records]})
    S_arr = np.full(len(records), np.nan)
    Z = pd.DataFrame(np.nan, index=range(len(records)), columns=F.columns)
    is_base = np.zeros(len(records), bool)
    baselines = {}

    for drone in sorted({r["drone_id"] for r in records}):
        ids = [i for i, r in enumerate(records) if r["drone_id"] == drone]
        sub = [records[i] for i in ids]
        # chuyến đủ sạch theo chất lượng ĐOẠN BAY TREO (quan trọng hơn clean_ratio toàn chuyến)
        order = sorted(range(len(ids)), key=lambda j: sub[j]["flight_hours"])
        good = [j for j in order if infos[ids[j]]["quality"] >= min_quality]
        base_j = good[:n_baseline]
        if len(base_j) < MIN_BASELINE:
            continue                                  # không đủ baseline -> để NaN
        base_i = [ids[j] for j in base_j]
        is_base[base_i] = True
        Fb, Cb = F.iloc[base_i].reset_index(drop=True), cond.iloc[base_i].reset_index(drop=True)
        bl = fit_baseline(Fb, Cb, adjust)
        bl.loo_S = loo_scores(Fb, Cb, adjust)
        baselines[drone] = bl
        base_pos = {gi: k for k, gi in enumerate(base_i)}
        for gi in ids:
            if gi in base_pos:                        # baseline: chấm LOO
                k = base_pos[gi]
                keep = np.arange(len(base_i)) != k
                bl_k = fit_baseline(Fb[keep], Cb[keep], adjust) if len(base_i) - 1 >= MIN_BASELINE else bl
                use = bl_k
            else:
                use = bl
            res = score_features(use, F.iloc[gi].to_dict(), records[gi]["payload_kg"], records[gi]["rpm"])
            S_arr[gi] = res["S"]
            Z.iloc[gi] = res["z"].values

    rows = []
    for i, r in enumerate(records):
        S = S_arr[i]
        lv = level_of(S, thresholds)
        ex = explain(Z.iloc[i]) if np.isfinite(S) else {"top": [], "suspect_channel": None}
        if lv == 0:                                   # chuyến bình thường: không định vị
            ex["suspect_channel"] = None
        rows.append({
            "index": r["index"], "name": r["name"], "drone_id": r["drone_id"],
            "flight_hours": r["flight_hours"], "quality": infos[i]["quality"], "S": S,
            "HI": health_index(S), "level": lv,
            "level_name": LEVEL_NAMES[lv] if np.isfinite(S) else "Không đủ dữ liệu",
            "suspect_channel": ex["suspect_channel"],
            "top_features": ", ".join(f"{n} ({z:+.1f})" for n, z in ex["top"]),
            "is_baseline": bool(is_base[i]),
        })
    table = pd.DataFrame(rows)
    table["level_confirmed"] = 0
    for drone, g in table.groupby("drone_id"):
        g = g.sort_values("flight_hours")
        table.loc[g.index, "level_confirmed"] = confirm_levels(g["level"].tolist())
    table["confirmed_name"] = [LEVEL_NAMES[int(l)] if np.isfinite(s) else "Không đủ dữ liệu"
                               for l, s in zip(table["level_confirmed"], table["S"])]
    return {"table": table, "features": F, "z": Z, "baselines": baselines, "infos": infos}
