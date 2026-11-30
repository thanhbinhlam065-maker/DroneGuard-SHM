"""Xu hướng suy giảm và ước lượng số giờ bay còn lại cho DroneGuard SHM.

Thay thế tracking.py (link_tracklets) của Planet X Hunter. Tương ứng:
  vị trí pixel theo thời gian   ->  điểm bất thường S (hoặc tần số riêng) theo giờ bay tích lũy
  chuyển động thẳng đều         ->  suy giảm đều (tuyến tính) hoặc tăng tốc (mũ)
  chọn cặp điểm -> đường thẳng -> đếm điểm khớp trong dung sai -> khớp lại (RANSAC, bền với ngoại lai
     như chuyến bay có lỗi cảm biến)
  cờ 'moving' (dịch chuyển > 2×dung sai) -> cờ 'degrading' (thay đổi trong cửa sổ > 2×dung sai
     VÀ độ dốc khác 0 có ý nghĩa thống kê)
  ngoại suy vị trí              ->  ước lượng giờ bay còn lại tới ngưỡng cảnh báo (kèm khoảng bất định)

Hai mô hình: 'linear' (S tăng đều theo giờ) và 'exp' (log S tăng đều: suy giảm tăng tốc, thường gặp
khi vết nứt phát triển). Hàm chọn mô hình khớp tốt hơn và luôn cho biết kết quả của mô hình còn lại.

⚠ Đây là ngoại suy thống kê từ ít điểm, KHÔNG phải dự báo tuổi thọ mỏi có cơ sở vật lý. Khoảng bất định
  rất rộng khi cửa sổ ngắn; mô hình hư hỏng ở đây là [Giả định]. Không import streamlit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import health

S_FLOOR = 0.2          # sàn S trước khi lấy log (tránh log của số rất nhỏ)
MIN_DT_H = 1e-6        # khoảng cách giờ bay tối thiểu giữa 2 điểm của một cặp


# --------------------------------------------------------------------------
# Khớp đường thẳng bền vững (tương tự link_tracklets)
# --------------------------------------------------------------------------
def _transform(y, model):
    y = np.asarray(y, dtype=float)
    return np.log(np.maximum(y, S_FLOOR)) if model == "exp" else y


def _predict(tr, x):
    z = tr["intercept"] + tr["slope"] * np.asarray(x, dtype=float)
    return np.exp(z) if tr["model"] == "exp" else z


def fit_trend(x, y, tol, model: str = "linear", min_inliers: int = 4):
    """Khớp y(x) bằng đường thẳng (trong miền đã biến đổi) theo kiểu RANSAC trên mọi cặp điểm.

    tol: dung sai theo miền đã biến đổi (linear: đơn vị S; exp: đơn vị ln S, vd 0.25 ≈ ±28%).
    Trả về dict hoặc None nếu không đủ điểm:
      model, slope, intercept (trong miền biến đổi), se (sai số chuẩn độ dốc), rms (miền biến đổi),
      n, n_inliers, inliers (bool), span, disp (|slope|×span), degrading (bool), tol
    """
    x = np.asarray(x, dtype=float)
    z = _transform(y, model)
    ok = np.isfinite(x) & np.isfinite(z)
    x, z = x[ok], z[ok]
    n = len(x)
    if n < max(min_inliers, 3):
        return None

    best = None
    for a in range(n):
        for b in range(a + 1, n):
            dx = x[b] - x[a]
            if abs(dx) < MIN_DT_H:
                continue
            m = (z[b] - z[a]) / dx
            c = z[a] - m * x[a]
            res = z - (c + m * x)
            inl = np.abs(res) <= tol
            k = int(inl.sum())
            if k < min_inliers or np.ptp(x[inl]) < MIN_DT_H:
                continue
            rms = float(np.sqrt(np.mean(res[inl] ** 2)))
            key = (-k, rms)
            if best is None or key < best[0]:
                best = (key, inl)
    if best is None:
        return None

    inl = best[1]
    for _ in range(3):                                   # khớp lại + cập nhật tập điểm khớp
        m, c = np.polyfit(x[inl], z[inl], 1)
        new = np.abs(z - (c + m * x)) <= tol
        if new.sum() < min_inliers or np.array_equal(new, inl):
            break
        inl = new
    m, c = np.polyfit(x[inl], z[inl], 1)
    res = z[inl] - (c + m * x[inl])
    k = int(inl.sum())
    rms = float(np.sqrt(np.mean(res ** 2)))
    s = max(float(np.sqrt(np.sum(res ** 2) / max(k - 2, 1))), tol / 3.0)   # sàn tránh se ≈ 0
    sxx = float(np.sum((x[inl] - x[inl].mean()) ** 2))
    se = s / np.sqrt(sxx) if sxx > 0 else np.inf
    span = float(np.ptp(x))
    disp = abs(m) * span
    degrading = bool(m > 0 and disp > 2.0 * max(tol, rms) and m / se > 3.0)
    full_inl = np.zeros(ok.shape, bool)
    full_inl[np.flatnonzero(ok)[inl]] = True
    return {"model": model, "slope": float(m), "intercept": float(c), "se": float(se), "rms": rms,
            "n": int(n), "n_inliers": k, "inliers": full_inl, "span": span, "disp": float(disp),
            "degrading": degrading, "tol": float(tol), "x_ref": float(x[inl].mean()),
            "_x": x[inl], "_z": z[inl]}


# --------------------------------------------------------------------------
# Ước lượng giờ bay còn lại
# --------------------------------------------------------------------------
def _crossing_hours(slope, intercept, thr, model):
    """Giờ bay (tuyệt đối) tại đó đường xu hướng chạm ngưỡng thr; None nếu không bao giờ chạm."""
    if slope <= 1e-12:
        return None
    target = np.log(thr) if model == "exp" else thr
    return float((target - intercept) / slope)


def remaining_hours(tr, thr: float, x_now: float, n_boot: int = 300, seed: int = 0):
    """Số giờ bay còn lại tới khi S chạm `thr`, tính từ x_now.
    Trả về dict: hours (ước lượng), lo, hi (khoảng 10-90% theo bootstrap phần dư; hi=None nếu >20%
    lần mô phỏng không bao giờ chạm), already (đã vượt ngưỡng). None nếu xu hướng không suy giảm."""
    if tr is None or not tr["degrading"]:
        return None
    t_cross = _crossing_hours(tr["slope"], tr["intercept"], thr, tr["model"])
    if t_cross is None:
        return None
    now_val = float(_predict(tr, [x_now])[0])
    if now_val >= thr:
        return {"hours": 0.0, "lo": 0.0, "hi": 0.0, "already": True}
    point = max(t_cross - x_now, 0.0)

    rng = np.random.default_rng(seed)
    xi, zi = tr["_x"], tr["_z"]
    fit = tr["intercept"] + tr["slope"] * xi
    res = zi - fit
    draws, never = [], 0
    for _ in range(n_boot):
        zb = fit + rng.choice(res, size=len(res), replace=True)
        if np.ptp(xi) < MIN_DT_H:
            break
        m, c = np.polyfit(xi, zb, 1)
        t = _crossing_hours(m, c, thr, tr["model"])
        if t is None:
            never += 1
        else:
            draws.append(max(t - x_now, 0.0))
    if not draws:
        return {"hours": point, "lo": None, "hi": None, "already": False}
    lo = float(np.percentile(draws, 10))
    hi = None if never / n_boot > 0.2 else float(np.percentile(draws, 90))
    return {"hours": float(point), "lo": lo, "hi": hi, "already": False}


# --------------------------------------------------------------------------
# Chọn mô hình
# --------------------------------------------------------------------------
def fit_best(x, S, tol_S: float = 1.0, tol_rel: float = 0.25, min_inliers: int = 4):
    """Khớp cả hai mô hình, chọn mô hình có sai số trung vị tuyệt đối nhỏ hơn trên các điểm
    của CHÍNH cửa sổ (trong đơn vị S, để so sánh công bằng). Trả về (best, other) - có thể None."""
    lin = fit_trend(x, S, tol_S, "linear", min_inliers)
    exp = fit_trend(x, S, float(np.log1p(tol_rel)), "exp", min_inliers)
    cands = [t for t in (lin, exp) if t is not None]
    if not cands:
        return None, None
    xs, Ss = np.asarray(x, float), np.asarray(S, float)
    ok = np.isfinite(xs) & np.isfinite(Ss)

    def score(t):
        return float(np.median(np.abs(_predict(t, xs[ok]) - Ss[ok])))

    cands.sort(key=score)
    return cands[0], (cands[1] if len(cands) > 1 else None)


# --------------------------------------------------------------------------
# Phân tích cho từng drone từ bảng của health.analyze_fleet
# --------------------------------------------------------------------------
def stiffness_loss_pct(fn, fn0):
    """Độ cứng ∝ fn², nên mất độ cứng ≈ 1 − (fn/fn0)² (phần trăm). fn0 = tần số riêng của baseline."""
    fn = np.asarray(fn, dtype=float)
    return 100.0 * (1.0 - (fn / fn0) ** 2)


def analyze_trends(result, *, window: int = 15, min_points: int = 6, thresholds=None,
                   tol_S: float | None = None, tol_rel: float = 0.25, n_boot: int = 300,
                   min_S_now: float = health.HI_S_OK):
    """result: dict trả về của health.analyze_fleet. Với mỗi drone dùng `window` chuyến gần nhất
    KHÔNG thuộc baseline và có S hợp lệ.

    thresholds: (chú ý, cảnh báo, dừng bay) theo thang S; mặc định health.LEVEL_THRESHOLDS.
    tol_S: dung sai S cho mô hình tuyến tính; mặc định lấy từ độ phân tán S của baseline (LOO).
    min_S_now: chỉ coi là 'suy giảm' khi S ước lượng hiện tại ≥ mức này (chống cờ sai do S khỏe
               dao động ngẫu nhiên; mặc định = mức S được coi là còn khỏe của HI).

    Trả về dict:
      summary  DataFrame mỗi drone: drone_id, status, n_points, model, degrading, slope_S_per_h,
               S_now, onset_hours, stiffness_loss_pct, hours_to_warning, warning_lo, warning_hi,
               hours_to_stop, stop_lo, stop_hi
      trends   {drone_id: {'best':..., 'other':..., 'x':..., 'S':..., 'hours_to': {...}}} (để vẽ biểu đồ)
    """
    thr = tuple(thresholds or health.LEVEL_THRESHOLDS)
    t_warn, t_stop = thr[1], thr[2]
    tb, F = result["table"], result["features"]
    rows, trends = [], {}
    for drone, g in tb.groupby("drone_id"):
        g = g[(~g["is_baseline"]) & np.isfinite(g["S"])].sort_values("flight_hours").tail(window)
        bl = result["baselines"].get(drone)
        row = {"drone_id": drone, "n_points": len(g), "status": "Chưa đủ dữ liệu", "model": None,
               "degrading": False, "slope_S_per_h": np.nan, "S_now": np.nan, "onset_hours": np.nan,
               "stiffness_loss_pct": np.nan}
        for key in ("hours_to_warning", "warning_lo", "warning_hi",
                    "hours_to_stop", "stop_lo", "stop_hi"):
            row[key] = np.nan
        if bl is None or len(g) < min_points:
            rows.append(row)
            continue

        x, S = g["flight_hours"].to_numpy(float), g["S"].to_numpy(float)
        tol = tol_S
        if tol is None:
            loo = bl.loo_S[np.isfinite(bl.loo_S)]
            sig = 1.4826 * np.median(np.abs(loo - np.median(loo))) if len(loo) else 0.5
            tol = float(max(0.75, 2.0 * sig))
        best, other = fit_best(x, S, tol, tol_rel)
        if best is None:
            row["status"] = "Không khớp được xu hướng"
            rows.append(row)
            continue

        x_now = float(x[-1])
        row.update({"model": best["model"], "S_now": float(_predict(best, [x_now])[0])})
        if best["degrading"] and row["S_now"] < min_S_now:
            best["degrading"] = False                       # có dốc lên nhưng S vẫn trong vùng khỏe
        row["degrading"] = best["degrading"]
        slope_S = (best["slope"] if best["model"] == "linear"
                   else best["slope"] * row["S_now"])          # d(exp)/dx tại x_now
        row["slope_S_per_h"] = float(slope_S)

        # mất độ cứng ước lượng từ tần số riêng (vật lý, dễ giải thích hơn S)
        fn0 = float(np.nanmedian(F.loc[tb.index[(tb["drone_id"] == drone) & tb["is_baseline"]],
                                       "fn_strain_hz"]))
        fn_recent = F.loc[g.index[-min(3, len(g)):], "fn_strain_hz"]
        if np.isfinite(fn0) and fn_recent.notna().any():
            row["stiffness_loss_pct"] = float(stiffness_loss_pct(np.nanmedian(fn_recent), fn0))

        hours_to = {}
        if best["degrading"]:
            S_healthy = float(np.median(bl.loo_S[np.isfinite(bl.loo_S)])) if len(bl.loo_S) else 1.5
            t0 = _crossing_hours(best["slope"], best["intercept"], S_healthy, best["model"])
            row["onset_hours"] = float(t0) if t0 is not None else np.nan
            for label, th, k in (("warning", t_warn, "warning"), ("stop", t_stop, "stop")):
                r = remaining_hours(best, th, x_now, n_boot=n_boot)
                r = _widen_with_other(r, other, th, x_now)
                hours_to[label] = r
                if r is not None:
                    row[f"hours_to_{k}"] = r["hours"]
                    row[f"{k}_lo"] = np.nan if r["lo"] is None else r["lo"]
                    row[f"{k}_hi"] = np.nan if r["hi"] is None else r["hi"]
            row["status"] = ("Suy giảm - đã vượt ngưỡng cảnh báo"
                             if hours_to.get("warning") and hours_to["warning"]["already"]
                             else "Suy giảm")
        else:
            row["status"] = "Ổn định"
        rows.append(row)
        trends[drone] = {"best": best, "other": other, "x": x, "S": S, "hours_to": hours_to,
                         "thresholds": thr}
    return {"summary": pd.DataFrame(rows), "trends": trends}


def _widen_with_other(r, other, thr, x_now):
    """Mở rộng khoảng bất định để bao cả ước lượng của mô hình còn lại (sai số mô hình thường
    lớn hơn sai số do nhiễu mà bootstrap phần dư đo được)."""
    if r is None or r["already"] or other is None:
        return r
    t = _crossing_hours(other["slope"], other["intercept"], thr, other["model"])
    if t is None:
        return r
    alt = max(t - x_now, 0.0)
    r = dict(r)
    r["alt_hours"] = alt
    if r["lo"] is not None:
        r["lo"] = min(r["lo"], alt)
    if r["hi"] is not None:
        r["hi"] = max(r["hi"], alt)
    return r


def trend_curve(tr, x_from: float, x_to: float, n: int = 100):
    """Điểm (x, S) của đường xu hướng để vẽ (đã đổi về thang S)."""
    xs = np.linspace(x_from, x_to, n)
    return xs, _predict(tr, xs)
