"""Ước tính tích lũy mỏi vật liệu cho DroneGuard SHM: đếm chu trình Rainflow + quy tắc Miner.

Luồng cho mỗi chuyến bay (record của sensor_io), từng kênh biến dạng:
  1. nội suy mẫu xấu; tìm đoạn bay treo (signal_proc.hover_mask);
  2. Rainflow (ASTM E1049) trên chuỗi biến dạng (µε) -> các chu trình (biên độ, giá trị trung bình, số đếm);
  3. hiệu chỉnh ứng suất trung bình (Goodman, tùy chọn) -> biên độ tương đương;
  4. đường cong S-N dạng lũy thừa theo BIẾN DẠNG (ε-N, hợp với composite sợi carbon):
        N(Δε) = n_ref · (Δε_ref / Δε)^m
     tổn thương mỗi chu trình = số đếm / N  (Miner: D = Σ nᵢ/Nᵢ, hỏng khi D ≥ d_fail);
  5. tách tổn thương do RUNG khi bay treo (tính theo thời gian) và do TẠM THỜI (cất cánh/hạ cánh/sốc,
     mỗi chuyến một lần), rồi quy về một chuyến bay có độ dài `hours_per_flight`.

⚠ Rất quan trọng — tính hợp lệ:
  * Đường cong S-N ở đây KHÔNG phải số liệu vật liệu thật. Hàm calibrate đặt Δε_ref sao cho các chuyến
    baseline có tuổi thọ mục tiêu (mặc định 2.000 giờ bay). Do đó "% tuổi thọ đã dùng" là MINH HỌA;
    muốn có số tuyệt đối phải thay bằng đường cong ε-N đo thí nghiệm mỏi mẫu sợi carbon thật.
  * Đáng tin hơn là tốc độ tiêu hao RELATIVE so với baseline (rate_ratio): chỉ phụ thuộc số mũ m
    (CFRP thường m ≈ 8-15, đường cong rất phẳng nên tổn thương cực nhạy với biên độ) và tải đo được.
  * Miner tuyến tính bỏ qua tương tác chuỗi tải, hư hỏng từng pha (tách lớp, nứt nền) và ảnh hưởng nhiệt/ẩm.
  * Biên độ lấy từ chỉ 4 điểm dán cảm biến; điểm tới hạn thật có thể khác.

Không import streamlit; thuần numpy/pandas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import sensor_io
import signal_proc

DEFAULT_M = 10.0               # số mũ đường cong ε-N [Giả định, CFRP ~ 8-15]
DEFAULT_GATE_UE = 3.0          # bỏ chu trình nhỏ hơn mức này (≈ 2σ nhiễu đo) [Giả định]
DEFAULT_EPS_ULT_UE = 12000.0   # biến dạng phá hủy tĩnh dùng cho Goodman [Giả định]
DEFAULT_TARGET_LIFE_H = 2000.0
DEFAULT_D_FAIL = 1.0
_REF_UE = 100.0                # Δε_ref tạm khi tính "đơn vị tổn thương thô", sẽ hiệu chuẩn lại


# --------------------------------------------------------------------------
# Rainflow (ASTM E1049, phương pháp 3 điểm trên chuỗi điểm quay đầu)
# --------------------------------------------------------------------------
def turning_points(x, gate: float = 0.0):
    """Chuỗi cực trị (đỉnh/đáy) của x, bỏ các đảo chiều có biên độ < gate (lọc trễ)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return x.copy()
    keep = np.concatenate([[True], np.diff(x) != 0])        # nén các giá trị lặp liên tiếp
    y = x[keep]
    if len(y) < 3:
        return y.copy()
    s = np.sign(np.diff(y))
    rev = 1 + np.flatnonzero(s[1:] != s[:-1])
    tp = np.concatenate([[y[0]], y[rev], [y[-1]]])
    if gate <= 0 or len(tp) < 3:
        return tp
    out = [tp[0]]
    for p in tp[1:]:
        if len(out) == 1:
            if abs(p - out[0]) >= gate:
                out.append(p)
            continue
        direction = np.sign(out[-1] - out[-2])
        if np.sign(p - out[-1]) == direction:                # cùng chiều -> kéo dài cực trị
            out[-1] = p
        elif abs(p - out[-1]) >= gate:
            out.append(p)
    return np.asarray(out)


def rainflow(x, gate: float = 0.0):
    """Đếm chu trình Rainflow. Trả về mảng (K, 3): [khoảng Δ, trung bình, số đếm] với số đếm 1.0
    (chu trình đầy đủ) hoặc 0.5 (nửa chu trình, gồm phần dư cuối chuỗi)."""
    tp = turning_points(x, gate)
    stack, cycles = [], []
    for p in tp:
        stack.append(float(p))
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:                              # Y chứa điểm bắt đầu -> nửa chu trình
                cycles.append((Y, 0.5 * (stack[-3] + stack[-2]), 0.5))
                stack.pop(0)
            else:                                            # chu trình đầy đủ, bỏ 2 điểm tạo Y
                cycles.append((Y, 0.5 * (stack[-3] + stack[-2]), 1.0))
                del stack[-3:-1]
    for a, b in zip(stack[:-1], stack[1:]):                  # phần dư -> nửa chu trình
        cycles.append((abs(b - a), 0.5 * (a + b), 0.5))
    return np.asarray(cycles, dtype=float).reshape(-1, 3)


# --------------------------------------------------------------------------
# Đường cong ε-N và Miner
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SNCurve:
    """N(Δε) = n_ref · (delta_ref / Δε)^m, Δε là khoảng biến dạng (µε) đã hiệu chỉnh trung bình."""
    delta_ref_ue: float = _REF_UE
    n_ref: float = 1.0e6
    m: float = DEFAULT_M
    eps_ult_ue: float = DEFAULT_EPS_ULT_UE
    goodman: bool = True


def equivalent_range(cycles, curve: SNCurve):
    """Khoảng biến dạng tương đương sau hiệu chỉnh trung bình Goodman (chỉ khi trung bình > 0)."""
    rng_ = cycles[:, 0]
    if not curve.goodman:
        return rng_
    mean = cycles[:, 1]
    factor = np.clip(1.0 - np.maximum(mean, 0.0) / curve.eps_ult_ue, 0.1, 1.0)
    return rng_ / factor


def damage_from_cycles(cycles, curve: SNCurve) -> float:
    """Tổn thương Miner D = Σ nᵢ / Nᵢ của một tập chu trình."""
    if len(cycles) == 0:
        return 0.0
    de = equivalent_range(cycles, curve)
    return float(np.sum(cycles[:, 2] * (de / curve.delta_ref_ue) ** curve.m / curve.n_ref))


def range_histogram(cycles, bins):
    """Số chu trình (có trọng số 0.5/1) theo các khoảng biên độ `bins` (mảng biên, µε)."""
    if len(cycles) == 0:
        return np.zeros(len(bins) - 1)
    h, _ = np.histogram(cycles[:, 0], bins=bins, weights=cycles[:, 2])
    return h


# --------------------------------------------------------------------------
# Tổn thương của một chuyến bay
# --------------------------------------------------------------------------
def record_damage(rec, curve: SNCurve | None = None, *, gate_ue: float = DEFAULT_GATE_UE,
                  hist_bins=None):
    """Tổn thương thô (theo curve đã cho) của MỘT record, tách rung bay treo và tạm thời.

    Record được coi là mẫu có cùng tỉ lệ pha với cả chuyến bay: tổn thương rung tính theo tỉ lệ thời gian
    bay treo, tổn thương tạm thời (cất cánh, hạ cánh, sốc) tính một lần mỗi chuyến.
    Trả về dict: hover_per_s (4,), trans (4,), hover_frac, hover_s, hist (4, n_bin) hoặc None.
    """
    curve = curve or SNCurve()
    S, _ = signal_proc.fill_bad(rec["strain"], rec["bad_strain"])
    fs = rec["fs"]
    static, _ = signal_proc.split_static_dynamic(S, fs)
    hov = signal_proc.hover_mask(static, fs)
    hover_s = float(hov.sum() / fs)
    d_hov = np.zeros(sensor_io.N_STRAIN)
    d_all = np.zeros(sensor_io.N_STRAIN)
    hist = None if hist_bins is None else np.zeros((sensor_io.N_STRAIN, len(hist_bins) - 1))
    for k in range(sensor_io.N_STRAIN):
        c_all = rainflow(S[k], gate_ue)
        c_hov = rainflow(S[k, hov], gate_ue)
        d_all[k] = damage_from_cycles(c_all, curve)
        d_hov[k] = damage_from_cycles(c_hov, curve)
        if hist is not None:
            hist[k] = range_histogram(c_all, hist_bins)
    return {"hover_per_s": d_hov / max(hover_s, 1e-9),
            "trans": np.maximum(d_all - d_hov, 0.0),
            "hover_frac": hover_s / rec["duration"], "hover_s": hover_s, "hist": hist}


def flight_damage(rd, hours_per_flight: float):
    """Quy tổn thương của record về một chuyến bay dài `hours_per_flight` giờ -> mảng (4,)."""
    hover_time_s = hours_per_flight * 3600.0 * rd["hover_frac"]
    return rd["hover_per_s"] * hover_time_s + rd["trans"]


def _hours_per_flight(hours, default: float = 1.0):
    """Khoảng giờ bay giữa các record liên tiếp (mỗi record đại diện cho khoảng đó); phần tử đầu = trung vị."""
    h = np.asarray(hours, dtype=float)
    if len(h) < 2:
        return np.full(len(h), default)
    d = np.diff(h)
    d = np.where(d > 0, d, np.nan)
    med = np.nanmedian(d) if np.isfinite(d).any() else default
    out = np.concatenate([[med], np.where(np.isfinite(d), d, med)])
    return out


# --------------------------------------------------------------------------
# Phân tích cho cả đội bay
# --------------------------------------------------------------------------
def analyze_fatigue(records, is_baseline=None, *, m: float = DEFAULT_M,
                    gate_ue: float = DEFAULT_GATE_UE, goodman: bool = True,
                    eps_ult_ue: float = DEFAULT_EPS_ULT_UE, n_baseline: int = 10,
                    target_life_h: float = DEFAULT_TARGET_LIFE_H, d_fail: float = DEFAULT_D_FAIL,
                    hours_per_flight=None, hist_bins=None, raw=None):
    """Tích lũy mỏi theo từng drone và từng kênh biến dạng.

    is_baseline: mảng bool theo records (vd health.analyze_fleet(...)["table"]["is_baseline"]); nếu None
                 dùng n_baseline chuyến sớm nhất mỗi drone.
    Hiệu chuẩn: nhân mọi tổn thương với hệ số sao cho chuyến baseline (trung vị của kênh tệ nhất, toàn đội)
                dùng hết d_fail sau `target_life_h` giờ bay. ĐÂY LÀ GIẢ ĐỊNH MINH HỌA, xem docstring module.
    raw: kết quả tính thô `raw_damage(...)` đã có để tránh đếm lại khi chỉ đổi target_life_h/d_fail.

    Trả về dict: table (DataFrame mỗi chuyến), raw, scale, curve_info.
    """
    if raw is None:
        raw = raw_damage(records, m=m, gate_ue=gate_ue, goodman=goodman, eps_ult_ue=eps_ult_ue,
                         hist_bins=hist_bins)
    n = len(records)
    drones = [r["drone_id"] for r in records]
    hours = np.array([r["flight_hours"] for r in records], float)
    H = np.zeros(n)
    base = np.zeros(n, bool)
    for d in sorted(set(drones)):
        ids = sorted((i for i in range(n) if drones[i] == d), key=lambda i: hours[i])
        H[ids] = (np.full(len(ids), float(hours_per_flight)) if hours_per_flight
                  else _hours_per_flight(hours[ids]))
        if is_baseline is None:
            base[ids[:n_baseline]] = True
        else:
            base[ids] = np.asarray(is_baseline, bool)[ids]
    Draw = np.vstack([flight_damage(raw["rd"][i], H[i]) for i in range(n)])          # (n, 4)
    ref = np.median(Draw[base].max(axis=1) / H[base]) if base.any() else np.median(Draw.max(axis=1) / H)
    scale = (d_fail / target_life_h) / ref if ref > 0 else 1.0                       # D_cal = D_raw × scale
    D = Draw * scale
    names = sensor_io.STRAIN_NAMES
    df = pd.DataFrame({"index": [r["index"] for r in records], "name": [r["name"] for r in records],
                       "drone_id": drones, "flight_hours": hours, "hours_in_interval": H,
                       "is_baseline": base})
    for k, nm in enumerate(names):
        df[f"D_{nm}"] = D[:, k]
    df["D_max"] = D.max(axis=1)
    df["worst_channel"] = [names[int(k)] for k in D.argmax(axis=1)]
    rate_ref = np.median(df.loc[base, "D_max"] / df.loc[base, "hours_in_interval"]) if base.any() else np.nan
    df["rate_ratio"] = (df["D_max"] / df["hours_in_interval"]) / rate_ref if rate_ref > 0 else np.nan

    # --- chuẩn hóa theo tải: tổn thương ∝ (khối lượng toàn phần)^m nên tải thay đổi làm rate_ratio nhảy mạnh
    pay = np.array([r["payload_kg"] for r in records], float)
    pay_ref = np.nanmedian(pay[base]) if (base.any() and np.isfinite(pay[base]).any()) else np.nan
    if np.isfinite(pay_ref):
        load_factor = np.where(np.isfinite(pay),
                               ((signal_proc.DRONE_MASS_KG + pay) / (signal_proc.DRONE_MASS_KG + pay_ref)) ** m, 1.0)
    else:
        load_factor = np.ones(n)
    df["payload_kg"] = pay
    df["load_factor"] = load_factor
    df["rate_ratio_adj"] = df["rate_ratio"] / load_factor

    # --- tập trung tổn thương theo kênh: tỉ trọng từng kênh so với tỉ trọng baseline (không phụ thuộc tải chung)
    Dsum = D.sum(axis=1, keepdims=True)
    share = np.divide(D, Dsum, out=np.zeros_like(D), where=Dsum > 0)
    base_share = np.median(share[base], axis=0) if base.any() else np.full(sensor_io.N_STRAIN, np.nan)
    conc = share / np.where(base_share > 0, base_share, np.nan)
    df["conc_max"] = np.nanmax(conc, axis=1)
    df["conc_channel"] = [names[int(np.nanargmax(c))] if np.isfinite(c).any() else None for c in conc]
    for k, nm in enumerate(names):
        df[f"cum_{nm}"] = np.nan
    df["cum_max"] = np.nan
    for d, g in df.groupby("drone_id"):
        g = g.sort_values("flight_hours")
        for nm in names:
            df.loc[g.index, f"cum_{nm}"] = g[f"D_{nm}"].cumsum()
        df.loc[g.index, "cum_max"] = df.loc[g.index, [f"cum_{nm}" for nm in names]].max(axis=1)
    df["life_used_pct"] = 100.0 * df["cum_max"] / d_fail
    return {"table": df, "raw": raw, "scale": float(scale), "d_fail": float(d_fail),
            "target_life_h": float(target_life_h), "m": float(m)}


def raw_damage(records, *, m: float = DEFAULT_M, gate_ue: float = DEFAULT_GATE_UE,
               goodman: bool = True, eps_ult_ue: float = DEFAULT_EPS_ULT_UE, hist_bins=None):
    """Bước nặng: Rainflow cho mọi chuyến bay (chưa hiệu chuẩn). Cache kết quả này khi chỉ đổi
    target_life_h hoặc d_fail."""
    curve = SNCurve(m=m, goodman=goodman, eps_ult_ue=eps_ult_ue)
    return {"rd": [record_damage(r, curve, gate_ue=gate_ue, hist_bins=hist_bins) for r in records],
            "m": m, "gate_ue": gate_ue, "goodman": goodman, "eps_ult_ue": eps_ult_ue}


def remaining_life(g: pd.DataFrame, d_fail: float = DEFAULT_D_FAIL, window: int = 5):
    """Giờ bay còn lại tới khi kênh tệ nhất chạm d_fail, ngoại suy theo tốc độ tiêu hao GẦN ĐÂY.

    g: bảng một drone (đã sắp theo giờ bay) từ analyze_fatigue. Trả về dict:
      hours (theo tốc độ trung bình `window` chuyến gần nhất), hours_pessimistic (theo chuyến nhanh nhất
      trong cửa sổ), rate_now (D/giờ), consumed (D hiện tại). Nếu đã vượt d_fail: hours = 0.
    Không tính tới việc hư hỏng tăng tốc, nên thường LẠC QUAN khi suy giảm đang diễn ra.
    """
    g = g.sort_values("flight_hours")
    if g.empty:
        return None
    consumed = float(g["cum_max"].iloc[-1])
    if consumed >= d_fail:
        return {"hours": 0.0, "hours_pessimistic": 0.0, "rate_now": np.nan, "consumed": consumed}
    tail = g.tail(window)
    rates = tail["D_max"].to_numpy() / tail["hours_in_interval"].to_numpy()
    mean_rate, max_rate = float(np.mean(rates)), float(np.max(rates))
    left = d_fail - consumed
    return {"hours": left / mean_rate if mean_rate > 0 else np.nan,
            "hours_pessimistic": left / max_rate if max_rate > 0 else np.nan,
            "rate_now": mean_rate, "consumed": consumed}
