"""Biểu đồ matplotlib cho app DroneGuard SHM (thay viz.py của Planet X Hunter).

Mọi hàm trả về matplotlib Figure; không import streamlit nên kiểm thử được độc lập.
Nhãn chữ truyền qua dict `L` để app đổi ngôn ngữ (vi/en) mà không phải sửa ở đây.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json

import sensor_io
import trend as trend_mod

LEVEL_COLORS = ["#2e9e5b", "#d9a400", "#f08a24", "#d63a2f"]
MAX_POINTS = 6000


def _runs(mask):
    """Các đoạn liên tiếp True của mảng bool -> list (start, end) theo chỉ số mẫu (end không gồm)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

def fig_monitor(tb, thresholds, L):
    """tb: bảng analyze_fleet của MỘT drone (đã sắp theo giờ bay). Hai ô: điểm S và chỉ số HI."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    x = tb["flight_hours"].to_numpy(float)
    S = tb["S"].to_numpy(float)
    ok = np.isfinite(S)

    if not ok.any():
        a1.text(0.5, 0.5, L["no_data"], transform=a1.transAxes, ha="center", va="center", color="#666")
        a2.text(0.5, 0.5, L["no_data"], transform=a2.transAxes, ha="center", va="center", color="#666")
        a1.set_ylabel(L["score_S"])
        a2.set_ylabel("HI")
        a2.set_xlabel(L["flight_hours"])
        fig.tight_layout()
        return fig

    a1.plot(x[ok], S[ok], color="#888", lw=1, zorder=1)
    for lv in range(4):
        m = ok & (tb["level_confirmed"].to_numpy() == lv)
        if m.any():
            a1.scatter(x[m], S[m], s=28, color=LEVEL_COLORS[lv], zorder=3, label=L["levels"][lv])
    base = tb["is_baseline"].to_numpy(bool)
    if base.any():
        if x[base].min() == x[base].max():
            a1.axvline(x[base].min(), color="#4a78c2", alpha=0.35, lw=4, label=L["baseline"])
        else:
            a1.axvspan(x[base].min(), x[base].max(), color="#4a78c2", alpha=0.10, label=L["baseline"])
    for t, c, name in zip(thresholds, LEVEL_COLORS[1:], L["levels"][1:]):
        a1.axhline(t, color=c, ls="--", lw=1)
        a1.text(0.995, t, f" {name}", color=c, va="bottom", ha="right", fontsize=8,
                transform=a1.get_yaxis_transform())
    a1.set_ylabel(L["score_S"])
    a1.legend(loc="upper left", fontsize=8, ncol=2)
    a1.grid(alpha=0.25)

    hi = tb["HI"].to_numpy(float)
    a2.plot(x[ok], hi[ok], color="#444", lw=1.4)
    a2.fill_between(x[ok], hi[ok], 0, color="#4a78c2", alpha=0.15)
    a2.set_ylim(0, 105)
    a2.set_ylabel("HI")
    a2.set_xlabel(L["flight_hours"])
    a2.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_flight(rec, info, L):
    """Tín hiệu một chuyến bay: 4 kênh biến dạng + gia tốc trục z. Tô xanh đoạn bay treo (dùng để
    phân tích), tô đỏ các mẫu xấu."""
    fs = rec["fs"]
    n = rec["strain"].shape[1]
    t = np.arange(n) / fs
    step = max(1, n // MAX_POINTS)
    fig, axes = plt.subplots(5, 1, figsize=(9, 7.5), sharex=True)
    series = [(rec["strain"][k], rec["bad_strain"][k], f"{sensor_io.STRAIN_NAMES[k]} (µε)")
              for k in range(sensor_io.N_STRAIN)]
    series.append((rec["accel"][2], rec["bad_accel"][2], "az (g)"))
    hov = _runs(info["mask"])
    for ax, (y, bad, name) in zip(axes, series):
        ax.plot(t[::step], y[::step], lw=0.5, color="#1f3b73")
        for s, e in hov:
            ax.axvspan(t[s], t[min(e, n - 1)], color="#2e9e5b", alpha=0.08)
        for s, e in _runs(bad):
            ax.axvspan(t[s], t[min(e, n - 1)], color="#d63a2f", alpha=0.35)
        ax.set_ylabel(name, fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel(L["time_s"])
    axes[0].set_title(L["flight_plot_note"], fontsize=9)
    fig.tight_layout()
    return fig


def fig_psd(f, p, f_base, p_base, fn, fn_base, rpm, L, fmax=150.0):
    """PSD động (đã lọc notch) của chuyến đang xem so với trung vị PSD các chuyến baseline."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    m = f <= fmax
    if f_base is not None and p_base is not None:
        mb = f_base <= fmax
        ax.semilogy(f_base[mb], p_base[mb], color="#4a78c2", lw=1.6, label=L["psd_baseline"])
    ax.semilogy(f[m], p[m], color="#d63a2f", lw=1.2, label=L["psd_flight"])
    if np.isfinite(fn):
        ax.axvline(fn, color="#d63a2f", ls="--", lw=1)
    if fn_base is not None and np.isfinite(fn_base):
        ax.axvline(fn_base, color="#4a78c2", ls="--", lw=1)
    if np.isfinite(rpm) and rpm > 0:
        for h in (1, 2, 3):
            fh = h * rpm / 60.0
            if fh <= fmax:
                ax.axvline(fh, color="#999", ls=":", lw=0.8)
        ax.text(rpm / 60.0, ax.get_ylim()[1], " " + L["notch_note"], fontsize=7, color="#777", va="top")
    ax.set_xlabel(L["freq_hz"])
    ax.set_ylabel(L["psd_axis"])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    return fig


def fig_zscores(z, L, top: int = 12, z_alert: float = 3.0):
    zz = z.dropna()
    if zz.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, L["no_data"], ha="center")
        ax.axis("off")
        return fig
    sel = zz.reindex(zz.abs().sort_values(ascending=False).index[:top])[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(sel) + 1.2))
    colors = ["#d63a2f" if abs(v) >= z_alert else "#8aa" for v in sel.values]
    ax.barh(sel.index, sel.values, color=colors)
    for v in (-z_alert, z_alert):
        ax.axvline(v, color="#888", ls="--", lw=0.8)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlabel(L["zscore"])
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    return fig


def fig_trend(entry, L):
    """entry: trends[drone] của trend.analyze_trends. Điểm S (khớp/ngoại lai), đường xu hướng
    + ngoại suy tới ngưỡng, mô hình còn lại (nét đứt), vạch dự báo chạm ngưỡng."""
    x, S = entry["x"], entry["S"]
    best, other = entry["best"], entry["other"]
    thr = entry["thresholds"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    inl = best["inliers"]
    ax.scatter(x[inl], S[inl], s=26, color="#1f3b73", label=L["pts_fit"], zorder=3)
    if (~inl).any():
        ax.scatter(x[~inl], S[~inl], s=26, facecolors="none", edgecolors="#999", label=L["pts_out"], zorder=3)

    x_now = float(x[-1])
    horizon = x_now + 10.0
    for key in ("warning", "stop"):
        r = entry["hours_to"].get(key)
        if r and np.isfinite(r["hours"]):
            horizon = max(horizon, x_now + 1.4 * (r["hi"] if r["hi"] is not None else r["hours"] * 1.6))
    horizon = min(horizon, x_now + 4.0 * max(np.ptp(x), 10.0))
    xs, ys = trend_mod.trend_curve(best, float(x.min()), horizon)
    ax.plot(xs, ys, color="#1f3b73", lw=1.6, label=f"{L['model_' + best['model']]}")
    if other is not None:
        xo, yo = trend_mod.trend_curve(other, float(x.min()), horizon)
        ax.plot(xo, yo, color="#1f3b73", lw=1, ls="--", alpha=0.6, label=f"{L['model_' + other['model']]} ({L['alt']})")
    for t, c, name in zip(thr[1:], LEVEL_COLORS[2:], L["levels"][2:]):
        ax.axhline(t, color=c, ls="--", lw=1)
        ax.text(horizon, t, f" {name}", color=c, va="bottom", ha="right", fontsize=8)
    for key, c in (("warning", LEVEL_COLORS[2]), ("stop", LEVEL_COLORS[3])):
        r = entry["hours_to"].get(key)
        if r and not r["already"] and np.isfinite(r["hours"]):
            ax.axvline(x_now + r["hours"], color=c, lw=1.2)
            if r["lo"] is not None and r["hi"] is not None:
                ax.axvspan(x_now + r["lo"], x_now + r["hi"], color=c, alpha=0.12)
    ax.axvline(x_now, color="#888", ls=":", lw=1)
    ymax = max(thr[2] * 1.25, float(np.nanmax(S)) * 1.1)
    ax.set_ylim(0, ymax)
    ax.set_xlabel(L["flight_hours"])
    ax.set_ylabel(L["score_S"])
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_validation(df, thresholds, L):
    """df: cột sev (mức hư hỏng thật), S, is_baseline. Đánh giá phát hiện bằng sự thật nền của mô phỏng."""
    fig, ax = plt.subplots(figsize=(9, 4))
    nb = ~df["is_baseline"].to_numpy(bool)
    ax.scatter(df["sev"][nb], df["S"][nb], s=14, color="#1f3b73", alpha=0.6, label=L["flights"])
    for t, c, name in zip(thresholds, LEVEL_COLORS[1:], L["levels"][1:]):
        ax.axhline(t, color=c, ls="--", lw=1)
        ax.text(df["sev"].max(), t, f" {name}", color=c, va="bottom", ha="right", fontsize=8)
    ax.set_xlabel(L["true_severity"])
    ax.set_ylabel(L["score_S"])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


CHANNEL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]


def fig_fatigue(g, d_fail, L, conc_alert: float = 1.5):
    """g: bảng mỏi của MỘT drone (sắp theo giờ bay). Trái: % tuổi thọ đã dùng theo kênh. Phải: chỉ số tập
    trung tổn thương theo kênh so với baseline (1.0 = như baseline)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    x = g["flight_hours"].to_numpy(float)
    top = 0.0
    for k, nm in enumerate(sensor_io.STRAIN_NAMES):
        y = 100.0 * g[f"cum_{nm}"].to_numpy(float) / d_fail
        top = max(top, float(np.nanmax(y)))
        a1.plot(x, y, color=CHANNEL_COLORS[k], lw=1.6, label=nm)
    if top > 40:
        a1.axhline(100.0, color="#d63a2f", ls="--", lw=1)
    a1.set_ylim(0, max(top * 1.15, 1.0))
    a1.set_xlabel(L["flight_hours"])
    a1.set_ylabel(L["life_used_axis"])
    a1.legend(fontsize=8, ncol=4, loc="upper left")
    a1.grid(alpha=0.25)

    conc = g["conc_max"].to_numpy(float)
    chan = g["conc_channel"].tolist()
    a2.plot(x, conc, color="#888", lw=1, zorder=1)
    for k, nm in enumerate(sensor_io.STRAIN_NAMES):
        m = np.array([c == nm for c in chan])
        if m.any():
            a2.scatter(x[m], conc[m], s=24, color=CHANNEL_COLORS[k], label=nm, zorder=3)
    a2.axhline(1.0, color="#4a78c2", ls=":", lw=1)
    a2.axhline(conc_alert, color="#f08a24", ls="--", lw=1)
    a2.text(x.max(), conc_alert, " " + L["conc_alert"], color="#f08a24", va="bottom", ha="right", fontsize=8)
    a2.set_xlabel(L["flight_hours"])
    a2.set_ylabel(L["conc_axis"])
    a2.legend(fontsize=8, ncol=4, loc="upper left")
    a2.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_rainflow(edges, counts_sel, counts_base, L, channel: str):
    """Số chu trình theo khoảng biên độ (µε) của một kênh: chuyến đang xem so với trung vị baseline."""
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = (edges[1:] - edges[:-1]) * 0.42
    fig, ax = plt.subplots(figsize=(9, 3.4))
    if counts_base is not None:
        ax.bar(centers, counts_base, width=widths * 2, color="#4a78c2", alpha=0.35, label=L["psd_baseline"])
    ax.bar(centers, counts_sel, width=widths, color="#d63a2f", alpha=0.85, label=f"{L['psd_flight']} ({channel})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(L["range_axis"])
    ax.set_ylabel(L["cycles_axis"])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    return fig

def ansys_drone_html(gd, gf, z_df, F_df, lang: str = "vi") -> str:
    """Tạo trình mô phỏng biến dạng & phân bố ứng suất kiểu ANSYS (HTML5 Canvas + JS).
    Tự động chạy qua lịch sử giờ bay của drone, hiển thị lưới phần tử, thang màu ứng suất
    và độ võng/rung động phóng đại của 4 tay đòn S1..S4.
    """
    gd = gd.sort_values("flight_hours")
    gf_idx = gf.set_index(gf.index)
    frames = []

    for idx, row in gd.iterrows():
        hours = float(row["flight_hours"])
        hi = float(row["HI"]) if np.isfinite(row["HI"]) else 100.0
        s_score = float(row["S"]) if np.isfinite(row["S"]) else 0.0
        fn = float(F_df.loc[idx, "fn_strain_hz"]) if np.isfinite(F_df.loc[idx, "fn_strain_hz"]) else 35.0

        arm_stress = []
        arm_static = []
        arm_vib = []

        for nm in sensor_io.STRAIN_NAMES:
            # 1. Mức mất ổn định / ứng suất chuẩn hóa [0..1] (0 = Xanh ANSYS, 1 = Đỏ ANSYS)
            z_loc = float(z_df.loc[idx, f"loc_{nm}"]) if np.isfinite(z_df.loc[idx, f"loc_{nm}"]) else 0.0
            z_rms = float(z_df.loc[idx, f"band_rms_{nm}"]) if np.isfinite(z_df.loc[idx, f"band_rms_{nm}"]) else 0.0
            fat_used = float(gf_idx.loc[idx, f"cum_{nm}"]) if idx in gf_idx.index else 0.0

            # Kết hợp tín hiệu bất thường tức thời + tích lũy mỏi dài hạn
            instability = max(0.0, z_loc) * 0.14 + max(0.0, z_rms) * 0.08 + min(1.0, fat_used) * 0.65
            # Nền ứng suất làm việc cơ bản (khoảng 0.12 - 0.22 khi drone khỏe)
            stress_val = float(np.clip(0.15 + instability, 0.05, 1.0))
            arm_stress.append(round(stress_val, 3))

            # 2. Độ võng tĩnh & biên độ rung động
            st_kg = float(F_df.loc[idx, f"static_per_kg_{nm}"]) if np.isfinite(F_df.loc[idx, f"static_per_kg_{nm}"]) else 16.0
            b_rms = float(F_df.loc[idx, f"band_rms_{nm}"]) if np.isfinite(F_df.loc[idx, f"band_rms_{nm}"]) else 8.0
            arm_static.append(round(st_kg, 2))
            arm_vib.append(round(b_rms, 2))

        frames.append({
            "name": str(row["name"]),
            "hours": round(hours, 1),
            "hi": round(hi, 1),
            "S": round(s_score, 2),
            "fn": round(fn, 1),
            "stress": arm_stress,
            "static": arm_static,
            "vib": arm_vib,
        })

    labels = {
        "vi": {
            "play": "▶ Chạy theo thời gian", "pause": "⏸ Tạm dừng",
            "flight": "Chuyến bay:", "scale": "Phóng đại biến dạng:",
            "view": "Góc nhìn:", "iso": "3D Nghiêng (thấy độ võng)", "top": "2D Mặt bằng",
            "legend": "ỨNG SUẤT / MẤT ỔN ĐỊNH KẾT CẤU (ANSYS SCALE)",
            "unit": "Giờ bay", "hi": "Chỉ số HI", "fn": "Tần số riêng",
            "status_ok": "KẾT CẤU ỔN ĐỊNH", "status_warn": "TẬP TRUNG ỨNG SUẤT", "status_crit": "MẤT ỔN ĐỊNH CỤC BỘ"
        },
        "en": {
            "play": "▶ Play Timeline", "pause": "⏸ Pause",
            "flight": "Flight:", "scale": "Deformation Scale:",
            "view": "View:", "iso": "3D Isometric (Deflection)", "top": "2D Top-Down",
            "legend": "STRUCTURAL STRESS / INSTABILITY (ANSYS SCALE)",
            "unit": "Flight Hours", "hi": "Health Index", "fn": "Natural Freq",
            "status_ok": "STRUCTURALLY STABLE", "status_warn": "STRESS CONCENTRATION", "status_crit": "LOCAL INSTABILITY"
        }
    }[lang if lang in ("vi", "en") else "vi"]

    payload = json.dumps({"frames": frames, "L": labels})

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; height: 540px; overflow: hidden;
               font-family: 'Segoe UI', system-ui, sans-serif; background: #0e1117; color: #e6edf3; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; padding: 10px 14px;
              background: #161b22; border: 1px solid #30363d; border-radius: 8px 8px 0 0; font-size: 13px; }}
  button {{ background: #238636; color: #fff; border: none; padding: 6px 14px; border-radius: 6px;
            cursor: pointer; font-weight: 600; }}
  button:hover {{ background: #2ea043; }}
  input[type=range] {{ accent-color: #58a6ff; cursor: pointer; }}
  select {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; padding: 4px 8px; border-radius: 4px; }}
  canvas {{ display: block; width: 100%; height: 485px;
            background: radial-gradient(circle at center, #1b2432 0%, #0b0f17 100%);
            border: 1px solid #30363d; border-top: none; border-radius: 0 0 8px 8px; }}
</style>
</head>
<body>
<div class="toolbar">
  <button id="btnPlay">{labels['pause']}</button>
  <div>
    <span>{labels['flight']}</span>
    <input type="range" id="sldFrame" min="0" max="{max(0, len(frames)-1)}" value="0" style="width:170px; vertical-align:middle;">
    <strong id="lblFrame">1/{len(frames)}</strong>
  </div>
  <div>
    <span>{labels['scale']}</span>
    <input type="range" id="sldScale" min="1" max="40" value="20" style="width:100px; vertical-align:middle;">
    <strong id="lblScale">20x</strong>
  </div>
  <div>
    <span>{labels['view']}</span>
    <select id="selView">
      <option value="iso">{labels['iso']}</option>
      <option value="top">{labels['top']}</option>
    </select>
  </div>
</div>
<canvas id="feaCanvas"></canvas>

<script>
const DATA = {payload};
const frames = DATA.frames;
const L = DATA.L;

const canvas = document.getElementById('feaCanvas');
const ctx = canvas.getContext('2d');
const btnPlay = document.getElementById('btnPlay');
const sldFrame = document.getElementById('sldFrame');
const lblFrame = document.getElementById('lblFrame');
const sldScale = document.getElementById('sldScale');
const lblScale = document.getElementById('lblScale');
const selView = document.getElementById('selView');

let playing = true;
let frameFloat = 0.0;
let lastTime = performance.now();

btnPlay.onclick = () => {{
  playing = !playing;
  btnPlay.textContent = playing ? L.pause : L.play;
}};
sldFrame.oninput = () => {{
  playing = false;
  btnPlay.textContent = L.play;
  frameFloat = parseFloat(sldFrame.value);
}};
sldScale.oninput = () => {{ lblScale.textContent = sldScale.value + 'x'; }};

// Bảng màu chuẩn ANSYS Jet (0.0: Xanh dương -> Xanh ngọc -> Xanh lá -> Vàng -> 1.0: Đỏ)
function ansysColor(t, alpha=1.0) {{
  t = Math.max(0, Math.min(1, t));
  let r = 0, g = 0, b = 0;
  if (t < 0.25) {{
    r = 0; g = Math.round(255 * (t / 0.25)); b = 255;
  }} else if (t < 0.5) {{
    r = 0; g = 255; b = Math.round(255 * (1 - (t - 0.25) / 0.25));
  }} else if (t < 0.75) {{
    r = Math.round(255 * ((t - 0.5) / 0.25)); g = 255; b = 0;
  }} else {{
    r = 255; g = Math.round(255 * (1 - (t - 0.75) / 0.25)); b = 0;
  }}
  return `rgba(${{r}},${{g}},${{b}},${{alpha}})`;
}}

function project(x, y, z, cx, cy, isIso) {{
  if (!isIso) {{
    return {{ px: cx + x, py: cy + y }};
  }}
  // Phép chiếu trục đo 2.5D giúp nhìn rõ độ võng theo trục Z
  const angle = Math.PI / 6;
  const px = cx + (x - y) * Math.cos(angle) * 0.92;
  const py = cy + (x + y) * Math.sin(angle) * 0.65 - z;
  return {{ px, py }};
}}

function lerp(a, b, f) {{ return a + (b - a) * f; }}

function draw(now) {{
  const dt = (now - lastTime) / 1000.0;
  lastTime = now;

  if (playing && frames.length > 1) {{
    frameFloat += dt * 3.2; // Tốc độ tua ~3.2 chuyến/giây
    if (frameFloat >= frames.length - 1) frameFloat = 0;
    sldFrame.value = Math.round(frameFloat);
  }}

const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = rect.width || window.innerWidth;
  const H = rect.height || 485;
  if (W <= 10 || H <= 10) {{
    requestAnimationFrame(draw);
    return;
  }}
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {{
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }}
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  if (!frames.length) {{ ctx.restore(); return; }}

  const i0 = Math.floor(frameFloat);
  const i1 = Math.min(i0 + 1, frames.length - 1);
  const frac = frameFloat - i0;
  const f0 = frames[i0], f1 = frames[i1];

  const curHours = lerp(f0.hours, f1.hours, frac);
  const curHI = lerp(f0.hi, f1.hi, frac);
  const curFn = lerp(f0.fn, f1.fn, frac);
  lblFrame.textContent = `${{i0 + 1}}/${{frames.length}} (${{f0.name}})`;

  const cx = W * 0.52, cy = H * 0.54;
  const isIso = selView.value === 'iso';
  const defScale = parseFloat(sldScale.value);

  // Vẽ lưới tọa độ tham chiếu dưới sàn (giống mặt phẳng XY trong ANSYS)
  ctx.strokeStyle = 'rgba(88, 166, 255, 0.08)';
  ctx.lineWidth = 1;
  for (let g = -220; g <= 220; g += 44) {{
    let p1 = project(g, -220, -45, cx, cy, isIso);
    let p2 = project(g, 220, -45, cx, cy, isIso);
    ctx.beginPath(); ctx.moveTo(p1.px, p1.py); ctx.lineTo(p2.px, p2.py); ctx.stroke();
    let p3 = project(-220, g, -45, cx, cy, isIso);
    let p4 = project(220, g, -45, cx, cy, isIso);
    ctx.beginPath(); ctx.moveTo(p3.px, p3.py); ctx.lineTo(p4.px, p4.py); ctx.stroke();
  }}

  // 4 góc tay đòn (S1: Trước-Trái, S2: Trước-Phải, S3: Sau-Phải, S4: Sau-Trái)
  const armAngles = [-Math.PI * 0.75, -Math.PI * 0.25, Math.PI * 0.25, Math.PI * 0.75];
  const armNames = ['S1', 'S2', 'S3', 'S4'];
  const armLen = Math.min(W, H) * 0.34;
  const nElem = 14; // Chia mỗi tay đòn thành 14 phần tử hữu hạn (FEM elements)

  let maxStress = 0;
  const tipPoints = [];

  for (let k = 0; k < 4; k++) {{
    const stressRoot = lerp(f0.stress[k], f1.stress[k], frac);
    const stBase = lerp(f0.static[k], f1.static[k], frac);
    const vibBase = lerp(f0.vib[k], f1.vib[k], frac);
    maxStress = Math.max(maxStress, stressRoot);

    const ang = armAngles[k];
    const cosA = Math.cos(ang), sinA = Math.sin(ang);

    // Đường nét đứt vị trí khung ban đầu chưa biến dạng (Undeformed Wireframe)
    const uStart = project(cosA * 36, sinA * 36, 0, cx, cy, isIso);
    const uEnd = project(cosA * armLen, sinA * armLen, 0, cx, cy, isIso);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(200, 210, 225, 0.25)';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(uStart.px, uStart.py); ctx.lineTo(uEnd.px, uEnd.py); ctx.stroke();
    ctx.setLineDash([]);

    // Tính độ võng tĩnh + dao động tức thời tại đầu mút (phóng đại theo defScale)
    const droop = ((stBase - 14.0) * 0.25 + Math.pow(stressRoot, 2) * 18.0) * (defScale / 20.0);
    const vibOsc = Math.sin(now * 0.001 * curFn * 0.8 + k * 1.5) * (vibBase * 0.22) * (defScale / 20.0);
    const tipZ = droop + vibOsc; // Võng hướng lên trên do lực nâng rotor + rung động

    // Vẽ từng phần tử hữu hạn dọc theo tay đòn với màu gradient ANSYS
    for (let e = 0; e < nElem; e++) {{
      const s0 = e / nElem;
      const s1 = (e + 1) / nElem;
      const r0 = 36 + s0 * (armLen - 36);
      const r1 = 36 + s1 * (armLen - 36);

      // Đường cong đàn hồi dầm công-xôn: z(s) = tipZ * s^2
      const z0 = tipZ * (s0 * s0);
      const z1 = tipZ * (s1 * s1);

      const p0 = project(cosA * r0, sinA * r0, z0, cx, cy, isIso);
      const p1 = project(cosA * r1, sinA * r1, z1, cx, cy, isIso);

      // Ứng suất tập trung cao nhất ở gốc tay đòn (s=0) và giảm dần ra đầu mút (s=1)
      const elemStress = stressRoot * (1.0 - 0.65 * s0);
      ctx.strokeStyle = ansysColor(elemStress);
      ctx.lineWidth = 11 - s0 * 4;
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(p0.px, p0.py); ctx.lineTo(p1.px, p1.py); ctx.stroke();

      // Vẽ mắt lưới nút phần tử (FEM nodes)
      ctx.fillStyle = 'rgba(15, 20, 30, 0.65)';
      ctx.beginPath(); ctx.arc(p0.px, p0.py, 1.8, 0, Math.PI * 2); ctx.fill();
    }}

    // Hiệu ứng quầng cảnh báo mất ổn định tại gốc cảm biến khi ứng suất > 0.55
    if (stressRoot > 0.55) {{
      const rootPt = project(cosA * 46, sinA * 46, 0, cx, cy, isIso);
      const pulse = 10 + 7 * Math.sin(now * 0.008);
      const grad = ctx.createRadialGradient(rootPt.px, rootPt.py, 2, rootPt.px, rootPt.py, pulse * 1.8);
      grad.addColorStop(0, ansysColor(stressRoot, 0.85));
      grad.addColorStop(1, 'rgba(255, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath(); ctx.arc(rootPt.px, rootPt.py, pulse * 1.8, 0, Math.PI * 2); ctx.fill();
    }}

    const tipPt = project(cosA * armLen, sinA * armLen, tipZ, cx, cy, isIso);
    tipPoints.push({{ pt: tipPt, name: armNames[k], stress: stressRoot, ang }});
  }}

  // Vẽ khung thân trung tâm (Hub kết cấu sợi carbon)
  const hubR = 42;
  ctx.fillStyle = '#21262d';
  ctx.strokeStyle = ansysColor(maxStress * 0.7);
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {{
    const a = (i * Math.PI) / 4 + Math.PI / 8;
    const hp = project(Math.cos(a) * hubR, Math.sin(a) * hubR, 2, cx, cy, isIso);
    if (i === 0) ctx.moveTo(hp.px, hp.py); else ctx.lineTo(hp.px, hp.py);
  }}
  ctx.closePath(); ctx.fill(); ctx.stroke();

  // Vẽ 4 cụm Motor & Cánh quạt quay tại đầu tay đòn
  tipPoints.forEach((tp, idx) => {{
    const {{ pt, name, stress }} = tp;
    // Đĩa cánh quạt quay
    ctx.strokeStyle = 'rgba(139, 148, 158, 0.32)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(pt.px, pt.py, 36, isIso ? 20 : 36, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Cánh quạt quay động
    const bladeAng = now * 0.025 * (idx % 2 === 0 ? 1 : -1);
    ctx.strokeStyle = 'rgba(230, 237, 243, 0.55)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pt.px - Math.cos(bladeAng) * 34, pt.py - Math.sin(bladeAng) * (isIso ? 18 : 34));
    ctx.lineTo(pt.px + Math.cos(bladeAng) * 34, pt.py + Math.sin(bladeAng) * (isIso ? 18 : 34));
    ctx.stroke();

    // Cụm motor
    ctx.fillStyle = ansysColor(stress * 0.8);
    ctx.beginPath(); ctx.arc(pt.px, pt.py, 7, 0, Math.PI * 2); ctx.fill();

    // Nhãn kênh cảm biến & % ứng suất
    ctx.fillStyle = '#f0f6fc';
    ctx.font = 'bold 12px Segoe UI, sans-serif';
    ctx.fillText(`${{name}} (${{Math.round(stress * 100)}}%)`, pt.px + 12, pt.py - 10);
  }});

  // Vẽ thanh thang màu ANSYS bên trái (Colorbar)
  const barX = 22, barY = 75, barW = 16, barH = 220;
  for (let y = 0; y < barH; y++) {{
    const t = 1.0 - y / barH;
    ctx.fillStyle = ansysColor(t);
    ctx.fillRect(barX, barY + y, barW, 1.5);
  }}
  ctx.strokeStyle = '#8b949e';
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barY, barW, barH);

  ctx.fillStyle = '#c9d1d9';
  ctx.font = '11px monospace';
  ctx.fillText('100% (Crit)', barX + 24, barY + 8);
  ctx.fillText(' 75%', barX + 24, barY + barH * 0.25 + 4);
  ctx.fillText(' 50% (Warn)', barX + 24, barY + barH * 0.50 + 4);
  ctx.fillText(' 25%', barX + 24, barY + barH * 0.75 + 4);
  ctx.fillText('  0% (Safe)', barX + 24, barY + barH);

  // HUD thông số kỹ thuật góc trên bên trái & phải
  ctx.fillStyle = '#58a6ff';
  ctx.font = 'bold 12px monospace';
  ctx.fillText(L.legend, 22, 26);

  const statusText = maxStress >= 0.72 ? L.status_crit : (maxStress >= 0.45 ? L.status_warn : L.status_ok);
  const statusCol = maxStress >= 0.72 ? '#ff7b72' : (maxStress >= 0.45 ? '#d29922' : '#3fb950');
  ctx.fillStyle = statusCol;
  ctx.font = 'bold 14px Segoe UI, sans-serif';
  ctx.fillText(`● ${{statusText}}`, 22, 48);

  ctx.textAlign = 'right';
  ctx.fillStyle = '#e6edf3';
  ctx.font = 'bold 14px monospace';
  ctx.fillText(`${{L.unit}}: ${{curHours.toFixed(1)}} h`, W - 22, 28);
  ctx.fillStyle = curHI < 50 ? '#ff7b72' : (curHI < 80 ? '#d29922' : '#3fb950');
  ctx.fillText(`${{L.hi}}: ${{curHI.toFixed(0)}} / 100`, W - 22, 48);
  ctx.fillStyle = '#8b949e';
  ctx.font = '12px monospace';
  ctx.fillText(`${{L.fn}}: ${{curFn.toFixed(1)}} Hz`, W - 22, 66);

  ctx.restore();
  requestAnimationFrame(draw);
}}
requestAnimationFrame(draw);
</script>
</body>
</html>
"""