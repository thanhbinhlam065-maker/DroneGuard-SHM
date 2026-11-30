"""Mô phỏng dữ liệu cảm biến DroneGuard SHM (4 kênh biến dạng + gia tốc 3 trục).

⚠ TOÀN BỘ THAM SỐ Ở ĐÂY LÀ [Giả định]: mô hình đơn giản (một mode dao động chính) nhằm
  (1) có dữ liệu để dựng và thử app khi chưa có nguyên mẫu phần cứng,
  (2) tạo "sự thật nền" (truth) để kiểm chứng thuật toán phát hiện (thay cho chèn nguồn giả
      trong injection_recovery cũ của Planet X Hunter).
  Không dùng kết quả trên dữ liệu mô phỏng để khẳng định độ chính xác trên drone thật.

Mô hình vật lý rút gọn của một chuyến bay:
  strain_k(t) = tĩnh_k(t)  +  rung_k(t)  +  trôi_k(t)  +  nhiễu_đo_k(t)
  - tĩnh: tỉ lệ khối lượng toàn phần (drone + tải) × hệ số tải L(t) (cất cánh -> bay treo -> hạ cánh)
  - rung: lực kích thích gồm hài của tốc độ quay động cơ (f_rot = rpm/60 và các bội số)
          + nhiễu băng rộng + xung sốc lúc hạ cánh, đi qua một bộ cộng hưởng bậc 2
          (tần số riêng fn, tắt dần ζ) đặc trưng cho khung/cánh tay
  - hư hỏng (severity ∈ [0,1)): độ cứng giảm -> fn *= sqrt(1-sev); tắt dần tăng; biên độ
          biến dạng cục bộ ở một kênh tăng (tập trung ứng suất tại vết nứt)
  Gia tốc: cùng cơ chế nhưng đo gia tốc của kết cấu (+1 g trọng lực trên trục z).

Không import streamlit.
"""
from __future__ import annotations

import numpy as np

import sensor_io

# --- Tham số khung drone khỏe mạnh [Giả định] -------------------------------------------
FN_HEALTHY_HZ = 35.0          # tần số riêng mode đầu của cánh tay/khung
ZETA_HEALTHY = 0.02           # hệ số tắt dần
DRONE_MASS_KG = 8.0
STATIC_GAIN_UE_PER_KG = np.array([18.0, 15.0, 20.0, 16.0])   # µε / kg ở mỗi vị trí dán
MODE_SHAPE = np.array([1.0, 0.8, 1.1, 0.9])                  # hệ số hình dạng mode ở mỗi kênh
VIB_STRAIN_RMS_UE = 12.0      # rung hiệu dụng (khỏe) khi bay treo, µε
VIB_ACCEL_RMS_G = np.array([0.30, 0.30, 0.80])
SENSOR_NOISE_STRAIN_UE = 1.5
SENSOR_NOISE_ACCEL_G = 0.02
HARMONICS = (1, 2, 3)         # hài của f_rot
HARMONIC_AMP = (1.0, 0.45, 0.2)


def _transfer(f, fn, zeta):
    """Hàm truyền bậc 2 (chuyển vị / lực) chuẩn hóa: 1 tại f = 0."""
    r = f / fn
    return 1.0 / (1.0 - r ** 2 + 2j * zeta * r)


def _load_profile(n, fs, rng):
    """Hệ số tải L(t) ∈ [0, ~1]: mặt đất -> cất cánh -> bay treo (có gió giật nhẹ) -> hạ cánh."""
    t = np.arange(n) / fs
    T = n / fs
    t_up0, t_up1 = 0.08 * T, 0.18 * T
    t_dn0, t_dn1 = 0.84 * T, 0.92 * T
    L = np.interp(t, [0, t_up0, t_up1, t_dn0, t_dn1, T], [0, 0, 1, 1, 0, 0])
    gust = np.convolve(rng.standard_normal(n), np.ones(int(fs * 1.5)) / (fs * 1.5), mode="same")
    gust = gust / (np.std(gust) + 1e-12) * 0.03
    return t, np.clip(L * (1.0 + gust), 0.0, None), t_dn1


def simulate_flight(*, index=1, name=None, fs=1000.0, duration=20.0, rpm=5200.0,
                    payload_kg=10.0, severity=0.0, damaged_channel=1,
                    flight_hours=0.0, drone_id="UAV-01", seed=0, faults=False):
    """Mô phỏng MỘT chuyến bay, trả về record chuẩn của sensor_io.

    severity: mức hư hỏng 0..<1 (0 = khỏe). damaged_channel: 0..3 (chỉ số kênh biến dạng gần vết nứt).
    faults: True -> chèn lỗi cảm biến (mất tín hiệu, kẹt cứng) để thử mặt nạ mẫu xấu.
    """
    if not (0.0 <= severity < 1.0):
        raise ValueError("severity phải thuộc [0, 1)")
    if not (0 <= damaged_channel < sensor_io.N_STRAIN):
        raise ValueError("damaged_channel phải thuộc 0..3")
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    t, L, t_land = _load_profile(n, fs, rng)

    # --- đặc trưng kết cấu sau hư hỏng ---
    fn = FN_HEALTHY_HZ * np.sqrt(1.0 - severity)
    zeta = ZETA_HEALTHY * (1.0 + 3.0 * severity)
    local_gain = np.ones(sensor_io.N_STRAIN)
    local_gain[damaged_channel] = 1.0 + 1.5 * severity

    # --- lực kích thích: hài động cơ (jitter nhẹ) + nhiễu băng rộng, nhân hệ số bay (0.2 + 0.8 L) ---
    f_rot = rpm / 60.0
    jitter = np.cumsum(rng.standard_normal(n)) / np.sqrt(n) * 0.02      # trôi pha chậm
    phase0 = rng.uniform(0, 2 * np.pi, len(HARMONICS))
    forcing_h = sum(a * np.sin(2 * np.pi * h * f_rot * t + p + jitter * h)
                    for h, a, p in zip(HARMONICS, HARMONIC_AMP, phase0))
    env = 0.2 + 0.8 * L
    f_axis = np.fft.rfftfreq(n, d=1.0 / fs)
    H = _transfer(f_axis, fn, zeta)
    H_acc = (f_axis / fn) ** 2 * H                     # gia tốc kết cấu ~ f² × chuyển vị

    # xung sốc lúc hạ cánh (nửa-sin 6 ms) -> kết cấu "ngân" ở fn, tắt dần theo ζ
    shock = np.zeros(n)
    k0, kw = int(t_land * fs), max(int(0.006 * fs), 2)
    if k0 + kw < n:
        shock[k0:k0 + kw] = np.sin(np.linspace(0, np.pi, kw)) * 60.0 * (0.8 + 0.4 * rng.random())

    def response(noise_scale, transfer):
        forcing = forcing_h * env + noise_scale * rng.standard_normal(n) * env + shock
        return np.fft.irfft(np.fft.rfft(forcing) * transfer, n=n)

    # --- hiệu chuẩn biên độ: khỏe mạnh, bay treo => rms ≈ VIB_*_RMS ---
    # (hằng số tìm thực nghiệm cho cấu hình mặc định; xem _calibrate bên dưới)
    strain = np.empty((sensor_io.N_STRAIN, n))
    for k in range(sensor_io.N_STRAIN):
        vib = response(noise_scale=2.0, transfer=H)
        vib = vib * _CAL["strain"] * MODE_SHAPE[k] * local_gain[k]
        static = STATIC_GAIN_UE_PER_KG[k] * (DRONE_MASS_KG + payload_kg) * L
        drift = (rng.uniform(-8, 8) * t / duration
                 + 3.0 * np.sin(2 * np.pi * rng.uniform(0.01, 0.05) * t + rng.uniform(0, 6.28)))
        strain[k] = static + vib + drift + SENSOR_NOISE_STRAIN_UE * rng.standard_normal(n)

    accel = np.empty((sensor_io.N_ACCEL, n))
    for k in range(sensor_io.N_ACCEL):
        a = response(noise_scale=2.0, transfer=H_acc) * _CAL["accel"] * VIB_ACCEL_RMS_G[k]
        accel[k] = a + SENSOR_NOISE_ACCEL_G * rng.standard_normal(n)
    accel[2] += 1.0                                      # trọng lực 1 g trên trục z

    if faults:
        _inject_sensor_faults(strain, accel, fs, rng)

    truth = {
        "damaged": bool(severity > 0.0), "severity": float(severity),
        "damaged_channel": int(damaged_channel) if severity > 0 else None,
        "fn_hz": float(fn), "zeta": float(zeta), "f_rot_hz": float(f_rot),
    }
    return sensor_io.make_record(
        index=index, name=name or f"{drone_id}_F{index:03d}", source="sim", fs=fs,
        strain=strain, accel=accel, t0=flight_hours * 3600.0, flight_hours=flight_hours,
        rpm=rpm, payload_kg=payload_kg, drone_id=drone_id,
        label=f"{drone_id} | chuyến {index} | {flight_hours:.1f} h | sev={severity:.2f}",
        truth=truth, meta={"simulated": "True"},
    )


def _inject_sensor_faults(strain, accel, fs, rng):
    """Lỗi cảm biến điển hình: (1) mất tín hiệu -> NaN 0.5 s, (2) kẹt cứng 1 s ở một kênh khác."""
    n = strain.shape[1]
    ch = rng.choice(sensor_io.N_STRAIN, size=2, replace=False)
    s0 = int(rng.uniform(0.2, 0.6) * n)
    strain[ch[0], s0:s0 + int(0.5 * fs)] = np.nan
    s1 = int(rng.uniform(0.3, 0.7) * n)
    strain[ch[1], s1:s1 + int(1.0 * fs)] = strain[ch[1], s1]


def _calibrate():
    """Đo hệ số để rung của drone khỏe, bay treo có rms ≈ VIB_*_RMS (chạy một lần khi import)."""
    global _CAL
    _CAL = {"strain": 1.0, "accel": 1.0}
    rec = simulate_flight(duration=20.0, seed=12345, severity=0.0, payload_kg=10.0)
    n = rec["strain"].shape[1]
    hover = slice(int(0.35 * n), int(0.75 * n))
    # strain: bỏ thành phần tĩnh + trôi bằng cách trừ trung bình trượt 0.5 s
    s = rec["strain"][0, hover]
    w = int(0.5 * rec["fs"])
    sm = np.convolve(s, np.ones(w) / w, mode="same")
    s_rms = np.std((s - sm)[w:-w])
    a_rms = np.std(rec["accel"][2, hover])
    _CAL = {"strain": VIB_STRAIN_RMS_UE / s_rms, "accel": VIB_ACCEL_RMS_G[2] / a_rms}


_CAL = {"strain": 1.0, "accel": 1.0}


# --------------------------------------------------------------------------
# Lịch sử nhiều chuyến bay (hư hỏng tăng dần) - dùng cho xu hướng và kiểm chứng
# --------------------------------------------------------------------------
def simulate_history(*, n_flights=40, fs=1000.0, duration=20.0, onset_frac=0.55,
                     max_severity=0.30, damaged_channel=1, hours_per_flight=1.0,
                     drone_id="UAV-01", seed=0, faults_prob=0.0):
    """n_flights chuyến bay liên tiếp của một drone. Từ chuyến thứ `onset_frac*n` trở đi hư hỏng
    tăng dần (lũy thừa 1.5) tới `max_severity`. rpm và tải thay đổi theo từng chuyến để thuật
    toán phải phân biệt hư hỏng với thay đổi điều kiện bay. Đặt onset_frac>=1 để drone luôn khỏe."""
    rng = np.random.default_rng(seed)
    onset = int(round(onset_frac * n_flights))
    records = []
    for i in range(n_flights):
        payload = float(rng.uniform(6.0, 14.0))
        rpm = float(4200.0 + 90.0 * payload + rng.normal(0, 80.0))
        if i < onset:
            sev = 0.0
        else:
            sev = max_severity * ((i - onset + 1) / max(n_flights - onset, 1)) ** 1.5
        records.append(simulate_flight(
            index=i + 1, fs=fs, duration=duration, rpm=rpm, payload_kg=payload, severity=sev,
            damaged_channel=damaged_channel, flight_hours=i * hours_per_flight,
            drone_id=drone_id, seed=int(rng.integers(0, 2**31 - 1)),
            faults=bool(rng.random() < faults_prob)))
    return records


def simulate_fleet(*, n_drones=3, seed=0, onset_frac=0.45, **kwargs):
    """Đội bay: nếu n_drones > 1 thì drone cuối luôn khỏe, các drone còn lại hư hỏng ở kênh và
    thời điểm khác nhau (onset_frac + 0.15·d). n_drones = 1 -> một drone có hư hỏng."""
    out = []
    for d in range(n_drones):
        healthy = n_drones > 1 and d == n_drones - 1
        out.extend(simulate_history(
            drone_id=f"UAV-{d + 1:02d}", seed=seed + 100 + d,
            onset_frac=2.0 if healthy else onset_frac + 0.15 * d,
            damaged_channel=d % sensor_io.N_STRAIN, **kwargs))
    return out


_calibrate()
