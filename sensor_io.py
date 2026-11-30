"""Đọc dữ liệu cảm biến DroneGuard SHM thành danh sách 'record' (mỗi record = một chuyến bay).

Thay thế data_io.py của dự án Planet X Hunter. Giữ cùng triết lý: một dict chuẩn duy nhất
cho mọi nguồn dữ liệu (mô phỏng / CSV người dùng), để phần phân tích phía sau không cần
biết dữ liệu đến từ đâu.

Mỗi record là một dict:
  index, name, label, source ('sim' | 'csv'), drone_id,
  t0 (s, thời điểm bắt đầu - epoch UNIX hoặc giây tương đối), flight_hours (giờ bay tích lũy
  của drone TẠI THỜI ĐIỂM BẮT ĐẦU chuyến này), fs (Hz), duration (s),
  rpm (vòng/phút, trung bình), payload_kg,
  strain (float32, shape (4, N), đơn vị µε),
  accel  (float32, shape (3, N), đơn vị g),
  bad_strain (bool (4, N)), bad_accel (bool (3, N))   True = mẫu xấu / không dùng được,
  clean_ratio (% mẫu dùng được trên toàn bộ 7 kênh),
  truth (dict hoặc None) - chỉ có với dữ liệu mô phỏng, dùng để kiểm chứng thuật toán,
  meta (dict) - các trường phụ đọc từ CSV.

Không import streamlit nên dùng được cả trong app lẫn dòng lệnh.

Định dạng CSV được chấp nhận (tên cột không phân biệt hoa thường):
  # fs=1000            <- (tùy chọn) các dòng đầu bắt đầu bằng '#', dạng khóa=giá trị
  # rpm=5200
  # payload_kg=12
  # drone_id=UAV-01
  # flight_hours=35.5
  t,s1,s2,s3,s4,ax,ay,az   <- t (giây) là tùy chọn nếu đã có fs
"""
from __future__ import annotations

import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

N_STRAIN = 4
N_ACCEL = 3
STRAIN_NAMES = ["S1", "S2", "S3", "S4"]
ACCEL_NAMES = ["ax", "ay", "az"]

# Ngưỡng bão hòa ADC mặc định (mẫu chạm ngưỡng này bị coi là xấu).
# Đây là [Giả định]; thay bằng thông số thật của mạch DAQ khi có nguyên mẫu.
DEFAULT_STRAIN_LIMIT_UE = 4000.0   # µε
DEFAULT_ACCEL_LIMIT_G = 16.0       # g

# Các tên cột chấp nhận được cho mỗi kênh.
_STRAIN_ALIASES = [
    ["s1", "strain1", "strain_1", "e1", "ch1"],
    ["s2", "strain2", "strain_2", "e2", "ch2"],
    ["s3", "strain3", "strain_3", "e3", "ch3"],
    ["s4", "strain4", "strain_4", "e4", "ch4"],
]
_ACCEL_ALIASES = [
    ["ax", "acc_x", "accel_x", "a_x"],
    ["ay", "acc_y", "accel_y", "a_y"],
    ["az", "acc_z", "accel_z", "a_z"],
]
_TIME_ALIASES = ["t", "time", "time_s", "timestamp"]


# --------------------------------------------------------------------------
# Tạo mặt nạ mẫu xấu và record chuẩn
# --------------------------------------------------------------------------
def bad_mask(x, limit=None, flat_run: int = 50):
    """Mặt nạ mẫu xấu cho mảng (kênh, N).

    Một mẫu xấu nếu: không hữu hạn (NaN/inf), |x| chạm ngưỡng bão hòa `limit`,
    hoặc nằm trong một đoạn phẳng tuyệt đối dài >= `flat_run` mẫu (cảm biến đứng im / mất tín hiệu).
    """
    x = np.asarray(x, dtype=np.float32)
    bad = ~np.isfinite(x)
    if limit is not None:
        with np.errstate(invalid="ignore"):
            bad |= np.abs(x) >= limit
    if flat_run and x.shape[1] > flat_run:
        for c in range(x.shape[0]):
            row = np.nan_to_num(x[c], nan=0.0, posinf=0.0, neginf=0.0)
            same = np.concatenate([[False], np.diff(row) == 0.0])
            if not same.any():
                continue
            # độ dài mỗi đoạn "liên tiếp bằng nhau"
            edges = np.flatnonzero(np.diff(np.concatenate([[0], same.astype(np.int8), [0]])))
            for s, e in zip(edges[0::2], edges[1::2]):
                if e - s + 1 >= flat_run:
                    bad[c, max(s - 1, 0):e] = True
    return bad


def make_record(index, name, source, fs, strain, accel, *, t0=0.0, flight_hours=0.0,
                rpm=float("nan"), payload_kg=float("nan"), drone_id="UAV-01",
                label=None, truth=None, meta=None,
                strain_limit=DEFAULT_STRAIN_LIMIT_UE, accel_limit=DEFAULT_ACCEL_LIMIT_G):
    strain = np.asarray(strain, dtype=np.float32)
    accel = np.asarray(accel, dtype=np.float32)
    if strain.ndim != 2 or strain.shape[0] != N_STRAIN:
        raise ValueError(f"strain phải có shape ({N_STRAIN}, N), nhận {strain.shape}")
    if accel.ndim != 2 or accel.shape[0] != N_ACCEL:
        raise ValueError(f"accel phải có shape ({N_ACCEL}, N), nhận {accel.shape}")
    if strain.shape[1] != accel.shape[1]:
        raise ValueError("strain và accel phải cùng số mẫu N")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs phải > 0")
    n = strain.shape[1]
    bs = bad_mask(strain, strain_limit)
    ba = bad_mask(accel, accel_limit)
    total_bad = bs.sum() + ba.sum()
    return {
        "index": int(index),
        "name": str(name),
        "label": label or str(name),
        "source": source,
        "drone_id": str(drone_id),
        "t0": float(t0),
        "flight_hours": float(flight_hours),
        "fs": fs,
        "duration": n / fs,
        "rpm": float(rpm),
        "payload_kg": float(payload_kg),
        "strain": strain,
        "accel": accel,
        "bad_strain": bs,
        "bad_accel": ba,
        "clean_ratio": float(100.0 * (1.0 - total_bad / (bs.size + ba.size))),
        "truth": truth,
        "meta": dict(meta or {}),
    }


def _finalize(records):
    """Sắp xếp theo (drone, giờ bay tích lũy, t0) rồi đánh lại chỉ số 1..N."""
    records.sort(key=lambda r: (r["drone_id"], r["flight_hours"], r["t0"], r["name"]))
    for k, r in enumerate(records, start=1):
        r["index"] = k
    return records


# --------------------------------------------------------------------------
# 1. CSV do người dùng tải lên
# --------------------------------------------------------------------------
def _parse_header_comments(path):
    meta = {}
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            m = re.match(r"#\s*([A-Za-z_][\w]*)\s*[=:]\s*(.+?)\s*$", line)
            if m:
                meta[m.group(1).lower()] = m.group(2)
    return meta


def _to_float(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _pick(cols, aliases):
    for a in aliases:
        if a in cols:
            return cols[a]
    return None


def load_csv_record(path, index=1, defaults=None):
    """Đọc một file CSV thành một record. `defaults` (dict) điền cho trường thiếu trong header:
    fs, rpm, payload_kg, drone_id, flight_hours. Ném ValueError nếu thiếu cột bắt buộc."""
    defaults = dict(defaults or {})
    base = os.path.basename(path)
    meta = _parse_header_comments(path)
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [str(c).strip().lower() for c in df.columns]
    cols = {c: c for c in df.columns}

    s_cols = [_pick(cols, al) for al in _STRAIN_ALIASES]
    a_cols = [_pick(cols, al) for al in _ACCEL_ALIASES]
    if any(c is None for c in s_cols):
        miss = [STRAIN_NAMES[i] for i, c in enumerate(s_cols) if c is None]
        raise ValueError(f"'{base}': thiếu cột biến dạng {miss} (cần s1..s4)")
    if any(c is None for c in a_cols):
        miss = [ACCEL_NAMES[i] for i, c in enumerate(a_cols) if c is None]
        raise ValueError(f"'{base}': thiếu cột gia tốc {miss} (cần ax, ay, az)")

    # tần số lấy mẫu: header > cột thời gian > mặc định
    fs = _to_float(meta.get("fs"), _to_float(defaults.get("fs")))
    t_col = _pick(cols, _TIME_ALIASES)
    if t_col is not None:
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
        dt = np.diff(t[np.isfinite(t)])
        dt = dt[dt > 0]
        if dt.size:
            fs_t = 1.0 / float(np.median(dt))
            if not np.isfinite(fs):
                fs = fs_t
            elif abs(fs_t - fs) / fs > 0.05:
                # header nói một đằng, cột thời gian nói một nẻo -> tin cột thời gian
                fs = fs_t
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"'{base}': không xác định được tần số lấy mẫu fs "
                         "(thêm dòng '# fs=...' hoặc cột t)")

    strain = np.vstack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
                        for c in s_cols])
    accel = np.vstack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
                       for c in a_cols])

    def pick(key, default):
        return meta.get(key, defaults.get(key, default))

    known = {"fs", "rpm", "payload_kg", "drone_id", "flight_hours", "t0"}
    return make_record(
        index=index, name=base, source="csv", fs=fs, strain=strain, accel=accel,
        t0=_to_float(pick("t0", 0.0), 0.0),
        flight_hours=_to_float(pick("flight_hours", float(index)), float(index)),
        rpm=_to_float(pick("rpm", float("nan"))),
        payload_kg=_to_float(pick("payload_kg", float("nan"))),
        drone_id=pick("drone_id", "UAV-01"),
        label=base, meta={k: v for k, v in meta.items() if k not in known},
    )


def load_user_csvs(paths, defaults=None, errors=None):
    """Đọc nhiều CSV; file lỗi bị bỏ qua giống data_io.load_user_fits. Nếu truyền list `errors`
    thì thông báo lỗi được thêm vào đó (để app hiển thị), ngược lại chỉ in ra console."""
    records = []
    for p in paths:
        try:
            records.append(load_csv_record(p, index=len(records) + 1, defaults=defaults))
        except Exception as exc:
            msg = f"{os.path.basename(p)}: {exc}"
            if errors is not None:
                errors.append(msg)
            else:
                print(f"  ❌ Bỏ qua {msg}")
    return _finalize(records)


def save_csv_record(rec, path):
    """Ghi record ra CSV theo đúng định dạng load_csv_record đọc được (round-trip)."""
    n = rec["strain"].shape[1]
    df = pd.DataFrame({"t": np.arange(n) / rec["fs"]})
    for i, nm in enumerate(STRAIN_NAMES):
        df[nm.lower()] = rec["strain"][i]
    for i, nm in enumerate(ACCEL_NAMES):
        df[nm] = rec["accel"][i]
    head = [f"# fs={rec['fs']:g}", f"# drone_id={rec['drone_id']}",
            f"# flight_hours={rec['flight_hours']:g}"]
    if np.isfinite(rec["rpm"]):
        head.append(f"# rpm={rec['rpm']:g}")
    if np.isfinite(rec["payload_kg"]):
        head.append(f"# payload_kg={rec['payload_kg']:g}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head) + "\n")
        df.to_csv(f, index=False, float_format="%.5g")
    return path


# --------------------------------------------------------------------------
# 2. Dữ liệu mô phỏng (simulate.py) - import muộn để tránh phụ thuộc vòng
# --------------------------------------------------------------------------
def load_sim_history(**kwargs):
    """Tạo lịch sử nhiều chuyến bay mô phỏng; xem simulate.simulate_history."""
    import simulate
    return _finalize(simulate.simulate_history(**kwargs))


def load_sim_fleet(**kwargs):
    """Tạo đội bay mô phỏng nhiều drone; xem simulate.simulate_fleet."""
    import simulate
    return _finalize(simulate.simulate_fleet(**kwargs))


# --------------------------------------------------------------------------
# Cầu nối sang các bước phân tích sau (tương tự best_reference_index / epochs_to_arrays)
# --------------------------------------------------------------------------
def best_baseline_indices(records, n: int = 5, min_clean: float = 90.0):
    """Chọn n chuyến bay làm baseline 'khỏe': ưu tiên các chuyến SỚM NHẤT (ít giờ bay tích lũy)
    đủ sạch (clean_ratio >= min_clean). Nếu không đủ chuyến sạch thì lấy các chuyến sạch nhất.
    Trả về danh sách chỉ số vị trí trong `records` (đã sắp theo thời gian)."""
    if not records:
        return []
    order = sorted(range(len(records)),
                   key=lambda i: (records[i]["drone_id"], records[i]["flight_hours"]))
    good = [i for i in order if records[i]["clean_ratio"] >= min_clean]
    if len(good) >= n:
        return good[:n]
    rest = sorted((i for i in order if i not in good),
                  key=lambda i: -records[i]["clean_ratio"])
    return (good + rest)[:n]


def records_to_arrays(records, mask_bad: bool = True):
    """Trả về (strain_list, accel_list, names, flight_hours): mẫu xấu -> NaN nếu mask_bad."""
    S, A = [], []
    for r in records:
        s, a = r["strain"], r["accel"]
        if mask_bad:
            s = np.where(r["bad_strain"], np.nan, s).astype(np.float32)
            a = np.where(r["bad_accel"], np.nan, a).astype(np.float32)
        S.append(s)
        A.append(a)
    return S, A, [r["name"] for r in records], [r["flight_hours"] for r in records]
