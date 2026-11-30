"""DroneGuard SHM — bảng điều khiển Streamlit giám sát sức khỏe kết cấu drone tải nặng.

Luồng: dữ liệu (mô phỏng | CSV tải lên) -> sensor_io -> signal_proc (đặc trưng mỗi chuyến bay)
-> health (baseline, điểm S, Health Index, cảnh báo nhiều cấp) -> trend (xu hướng, giờ bay còn lại)
-> plots (biểu đồ).

⚠ Bản demo: dữ liệu mô phỏng và mọi tham số mô hình là [Giả định]. Chưa kiểm chứng trên drone thật.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import business
import fatigue
import health
import plots
import sensor_io
import signal_proc
import simulate
import trend

st.set_page_config(page_title="DroneGuard SHM", page_icon="🛩️", layout="wide",
                   initial_sidebar_state="expanded")

# ==============================================================================
# 0. ĐA NGÔN NGỮ (VI / EN)
# ==============================================================================
if "lang" not in st.session_state:
    _q = st.query_params.get("lang", "vi")
    st.session_state.lang = _q if _q in ("vi", "en") else "vi"

TEXTS = {
    "vi": {
        "lang_label": "🌐 Ngôn ngữ / Language",
        "title": "🛩️ DroneGuard SHM",
        "subtitle": "Giám sát sức khỏe kết cấu drone tải nặng bằng cảm biến biến dạng, gia tốc và AI",
        "disclaimer": ("**Bản demo.** Dữ liệu mô phỏng và mọi tham số mô hình đều là **[Giả định]**; chưa "
                       "kiểm chứng trên drone thật. Kết quả trên dữ liệu mô phỏng không phải số liệu độ chính xác của sản phẩm."),
        "src_label": "📂 Nguồn dữ liệu",
        "sources": {"sim": "Mô phỏng", "csv": "Tải CSV lên"},
        "sim_header": "Tham số mô phỏng",
        "n_drones": "Số drone", "n_flights": "Số chuyến bay mỗi drone", "seed": "Hạt giống ngẫu nhiên",
        "max_sev": "Mức hư hỏng tối đa", "onset": "Thời điểm bắt đầu hư hỏng (tỉ lệ)",
        "faults": "Xác suất chuyến bay có lỗi cảm biến",
        "sim_note": "Drone cuối luôn khỏe (khi có nhiều drone) để thử báo động giả.",
        "csv_upload": "Chọn file CSV (mỗi file = một chuyến bay)",
        "csv_fs": "Tần số lấy mẫu mặc định (Hz) nếu file không ghi fs",
        "csv_drone": "Mã drone mặc định",
        "csv_help": ("Cột: t, s1..s4, ax, ay, az. Metadata ở đầu file dạng `# rpm=5200` "
                     "(fs, rpm, payload_kg, drone_id, flight_hours). Thiếu flight_hours thì lấy theo thứ tự file."),
        "csv_sample": "⬇ Tải CSV mẫu", "csv_errors": "File bị bỏ qua:",
        "analysis_header": "Tham số phân tích",
        "n_baseline": "Số chuyến bay baseline (đầu tiên, giả định khỏe)",
        "adjust": "Hiệu chỉnh theo tải và rpm", "min_quality": "Chất lượng tối thiểu để làm baseline (%)",
        "thr_header": "Ngưỡng cảnh báo theo điểm S",
        "thr_1": "Chú ý ≥", "thr_2": "Cảnh báo ≥", "thr_3": "Dừng bay ≥",
        "thr_err": "Ngưỡng phải tăng dần: Chú ý < Cảnh báo < Dừng bay.",
        "window": "Cửa sổ xu hướng (số chuyến gần nhất)",
        "spinner_data": "Đang tạo dữ liệu…", "spinner_features": "Đang trích đặc trưng từng chuyến bay…",
        "spinner_analysis": "Đang phân tích sức khỏe…",
        "no_data": "Chưa có dữ liệu. Hãy chọn mô phỏng hoặc tải file CSV ở thanh bên.",
        "few_baseline": ("Drone {d} chưa đủ chuyến bay sạch để làm baseline (cần ≥ {n}); chưa chấm điểm được."),
        "fleet": "Tổng quan đội bay", "drone": "Drone", "flight": "Chuyến bay",
        "col": {"drone": "Drone", "flights": "Số chuyến", "hours": "Giờ bay", "HI": "HI", "S": "Điểm S",
                "level": "Cấp (xác nhận)", "status": "Xu hướng", "to_warn": "Còn tới Cảnh báo (giờ)",
                "to_stop": "Còn tới Dừng bay (giờ)", "name": "Tên", "suspect": "Kênh nghi ngờ",
                "top": "Đặc trưng lệch nhiều nhất", "quality": "Chất lượng (%)", "base": "Baseline"},
        "tabs": ["📈 Giám sát", "🛰️ Chuyến bay", "🧊 Mô phỏng FEA", "🔬 So sánh baseline",
         "⏳ Xu hướng & giờ còn lại", "🧪 Mỏi vật liệu", "✅ Kiểm chứng", "💼 Kinh doanh", "ℹ️ Giới thiệu"],
        "monitor_recent": "Các chuyến có cảnh báo được xác nhận (gần nhất)",
        "monitor_none": "Chưa có cảnh báo được xác nhận nào.",
        "monitor_all": "Bảng tất cả chuyến bay",
        "flight_info": "Chuyến {i}/{n} — {name}",
        "m_hours": "Giờ bay tích lũy", "m_rpm": "rpm", "m_payload": "Tải (kg)", "m_clean": "Mẫu dùng được (%)",
        "m_hover": "Đoạn bay treo (s)", "m_level": "Cấp cảnh báo", "m_suspect": "Kênh nghi ngờ",
        "m_fn": "Tần số riêng (Hz)", "m_fn_base": "Baseline (Hz)", "m_stiff": "Mất độ cứng ước lượng",
        "psd_title": "Phổ công suất (đã lọc notch theo rpm)", "z_title": "Đặc trưng lệch so với baseline (z)",
        "z_note": "|z| ≥ 3 tô đỏ. Các đặc trưng loc_* chỉ ra kênh biến dạng có năng lượng cục bộ tăng bất thường.",
        "trend_status": "Trạng thái", "trend_model": "Mô hình", "trend_Snow": "Điểm S hiện tại",
        "trend_onset": "Bắt đầu suy giảm ≈ giờ", "trend_none": "Drone này chưa có xu hướng để vẽ (chưa đủ dữ liệu).",
        "trend_warn": "Tới ngưỡng Cảnh báo", "trend_stop": "Tới ngưỡng Dừng bay",
        "trend_caveat": ("Ngoại suy thống kê từ ít điểm, không phải dự báo tuổi thọ mỏi theo vật lý. Khoảng 10–90% "
                         "đã bao cả hai mô hình nhưng vẫn có thể thấp hơn bất định thực tế."),
        "hours_unit": "giờ", "already": "đã vượt ngưỡng", "unknown": "chưa xác định",
        "fat_header": "Tham số mỏi vật liệu",
        "fat_m": "Số mũ đường cong ε-N (m)", "fat_gate": "Bỏ chu trình nhỏ hơn (µε)",
        "fat_goodman": "Hiệu chỉnh trung bình (Goodman)", "fat_life": "Tuổi thọ baseline giả định (giờ bay)",
        "spinner_fatigue": "Đang đếm chu trình Rainflow…",
        "fat_warn": ("**Minh họa, chưa có cơ sở vật liệu.** Đường cong ε-N được hiệu chuẩn để các chuyến baseline có tuổi thọ "
                     "giả định (thanh bên), nên '% tuổi thọ đã dùng' chủ yếu phản ánh giờ bay chia cho giả định đó. "
                     "Số tuyệt đối cần đường cong ε-N đo từ thí nghiệm mỏi mẫu sợi carbon thật."),
        "fat_used": "Tuổi thọ đã dùng (kênh tệ nhất)", "fat_worst": "Kênh tích lũy nhiều nhất",
        "fat_conc": "Tập trung tổn thương (gần đây)", "fat_conc_ch": "Kênh tập trung",
        "fat_left": "Giờ bay còn lại (tốc độ gần đây)", "fat_left_pess": "Kịch bản xấu (chuyến nhanh nhất)",
        "fat_rate": "Tốc độ tiêu hao so với baseline (đã chuẩn hóa tải)",
        "fat_hist": "Chu trình Rainflow của chuyến đang xem (kênh tích lũy nhiều nhất)",
        "fat_note": ("Tổn thương tỉ lệ (tải)^m nên chủ yếu do chu trình tải tĩnh (cất cánh/hạ cánh) và xung sốc; rung khi bay treo "
                     "đóng góp rất nhỏ. Chỉ số tập trung so tỉ trọng tổn thương từng kênh với baseline: gần 1 là bình thường, "
                     "cao ở một kênh gợi ý vị trí nghi ngờ. Mô phỏng hiện chưa mô hình hóa việc biến dạng tĩnh tăng khi mất độ cứng, "
                     "nên tổng tốc độ tiêu hao không tăng theo hư hỏng; trên kết cấu thật điều này chưa được kiểm chứng."),
        "fat_table": "Các chuyến gần nhất",
        "fat_cols": {"hours": "Giờ bay", "worst": "Kênh tệ nhất", "life": "Tuổi thọ đã dùng (%)",
                     "rate": "Tốc độ/baseline", "conc": "Tập trung", "conc_ch": "Kênh"},
        "val_title": "Kiểm chứng bằng sự thật nền của mô phỏng",
        "val_only_sim": "Tab này cần dữ liệu mô phỏng (có mức hư hỏng thật). Dữ liệu CSV không có sự thật nền.",
        "val_far": "Báo động giả (chuyến khỏe, không tính baseline)",
        "val_far_raw": "Từng chuyến ≥ Chú ý", "val_far_conf": "Sau xác nhận ≥ Chú ý",
        "val_bins": "Tỉ lệ phát hiện theo mức hư hỏng thật",
        "val_cols": {"bin": "Mức hư hỏng", "n": "Số chuyến", "med": "S trung vị",
                     "raw": "Phát hiện (≥ Chú ý)", "conf": "Phát hiện xác nhận (≥ Chú ý)"},
        "val_note": ("Đây là phép thử trên dữ liệu mô phỏng do chính mô hình tạo ra, nên chỉ minh họa quy trình "
                     "kiểm chứng (tương tự chèn nguồn giả ở Planet X Hunter); không phải độ chính xác trên drone thật."),
        "biz_title": "Ước tính doanh thu giản lược",
        "biz_ref": ("**Số liệu tham chiếu từ báo cáo (Chương 4):** vốn đầu tư 1.800 triệu đồng; chiết khấu 18%/năm; "
                    "NPV ≈ 1.229,3 triệu đồng; IRR ≈ 40,8%/năm; hoàn vốn giản đơn ≈ 3,56 năm."),
        "biz_units": "Số bộ bán mới — năm {y}", "biz_hw": "Giá bộ thiết bị (triệu đồng)",
        "biz_sv": "Phí phần mềm + dịch vụ (triệu đồng/drone/năm)", "biz_ret": "Tỷ lệ duy trì dịch vụ",
        "biz_cols": {"year": "Năm", "new_units": "Bộ bán mới", "installed_base": "Drone đang dùng dịch vụ",
                     "rev_hardware": "Doanh thu thiết bị", "rev_recurring": "Doanh thu định kỳ",
                     "rev_total": "Tổng doanh thu", "recurring_share": "Tỉ trọng định kỳ"},
        "biz_note": ("Công thức giản lược: thiết bị bán một lần; phí dịch vụ tính theo tỷ lệ duy trì, năm đầu mỗi thiết bị mới "
                     "chỉ thu nửa năm. Số bộ bán các năm là giả định của người dùng, chưa phải dự báo. Không thay thế mô hình "
                     "tài chính đầy đủ (chi phí, thuế, vốn lưu động, NPV/IRR) trong báo cáo."),
        "biz_unit_label": "Triệu đồng",
        "about_md": """
**DroneGuard SHM** là hệ thống giám sát sức khỏe kết cấu (Structural Health Monitoring) cho drone tải nặng:
4 kênh cảm biến biến dạng + 1 cảm biến gia tốc 3 trục, xử lý dữ liệu để phát hiện sớm suy giảm kết cấu và cảnh báo nhiều cấp.

**Quy trình trong ứng dụng**
1. Mỗi chuyến bay là một bản ghi (4 kênh biến dạng, 3 trục gia tốc, rpm, tải).
2. Làm sạch mẫu xấu, tách thành phần tĩnh/động, lọc notch theo tốc độ quay động cơ, lấy đoạn bay treo.
3. Trích 19 đặc trưng (tần số riêng, năng lượng dải, kurtosis, tải tĩnh trên mỗi kg, ...).
4. So với baseline của chính drone đó (có hiệu chỉnh theo tải và rpm) → điểm bất thường **S** → **Health Index** (0–100).
5. Cảnh báo bốn cấp, chỉ xác nhận khi lặp lại ở 2 chuyến liên tiếp.
6. Xu hướng theo giờ bay và ước lượng số giờ bay còn lại tới ngưỡng.
7. Mỏi vật liệu: đếm chu trình Rainflow trên biến dạng, cộng dồn tổn thương Miner theo từng kênh, chỉ số tập trung tổn thương để gợi ý vị trí.

**Hạn chế cần nêu rõ**
- Dữ liệu mô phỏng dùng mô hình một mode dao động; mọi tham số là [Giả định].
- Ngưỡng cảnh báo được đặt theo phân bố của chuyến khỏe trong mô phỏng; phải hiệu chỉnh lại trên dữ liệu thật.
- Giờ bay còn lại (tab Xu hướng) là ngoại suy thống kê từ điểm S. Tab Mỏi dùng Rainflow + Miner nhưng đường cong ε-N chỉ là giả định hiệu chuẩn theo tuổi thọ baseline, chưa phải dữ liệu vật liệu thật.
- Mặc định coi các chuyến đầu là khỏe; với dữ liệu thật người dùng phải xác nhận điều này.
""",
        "levels": ["Bình thường", "Chú ý", "Cảnh báo", "Dừng bay"],
        "status_map": {},
        "plot": {
            "levels": ["Bình thường", "Chú ý", "Cảnh báo", "Dừng bay"], "baseline": "Vùng baseline",
            "score_S": "Điểm bất thường S", "flight_hours": "Giờ bay tích lũy", "time_s": "Thời gian (s)",
            "flight_plot_note": "Xanh: đoạn bay treo dùng để phân tích · Đỏ: mẫu xấu",
            "psd_baseline": "Trung vị baseline", "psd_flight": "Chuyến đang xem",
            "notch_note": "hài rpm (đã lọc)", "freq_hz": "Tần số (Hz)", "psd_axis": "PSD (µε²/Hz)",
            "no_data": "Không có dữ liệu", "zscore": "z-score so với baseline",
            "pts_fit": "Điểm khớp xu hướng", "pts_out": "Điểm ngoại lai", "model_linear": "Tuyến tính",
            "model_exp": "Mũ (tăng tốc)", "alt": "mô hình còn lại", "flights": "Chuyến bay",
            "true_severity": "Mức hư hỏng thật (mô phỏng)",
            "life_used_axis": "Tuổi thọ đã dùng (%)", "conc_axis": "Tập trung tổn thương (× baseline)",
            "conc_alert": "chú ý (tham khảo)", "range_axis": "Khoảng biến dạng Δε (µε)",
            "cycles_axis": "Số chu trình",
        },
    },
    "en": {
        "lang_label": "🌐 Ngôn ngữ / Language",
        "title": "🛩️ DroneGuard SHM",
        "subtitle": "Structural health monitoring for heavy-lift drones using strain gauges, accelerometers and AI",
        "disclaimer": ("**Demo version.** The simulated data and all model parameters are **[Assumptions]**; not yet "
                       "validated on real drones. Results on simulated data are not the product's accuracy figures."),
        "src_label": "📂 Data source",
        "sources": {"sim": "Simulation", "csv": "Upload CSV"},
        "sim_header": "Simulation parameters",
        "n_drones": "Number of drones", "n_flights": "Flights per drone", "seed": "Random seed",
        "max_sev": "Maximum damage severity", "onset": "Damage onset (fraction of history)",
        "faults": "Probability of a flight with sensor faults",
        "sim_note": "With several drones, the last one is always healthy to test false alarms.",
        "csv_upload": "Choose CSV files (one file = one flight)",
        "csv_fs": "Default sampling rate (Hz) if the file has no fs",
        "csv_drone": "Default drone ID",
        "csv_help": ("Columns: t, s1..s4, ax, ay, az. Metadata lines at the top like `# rpm=5200` "
                     "(fs, rpm, payload_kg, drone_id, flight_hours). Missing flight_hours falls back to file order."),
        "csv_sample": "⬇ Download sample CSV", "csv_errors": "Skipped files:",
        "analysis_header": "Analysis parameters",
        "n_baseline": "Baseline flights (earliest, assumed healthy)",
        "adjust": "Adjust for payload and rpm", "min_quality": "Minimum quality to use as baseline (%)",
        "thr_header": "Alert thresholds on score S",
        "thr_1": "Notice ≥", "thr_2": "Warning ≥", "thr_3": "Stop flying ≥",
        "thr_err": "Thresholds must increase: Notice < Warning < Stop flying.",
        "window": "Trend window (most recent flights)",
        "spinner_data": "Generating data…", "spinner_features": "Extracting per-flight features…",
        "spinner_analysis": "Analyzing health…",
        "no_data": "No data yet. Choose simulation or upload CSV files in the sidebar.",
        "few_baseline": "Drone {d} does not have enough clean flights for a baseline (need ≥ {n}); not scored.",
        "fleet": "Fleet overview", "drone": "Drone", "flight": "Flight",
        "col": {"drone": "Drone", "flights": "Flights", "hours": "Flight hours", "HI": "HI", "S": "Score S",
                "level": "Level (confirmed)", "status": "Trend", "to_warn": "To Warning (h)",
                "to_stop": "To Stop (h)", "name": "Name", "suspect": "Suspect channel",
                "top": "Most deviating features", "quality": "Quality (%)", "base": "Baseline"},
        "tabs": ["📈 Monitoring", "🛰️ Flight", "🧊 Structural FEA", "🔬 Baseline comparison",
         "⏳ Trend & hours left", "🧪 Fatigue", "✅ Validation", "💼 Business", "ℹ️ About"],
        "monitor_none": "No confirmed alerts yet.",
        "monitor_all": "All flights table",
        "flight_info": "Flight {i}/{n} — {name}",
        "m_hours": "Cumulative flight hours", "m_rpm": "rpm", "m_payload": "Payload (kg)", "m_clean": "Usable samples (%)",
        "m_hover": "Hover segment (s)", "m_level": "Alert level", "m_suspect": "Suspect channel",
        "m_fn": "Natural frequency (Hz)", "m_fn_base": "Baseline (Hz)", "m_stiff": "Estimated stiffness loss",
        "psd_title": "Power spectrum (rpm-notched)", "z_title": "Features deviating from baseline (z)",
        "z_note": "|z| ≥ 3 in red. loc_* features show which strain channel has unusually high local energy.",
        "trend_status": "Status", "trend_model": "Model", "trend_Snow": "Current score S",
        "trend_onset": "Degradation onset ≈ hour", "trend_none": "No trend to plot for this drone (not enough data).",
        "trend_warn": "To Warning threshold", "trend_stop": "To Stop threshold",
        "trend_caveat": ("Statistical extrapolation from few points, not a physics-based fatigue life prediction. The 10–90% "
                         "range covers both models but may still understate real uncertainty."),
        "hours_unit": "h", "already": "already exceeded", "unknown": "undetermined",
        "fat_header": "Fatigue parameters",
        "fat_m": "ε-N curve exponent (m)", "fat_gate": "Ignore cycles smaller than (µε)",
        "fat_goodman": "Mean-strain correction (Goodman)", "fat_life": "Assumed baseline life (flight hours)",
        "spinner_fatigue": "Counting Rainflow cycles…",
        "fat_warn": ("**Illustrative only, no material basis.** The ε-N curve is calibrated so baseline flights have the assumed "
                     "life (sidebar), so '% life used' mainly reflects flight hours divided by that assumption. "
                     "Absolute numbers need an ε-N curve measured from fatigue tests on real carbon-fiber specimens."),
        "fat_used": "Life used (worst channel)", "fat_worst": "Most-accumulating channel",
        "fat_conc": "Damage concentration (recent)", "fat_conc_ch": "Concentrated channel",
        "fat_left": "Flight hours left (recent rate)", "fat_left_pess": "Pessimistic (fastest flight)",
        "fat_rate": "Damage rate vs baseline (load-normalized)",
        "fat_hist": "Rainflow cycles of the selected flight (most-accumulating channel)",
        "fat_note": ("Damage scales as (load)^m, so it is dominated by static load cycles (takeoff/landing) and shock pulses; hover "
                     "vibration contributes very little. The concentration index compares each channel's damage share with baseline: "
                     "near 1 is normal, high on one channel suggests where to look. The simulator does not yet model static strain "
                     "rising as stiffness is lost, so the total damage rate does not rise with damage; this is unverified on real structures."),
        "fat_table": "Most recent flights",
        "fat_cols": {"hours": "Flight hours", "worst": "Worst channel", "life": "Life used (%)",
                     "rate": "Rate/baseline", "conc": "Concentration", "conc_ch": "Channel"},
        "val_title": "Validation against simulation ground truth",
        "val_only_sim": "This tab needs simulated data (true damage levels). CSV data has no ground truth.",
        "val_far": "False alarms (healthy flights, baseline excluded)",
        "val_far_raw": "Per flight ≥ Notice", "val_far_conf": "After confirmation ≥ Notice",
        "val_bins": "Detection rate by true damage level",
        "val_cols": {"bin": "Damage level", "n": "Flights", "med": "Median S",
                     "raw": "Detected (≥ Notice)", "conf": "Confirmed detection (≥ Notice)"},
        "val_note": ("This test runs on data generated by the same model, so it only illustrates the validation workflow "
                     "(like injecting fake sources in Planet X Hunter); it is not accuracy on real drones."),
        "biz_title": "Simplified revenue estimate",
        "biz_ref": ("**Reference figures from the report (Chapter 4):** investment 1,800 million VND; 18%/yr discount rate; "
                    "NPV ≈ 1,229.3 million VND; IRR ≈ 40.8%/yr; simple payback ≈ 3.56 years."),
        "biz_units": "New sets sold — year {y}", "biz_hw": "Hardware set price (million VND)",
        "biz_sv": "Software + service fee (million VND/drone/yr)", "biz_ret": "Service retention rate",
        "biz_cols": {"year": "Year", "new_units": "New sets", "installed_base": "Drones on service",
                     "rev_hardware": "Hardware revenue", "rev_recurring": "Recurring revenue",
                     "rev_total": "Total revenue", "recurring_share": "Recurring share"},
        "biz_note": ("Simplified formula: hardware sold once; service fees follow the retention rate, with half a year of fees in a "
                     "new set's first year. Units sold per year are user assumptions, not forecasts. Not a substitute for the "
                     "report's full financial model (costs, tax, working capital, NPV/IRR)."),
        "biz_unit_label": "Million VND",
        "about_md": """
**DroneGuard SHM** is a Structural Health Monitoring system for heavy-lift drones:
4 strain-gauge channels + 1 triaxial accelerometer, with data processing to detect structural degradation early and raise multi-level alerts.

**Pipeline in this app**
1. Each flight is one record (4 strain channels, 3 accelerometer axes, rpm, payload).
2. Clean bad samples, split static/dynamic parts, notch out motor rotation harmonics, keep the hover segment.
3. Extract 19 features (natural frequency, band energy, kurtosis, static load per kg, ...).
4. Compare with that drone's own baseline (adjusted for payload and rpm) → anomaly score **S** → **Health Index** (0–100).
5. Four alert levels, confirmed only when repeated on 2 consecutive flights.
6. Trend over flight hours and an estimate of remaining flight hours to the thresholds.
7. Fatigue: Rainflow cycle counting on strain, Miner damage accumulation per channel, and a damage-concentration index that hints at location.

**Limitations to state clearly**
- Simulated data uses a single-mode vibration model; every parameter is an [Assumption].
- Alert thresholds are set from healthy-flight statistics in simulation and must be recalibrated on real data.
- Remaining hours (Trend tab) is a statistical extrapolation from score S. The Fatigue tab uses Rainflow + Miner, but its ε-N curve is only an assumption calibrated to baseline life, not real material data.
- The earliest flights are assumed healthy; with real data the user must confirm this.
""",
        "levels": ["Normal", "Notice", "Warning", "Stop flying"],
        "status_map": {
            "Ổn định": "Stable", "Suy giảm": "Degrading",
            "Suy giảm - đã vượt ngưỡng cảnh báo": "Degrading - warning threshold exceeded",
            "Chưa đủ dữ liệu": "Not enough data", "Không khớp được xu hướng": "No trend fit",
            "Không đủ dữ liệu": "Not enough data",
        },
        "plot": {
            "levels": ["Normal", "Notice", "Warning", "Stop flying"], "baseline": "Baseline region",
            "score_S": "Anomaly score S", "flight_hours": "Cumulative flight hours", "time_s": "Time (s)",
            "flight_plot_note": "Green: hover segment used for analysis · Red: bad samples",
            "psd_baseline": "Baseline median", "psd_flight": "Selected flight",
            "notch_note": "rpm harmonics (notched)", "freq_hz": "Frequency (Hz)", "psd_axis": "PSD (µε²/Hz)",
            "no_data": "No data", "zscore": "z-score vs baseline",
            "pts_fit": "Points fitting the trend", "pts_out": "Outliers", "model_linear": "Linear",
            "model_exp": "Exponential (accelerating)", "alt": "alternative model", "flights": "Flights",
            "true_severity": "True damage severity (simulation)",
            "life_used_axis": "Life used (%)", "conc_axis": "Damage concentration (× baseline)",
            "conc_alert": "notice (reference)", "range_axis": "Strain range Δε (µε)",
            "cycles_axis": "Cycles",
        },
    },
}
T = TEXTS[st.session_state.lang]
L = T["plot"]
LEVEL_ICONS = ["🟢", "🟡", "🟠", "🔴"]


def tr_status(s) -> str:
    """Dịch trạng thái do health/trend trả về (tiếng Việt) sang ngôn ngữ đang chọn."""
    return T["status_map"].get(s, s)


def fmt_hours(h, lo=np.nan, hi=np.nan) -> str:
    if h is None or not np.isfinite(h):
        return "—"
    if h <= 0:
        return T["already"]
    s = f"≈ {h:.1f} {T['hours_unit']}"
    if np.isfinite(lo) and np.isfinite(hi):
        s += f" ({lo:.1f}–{hi:.1f})"
    elif np.isfinite(lo):
        s += f" (≥ {lo:.1f})"
    return s


# ==============================================================================
# 1. THANH BÊN: nguồn dữ liệu + tham số
# ==============================================================================
@st.cache_resource(show_spinner=False, max_entries=1)
def sample_csv_bytes() -> bytes:
    rec = simulate.simulate_flight(duration=10, severity=0.2, seed=7, flight_hours=12.0,
                                   drone_id="UAV-01", rpm=5100, payload_kg=11)
    path = os.path.join(tempfile.mkdtemp(), "sample.csv")
    sensor_io.save_csv_record(rec, path)
    with open(path, "rb") as f:
        return f.read()


with st.sidebar:
    st.selectbox(T["lang_label"], ["vi", "en"], key="lang",
                 format_func=lambda c: {"vi": "Tiếng Việt", "en": "English"}[c])
    source = st.radio(T["src_label"], ["sim", "csv"], key="source",
                      format_func=lambda k: T["sources"][k])

    sim_params, uploads, csv_defaults = None, [], {}
    if source == "sim":
        st.subheader(T["sim_header"])
        sim_params = {
            "n_drones": st.slider(T["n_drones"], 1, 3, 3, key="n_drones"),
            "n_flights": st.slider(T["n_flights"], 20, 80, 40, key="n_flights"),
            "seed": int(st.number_input(T["seed"], 0, 9999, 1, key="seed")),
            "max_sev": st.slider(T["max_sev"], 0.05, 0.50, 0.30, 0.05, key="max_sev"),
            "onset": st.slider(T["onset"], 0.30, 0.80, 0.50, 0.05, key="onset"),
            "faults": st.slider(T["faults"], 0.0, 0.4, 0.15, 0.05, key="faults"),
        }
        st.caption(T["sim_note"])
    else:
        uploads = st.file_uploader(T["csv_upload"], type=["csv"], accept_multiple_files=True,
                                   key="csv_files", help=T["csv_help"]) or []
        csv_defaults = {"fs": float(st.number_input(T["csv_fs"], 10.0, 20000.0, 1000.0, key="csv_fs")),
                        "drone_id": st.text_input(T["csv_drone"], "UAV-01", key="csv_drone")}
        st.download_button(T["csv_sample"], sample_csv_bytes(), file_name="droneguard_sample.csv",
                           mime="text/csv", key="dl_sample")

    st.subheader(T["analysis_header"])
    n_baseline = st.slider(T["n_baseline"], health.MIN_BASELINE, 15, 10, key="n_baseline")
    adjust = st.checkbox(T["adjust"], True, key="adjust")
    min_quality = st.slider(T["min_quality"], 50, 100, 80, key="min_quality")
    st.caption(T["thr_header"])
    t1 = st.number_input(T["thr_1"], 0.5, 50.0, float(health.LEVEL_THRESHOLDS[0]), 0.5, key="thr1")
    t2 = st.number_input(T["thr_2"], 0.5, 50.0, float(health.LEVEL_THRESHOLDS[1]), 0.5, key="thr2")
    t3 = st.number_input(T["thr_3"], 0.5, 50.0, float(health.LEVEL_THRESHOLDS[2]), 0.5, key="thr3")
    window = st.slider(T["window"], 8, 30, 15, key="window")
    st.subheader(T["fat_header"])
    fat_m = st.slider(T["fat_m"], 6.0, 16.0, float(fatigue.DEFAULT_M), 1.0, key="fat_m")
    fat_gate = st.slider(T["fat_gate"], 1.0, 10.0, float(fatigue.DEFAULT_GATE_UE), 0.5, key="fat_gate")
    fat_goodman = st.checkbox(T["fat_goodman"], True, key="fat_goodman")
    fat_life = st.number_input(T["fat_life"], 100.0, 50000.0, float(fatigue.DEFAULT_TARGET_LIFE_H), 100.0, key="fat_life")

thresholds = (float(t1), float(t2), float(t3))
if not (thresholds[0] < thresholds[1] < thresholds[2]):
    st.sidebar.error(T["thr_err"])
    st.stop()

# ==============================================================================
# 2. TẢI DỮ LIỆU + PHÂN TÍCH (có cache)
# ==============================================================================
@st.cache_resource(show_spinner=T["spinner_data"], max_entries=3)
def load_sim(n_drones, n_flights, seed, max_sev, onset, faults):
    return sensor_io.load_sim_fleet(n_drones=n_drones, seed=seed, onset_frac=onset,
                                    n_flights=n_flights, max_severity=max_sev, faults_prob=faults)


@st.cache_resource(show_spinner=T["spinner_data"], max_entries=3)
def load_csv(files_key, fs_default, drone_default, _blobs):
    tmp = tempfile.mkdtemp()
    paths = []
    for name, data in _blobs:
        p = os.path.join(tmp, os.path.basename(name))
        with open(p, "wb") as f:
            f.write(data)
        paths.append(p)
    errors = []
    recs = sensor_io.load_user_csvs(paths, defaults={"fs": fs_default, "drone_id": drone_default}, errors=errors)
    return recs, errors


@st.cache_resource(show_spinner=T["spinner_features"], max_entries=3)
def compute_features(data_key, _records):
    return signal_proc.extract_all(_records)


@st.cache_resource(show_spinner=T["spinner_analysis"], max_entries=6)
def run_analysis(data_key, n_baseline, adjust, min_quality, thr, _records, _features):
    return health.analyze_fleet(_records, n_baseline, adjust=adjust, thresholds=thr,
                                min_quality=min_quality, features=_features)


FAT_EDGES = np.geomspace(3.0, 800.0, 16)


@st.cache_resource(show_spinner=T["spinner_fatigue"], max_entries=4)
def compute_raw_fatigue(data_key, m, gate, goodman, _records):
    return fatigue.raw_damage(_records, m=m, gate_ue=gate, goodman=goodman, hist_bins=FAT_EDGES)


records, load_errors = [], []
if source == "sim":
    data_key = ("sim",) + tuple(sim_params.values())
    records = load_sim(**sim_params)
else:
    blobs = [(u.name, u.getvalue()) for u in uploads]
    if blobs:
        digest = hashlib.sha1(b"".join(n.encode() + d for n, d in blobs)).hexdigest()
        data_key = ("csv", digest, csv_defaults["fs"], csv_defaults["drone_id"])
        records, load_errors = load_csv(digest, csv_defaults["fs"], csv_defaults["drone_id"], blobs)

st.title(T["title"])
st.caption(T["subtitle"])
st.warning(T["disclaimer"])
if load_errors:
    st.error(T["csv_errors"] + "\n\n" + "\n".join(f"- {e}" for e in load_errors))
if not records:
    st.info(T["no_data"])
    st.stop()

features = compute_features(data_key, records)
res = run_analysis(data_key, n_baseline, adjust, min_quality, thresholds, records, features)
tb, F_df, infos = res["table"], res["features"], res["infos"]
trends = trend.analyze_trends(res, window=window, thresholds=thresholds)
summ = trends["summary"].set_index("drone_id")
raw_fat = compute_raw_fatigue(data_key, float(fat_m), float(fat_gate), bool(fat_goodman), records)
fat = fatigue.analyze_fatigue(records, tb["is_baseline"].to_numpy(), m=float(fat_m), gate_ue=float(fat_gate),
                              goodman=bool(fat_goodman), target_life_h=float(fat_life), raw=raw_fat)
fat_tb = fat["table"]
drones = sorted(tb["drone_id"].unique())
for d in drones:
    if d not in res["baselines"]:
        st.warning(T["few_baseline"].format(d=d, n=health.MIN_BASELINE))


def lvl_name(i, s=None) -> str:
    if s is not None and not np.isfinite(s):
        return tr_status("Không đủ dữ liệu")
    return T["levels"][int(i)]


# ==============================================================================
# 3. TỔNG QUAN ĐỘI BAY
# ==============================================================================
st.subheader(T["fleet"])
rows = []
for d in drones:
    g = tb[tb["drone_id"] == d].sort_values("flight_hours")
    gv = g[np.isfinite(g["S"])]
    last = gv.iloc[-1] if len(gv) else g.iloc[-1]
    sm = summ.loc[d] if d in summ.index else None
    rows.append({
        T["col"]["drone"]: d, T["col"]["flights"]: len(g), T["col"]["hours"]: round(float(g["flight_hours"].max()), 1),
        T["col"]["HI"]: round(float(last["HI"]), 0) if np.isfinite(last["HI"]) else np.nan,
        T["col"]["S"]: round(float(last["S"]), 2) if np.isfinite(last["S"]) else np.nan,
        T["col"]["level"]: f"{LEVEL_ICONS[int(last['level_confirmed'])]} {lvl_name(last['level_confirmed'], last['S'])}"
        if np.isfinite(last["S"]) else "—",
        T["col"]["status"]: tr_status(sm["status"]) if sm is not None else "—",
        T["col"]["to_warn"]: fmt_hours(sm["hours_to_warning"], sm["warning_lo"], sm["warning_hi"]) if sm is not None else "—",
        T["col"]["to_stop"]: fmt_hours(sm["hours_to_stop"], sm["stop_lo"], sm["stop_hi"]) if sm is not None else "—",
    })
cols = st.columns(len(drones))
for c, r in zip(cols, rows):
    with c:
        hi = r[T["col"]["HI"]]
        st.metric(r[T["col"]["drone"]], "—" if not np.isfinite(hi) else f"HI {hi:.0f}")
        st.caption(f"{r[T['col']['level']]} · {r[T['col']['status']]}")
st.dataframe(pd.DataFrame(rows), hide_index=True)

# --- chọn drone + chuyến bay (dùng chung cho các tab) -------------------------
if st.session_state.get("drone_sel") not in drones:
    st.session_state.pop("drone_sel", None)
drone = st.selectbox(T["drone"], drones, key="drone_sel")
gd = tb[tb["drone_id"] == drone].sort_values("flight_hours")
idx_list = list(gd.index)
n_fl = len(idx_list)
if st.session_state.get("flight_pos", n_fl) > n_fl or st.session_state.get("flight_pos", 1) < 1:
    st.session_state["flight_pos"] = n_fl
pos = st.slider(T["flight"], 1, max(n_fl, 2), n_fl, key="flight_pos") if n_fl > 1 else 1
pos = min(int(pos), n_fl)
gi = idx_list[pos - 1]
rec, info, row, z_row = records[gi], infos[gi], tb.loc[gi], res["z"].loc[gi]
st.caption(T["flight_info"].format(i=pos, n=n_fl, name=rec["name"]))

tabs = st.tabs(T["tabs"])

# ------------------------------------------------------------------ 3.1 Giám sát
with tabs[0]:
    fig = plots.fig_monitor(gd, thresholds, L)
    st.pyplot(fig)
    plt.close(fig)

    def table_view(df):
        v = pd.DataFrame({
            T["col"]["name"]: df["name"], T["col"]["hours"]: df["flight_hours"].round(1),
            T["col"]["S"]: df["S"].round(2), T["col"]["HI"]: df["HI"].round(0),
            T["col"]["level"]: [f"{LEVEL_ICONS[int(l)]} {lvl_name(l, s)}" for l, s in zip(df["level_confirmed"], df["S"])],
            T["col"]["suspect"]: df["suspect_channel"].fillna("—"),
            T["col"]["top"]: df["top_features"],
            T["col"]["quality"]: df["quality"].round(1),
            T["col"]["base"]: ["✔" if b else "" for b in df["is_baseline"]],
        })
        return v

    st.markdown(f"**{T['monitor_recent']}**")
    alerts = gd[gd["level_confirmed"] >= 1].tail(10)
    if len(alerts):
        st.dataframe(table_view(alerts.iloc[::-1]), hide_index=True)
    else:
        st.info(T["monitor_none"])
    with st.expander(T["monitor_all"]):
        st.dataframe(table_view(gd), hide_index=True)

# ------------------------------------------------------------------ 3.2 Chuyến bay
with tabs[1]:
    c = st.columns(4)
    c[0].metric(T["m_hours"], f"{rec['flight_hours']:.1f}")
    c[1].metric(T["m_rpm"], "—" if not np.isfinite(rec["rpm"]) else f"{rec['rpm']:.0f}")
    c[2].metric(T["m_payload"], "—" if not np.isfinite(rec["payload_kg"]) else f"{rec['payload_kg']:.1f}")
    c[3].metric(T["m_clean"], f"{rec['clean_ratio']:.1f}")
    c = st.columns(3)
    c[0].metric(T["m_hover"], f"{info['hover_s']:.1f}")
    c[1].metric(T["m_level"], f"{LEVEL_ICONS[int(row['level_confirmed'])]} {lvl_name(row['level_confirmed'], row['S'])}")
    c[2].metric(T["m_suspect"], row["suspect_channel"] if isinstance(row["suspect_channel"], str) else "—")
    fig = plots.fig_flight(rec, info, L)
    st.pyplot(fig)
    plt.close(fig)

# ------------------------------------------------------------------ 3.2b Mô phỏng kết cấu FEA (ANSYS-style)
# ------------------------------------------------------------------ 3.2b Mô phỏng kết cấu FEA (ANSYS-style)
with tabs[2]:
    st.caption(f"Mô phỏng phân bố ứng suất & biến dạng theo thời gian — {drone} ({len(gd)} chuyến bay)")
    gf_drone = fat_tb[fat_tb["drone_id"] == drone]
    fea_html = plots.ansys_drone_html(gd, gf_drone, res["z"], F_df, lang=st.session_state.lang)
    components.html(fea_html, height=550, scrolling=False)

# ------------------------------------------------------------------ 3.3 So sánh baseline
with tabs[3]:
    base_idx = list(gd.index[gd["is_baseline"]])
    f_sel, p_sel = info["f"], info["psd"]
    p_base = None
    fn_base = np.nan
    if base_idx:
        stack = [np.interp(f_sel, infos[i]["f"], infos[i]["psd"]) for i in base_idx]
        p_base = np.median(stack, axis=0)
        fn_base = float(np.nanmedian(F_df.loc[base_idx, "fn_strain_hz"]))
    fn_sel = float(F_df.loc[gi, "fn_strain_hz"])
    c = st.columns(3)
    c[0].metric(T["m_fn"], "—" if not np.isfinite(fn_sel) else f"{fn_sel:.2f}")
    c[1].metric(T["m_fn_base"], "—" if not np.isfinite(fn_base) else f"{fn_base:.2f}")
    loss = trend.stiffness_loss_pct(fn_sel, fn_base) if np.isfinite(fn_sel) and np.isfinite(fn_base) else np.nan
    c[2].metric(T["m_stiff"], "—" if not np.isfinite(loss) else f"{loss:.1f} %")
    st.markdown(f"**{T['psd_title']}**")
    fig = plots.fig_psd(f_sel, p_sel, f_sel if p_base is not None else None, p_base, fn_sel, fn_base,
                        rec["rpm"], L)
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(f"**{T['z_title']}**")
    fig = plots.fig_zscores(z_row, L)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(T["z_note"])

# ------------------------------------------------------------------ 3.4 Xu hướng
with tabs[4]:
    sm = summ.loc[drone] if drone in summ.index else None
    if sm is not None:
        c = st.columns(4)
        c[0].metric(T["trend_status"], tr_status(sm["status"]))
        c[1].metric(T["trend_Snow"], "—" if not np.isfinite(sm["S_now"]) else f"{sm['S_now']:.2f}")
        c[2].metric(T["m_stiff"], "—" if not np.isfinite(sm["stiffness_loss_pct"]) else f"{sm['stiffness_loss_pct']:.1f} %")
        c[3].metric(T["trend_onset"], "—" if not np.isfinite(sm["onset_hours"]) else f"{sm['onset_hours']:.0f}")
        c = st.columns(2)
        c[0].metric(T["trend_warn"], fmt_hours(sm["hours_to_warning"], sm["warning_lo"], sm["warning_hi"]))
        c[1].metric(T["trend_stop"], fmt_hours(sm["hours_to_stop"], sm["stop_lo"], sm["stop_hi"]))
    if drone in trends["trends"]:
        fig = plots.fig_trend(trends["trends"][drone], L)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info(T["trend_none"])
    st.caption(T["trend_caveat"])

# ------------------------------------------------------------------ 3.5 Mỏi vật liệu
with tabs[5]:
    st.warning(T["fat_warn"])
    gf = fat_tb[fat_tb["drone_id"] == drone].sort_values("flight_hours")
    life = fatigue.remaining_life(gf, fat["d_fail"])
    recent = gf.tail(8)
    c = st.columns(4)
    c[0].metric(T["fat_used"], f"{gf['life_used_pct'].iloc[-1]:.1f} %")
    c[1].metric(T["fat_worst"], gf[[f"cum_{n}" for n in sensor_io.STRAIN_NAMES]].iloc[-1].astype(float).idxmax().replace("cum_", ""))
    c[2].metric(T["fat_conc"], f"× {recent['conc_max'].median():.2f}")
    mode_ch = recent["conc_channel"].mode()
    c[3].metric(T["fat_conc_ch"], mode_ch.iloc[0] if len(mode_ch) else "—")
    c = st.columns(3)
    c[0].metric(T["fat_left"], fmt_hours(life["hours"]) if life else "—")
    c[1].metric(T["fat_left_pess"], fmt_hours(life["hours_pessimistic"]) if life else "—")
    c[2].metric(T["fat_rate"], f"× {recent['rate_ratio_adj'].median():.2f}")
    fig = plots.fig_fatigue(gf, fat["d_fail"], L)
    st.pyplot(fig)
    plt.close(fig)
    rd = raw_fat["rd"][gi]
    if rd["hist"] is not None:
        wk = int(np.argmax([fat_tb.loc[gi, f"D_{n}"] for n in sensor_io.STRAIN_NAMES]))
        base_ids = [i for i in gd.index[gd["is_baseline"]]]
        hb = np.median([raw_fat["rd"][i]["hist"][wk] for i in base_ids], axis=0) if base_ids else None
        st.markdown(f"**{T['fat_hist']}**")
        fig = plots.fig_rainflow(FAT_EDGES, rd["hist"][wk], hb, L, sensor_io.STRAIN_NAMES[wk])
        st.pyplot(fig)
        plt.close(fig)
    st.markdown(f"**{T['fat_table']}**")
    fc = T["fat_cols"]
    st.dataframe(pd.DataFrame({
        fc["hours"]: gf["flight_hours"].round(1), fc["worst"]: gf["worst_channel"],
        fc["life"]: gf["life_used_pct"].round(2), fc["rate"]: gf["rate_ratio_adj"].round(2),
        fc["conc"]: gf["conc_max"].round(2), fc["conc_ch"]: gf["conc_channel"].fillna("—")}).tail(10).iloc[::-1],
        hide_index=True)
    st.caption(T["fat_note"])

# ------------------------------------------------------------------ 3.5 Kiểm chứng
with tabs[6]:
    st.markdown(f"**{T['val_title']}**")
    if not all(r["truth"] is not None for r in records):
        st.info(T["val_only_sim"])
    else:
        vdf = pd.DataFrame({
            "sev": [r["truth"]["severity"] for r in records], "S": tb["S"].to_numpy(),
            "is_baseline": tb["is_baseline"].to_numpy(), "level": tb["level"].to_numpy(),
            "conf": tb["level_confirmed"].to_numpy(),
        })
        vdf = vdf[np.isfinite(vdf["S"])]
        ev = vdf[~vdf["is_baseline"]]
        healthy = ev[ev["sev"] == 0]
        st.markdown(f"{T['val_far']} — n = {len(healthy)}")
        c = st.columns(2)
        c[0].metric(T["val_far_raw"], f"{100 * (healthy['level'] >= 1).mean():.1f} %" if len(healthy) else "—")
        c[1].metric(T["val_far_conf"], f"{100 * (healthy['conf'] >= 1).mean():.1f} %" if len(healthy) else "—")
        bins = [-1e-9, 1e-9, 0.05, 0.10, 0.15, 0.20, 1.0]
        names = ["0", "0–0.05", "0.05–0.10", "0.10–0.15", "0.15–0.20", "> 0.20"]
        ev = ev.assign(bin=pd.cut(ev["sev"], bins=bins, labels=names))
        agg = ev.groupby("bin", observed=True).agg(
            n=("S", "size"), med=("S", "median"),
            raw=("level", lambda s: 100 * (s >= 1).mean()),
            conf=("conf", lambda s: 100 * (s >= 1).mean())).reset_index()
        vc = T["val_cols"]
        st.markdown(f"**{T['val_bins']}**")
        st.dataframe(pd.DataFrame({vc["bin"]: agg["bin"].astype(str), vc["n"]: agg["n"],
                                   vc["med"]: agg["med"].round(2),
                                   vc["raw"]: agg["raw"].round(0).astype(int).astype(str) + " %",
                                   vc["conf"]: agg["conf"].round(0).astype(int).astype(str) + " %"}),
                     hide_index=True)
        fig = plots.fig_validation(vdf, thresholds, L)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(T["val_note"])

# ------------------------------------------------------------------ 3.6 Kinh doanh
with tabs[7]:
    st.markdown(f"**{T['biz_title']}**")
    st.info(T["biz_ref"])
    defaults = [60, 90, 120, 120]
    cc = st.columns(4)
    units = [int(cc[i].number_input(T["biz_units"].format(y=2 + i), 0, 5000, defaults[i], 10, key=f"biz_u{i}"))
             for i in range(4)]
    cc = st.columns(3)
    price_hw = cc[0].number_input(T["biz_hw"], 0.0, 500.0, 25.0, 0.5, key="biz_hw")
    price_sv = cc[1].number_input(T["biz_sv"], 0.0, 100.0, 6.0, 0.1, key="biz_sv")
    retention = cc[2].slider(T["biz_ret"], 0.5, 1.0, 0.9, 0.05, key="biz_ret")
    proj = business.revenue_projection(units, price_hw=float(price_hw), price_service=float(price_sv),
                                       retention=float(retention))
    bc = T["biz_cols"]
    chart = proj.set_index("year")[["rev_hardware", "rev_recurring"]].rename(
        columns={"rev_hardware": bc["rev_hardware"], "rev_recurring": bc["rev_recurring"]})
    st.bar_chart(chart)
    show = proj.rename(columns=bc).copy()
    show[bc["recurring_share"]] = (proj["recurring_share"] * 100).round(0).astype(int).astype(str) + " %"
    for k in ("new_units", "installed_base", "rev_hardware", "rev_recurring", "rev_total"):
        show[bc[k]] = proj[k].round(1)
    st.dataframe(show, hide_index=True)
    st.caption(f"{T['biz_unit_label']} · {T['biz_note']}")

# ------------------------------------------------------------------ 3.7 Giới thiệu
with tabs[8]:
    st.markdown(T["about_md"])
