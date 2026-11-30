"""Ước tính doanh thu giản lược cho tab Kinh doanh của app DroneGuard SHM.

Chỉ dùng công thức doanh thu nêu trong báo cáo (bán bộ thiết bị + phí dịch vụ định kỳ với tỷ lệ
duy trì 90%/năm, năm đầu mỗi thiết bị mới chỉ thu nửa năm). KHÔNG thay thế mô hình tài chính đầy đủ
(chi phí, thuế, vốn lưu động, NPV/IRR) trong báo cáo. Đơn vị: triệu đồng.
"""
from __future__ import annotations

import pandas as pd


def revenue_projection(new_units, *, price_hw: float = 25.0, price_service: float = 6.0,
                       retention: float = 0.9, first_year_share: float = 0.5,
                       first_year: int = 2) -> pd.DataFrame:
    """new_units: số bộ bán mới mỗi năm (năm đầu tiên của danh sách = first_year).
    Giá dịch vụ 6,0 = phần mềm AI 4,8 + dịch vụ phân tích định kỳ 1,2 (triệu đồng/drone/năm)."""
    rows, base = [], 0.0
    for i, u in enumerate(new_units):
        renewing = base * retention
        rev_hw = u * price_hw
        rev_rec = renewing * price_service + u * price_service * first_year_share
        base = renewing + u
        total = rev_hw + rev_rec
        rows.append({"year": first_year + i, "new_units": float(u), "installed_base": base,
                     "rev_hardware": rev_hw, "rev_recurring": rev_rec, "rev_total": total,
                     "recurring_share": (rev_rec / total) if total > 0 else 0.0})
    return pd.DataFrame(rows)
