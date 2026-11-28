"""Vẽ hình báo cáo từ JSON đã đo. Chạy trực tiếp bằng Python có matplotlib."""

import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[2] / "backend/evaluation/results"
TEAL = "#00796b"
GRAY = "#586677"


def decimal(value, digits=4):
    """Định dạng một giá trị số với dấu phẩy thập phân."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def percent(value):
    """Đổi tỷ lệ 0–1 sang phần trăm để ghi trên hình."""
    return decimal(value * 100, 2) + "%"


def draw(rows, destination, title, value_key, ci_key, count_key=None):
    """Vẽ các dòng theo thứ tự trong JSON và ghi PNG 200 dpi, kèm mẫu số và KTC."""
    is_delta = value_key == "delta"
    fmt = decimal if is_delta else percent
    height = max(3.6, 1.6 + 0.75 * len(rows))
    fig, ax = plt.subplots(figsize=(10.6, height), layout="constrained")
    labels = []
    bounds = []
    for i, row in enumerate(rows):
        val = row[value_key]
        lo, hi = row[ci_key]
        bounds.extend([val, lo, hi])
        if is_delta:
            color = GRAY if lo <= 0 <= hi else TEAL
            ax.plot(val, i, "o", color=color, markersize=7, zorder=3)
        else:
            ax.barh(i, val, height=0.34, color="#97d5cc", zorder=2)
        ax.hlines(i, lo, hi, color=GRAY, linewidth=1.4, zorder=2)
        ax.vlines([lo, hi], i - 0.09, i + 0.09, color=GRAY, linewidth=1.4)
        labels.append(fill(row["label"], width=35))
        count = f"n={row['n']}" if is_delta else f"{row[count_key]}/{row['n_in' if value_key == 'rate' else 'n']}"
        ax.text(1.025, i, f"{count}   ·   {fmt(val)}   [{fmt(lo)}; {fmt(hi)}]",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9)
    if is_delta:
        ax.axvline(0, ls="--", color=GRAY, linewidth=1)
        ax.set_xlim(min(-0.16, *bounds) - 0.005, max(0.04, *bounds) + 0.005)
        ax.xaxis.set_major_locator(MultipleLocator(0.04))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: decimal(x, 2)))
        ax.set_xlabel("Thay đổi C-index so với khi đủ mô thức")
    else:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: decimal(100 * x, 0) + "%"))
        ax.set_xlabel("Tỷ lệ lỗi" if value_key == "rate" else "Tỷ lệ phân loại đúng")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(title + "\nKhoảng tin cậy 95%", loc="left", fontsize=14, pad=16)
    ax.grid(axis="x", color="#dee3e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.savefig(destination, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    """Đọc từng nguồn độc lập để thiếu dữ liệu MRI vẫn xuất được hình tiên lượng."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    for source, name, key, title, value, interval, count in [
        ("prognosis_ablation.json", "fig_ablation_forest.png", "rows",
         "Tiên lượng khi bỏ từng mô thức", "delta", "delta_ci95", None),
        ("mri_e2e_summary.json", "fig_stage_errors.png", "stages",
         "Lỗi theo từng chặng MRI", "rate", "ci95", "n_error"),
        ("mri_e2e_summary.json", "fig_crop_accuracy.png", "classification_by_crop",
         "Độ chính xác phân loại theo cách cắt ROI", "accuracy", "ci95", "n_correct"),
    ]:
        if not (RESULTS / source).is_file():
            print(f"bỏ qua {name}: thiếu {source}")
            continue
        data = json.loads((RESULTS / source).read_text(encoding="utf-8"))
        draw(data[key], OUT / name, title, value, interval, count)
        print(f"{name}: {len(data[key])} dòng")


if __name__ == "__main__":
    main()
