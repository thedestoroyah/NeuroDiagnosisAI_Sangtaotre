import type { Ci } from "./types";

const percent = new Intl.NumberFormat("vi-VN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

/** Chuyển tỷ lệ từ 0–1 sang phần trăm để hiển thị. */
export function formatPct(value: number | null | undefined): string {
  return value == null ? "—" : percent.format(value * 100) + "%";
}

/** Định dạng hai cận của khoảng tin cậy trên cùng thang phần trăm. */
export function formatCi(ci: Ci | null | undefined): string {
  return ci == null ? "—" : `95%: ${percent.format(ci[0] * 100)}–${formatPct(ci[1])}`;
}

/** Giữ nguyên đơn vị C-index và dấu của chênh lệch khi bỏ mô thức. */
export function formatDelta(value: number): string {
  const sign = value < 0 ? "−" : value > 0 ? "+" : "";
  return sign + Math.abs(value).toFixed(4).replace(".", ",");
}
