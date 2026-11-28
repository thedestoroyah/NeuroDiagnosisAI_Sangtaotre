import { formatDelta } from "./format";
import type { PrognosisAblation } from "./types";

/** So sánh Δ C-index và KTC 95%; dùng chung trục cho kết quả thật và minh họa. */
export function AblationForestPlot({ data }: { data: PrognosisAblation | null }) {
  if (!data?.rows.length) return <p>Chưa có số liệu</p>;
  // Giữ miền chuẩn theo dữ liệu thật; mở rộng khi một lần đo mới vượt miền này.
  const min = Math.min(-0.16, ...data.rows.map(row => row.delta_ci95[0]));
  const max = Math.max(0.04, ...data.rows.map(row => row.delta_ci95[1]));
  const x = (v: number) => 8 + (v - min) / (max - min) * 324;
  const bottom = data.rows.length * 44;
  return (
    <svg role="img" aria-label="Thay đổi C-index khi bỏ từng mô thức và khoảng tin cậy 95%" viewBox={`0 0 340 ${bottom + 32}`} className="w-full max-w-xl text-slate-200" fontSize="12">
      <line x1={x(0)} x2={x(0)} y1="1" y2={bottom} stroke="currentColor" strokeDasharray="3 4" opacity=".45" />
      {data.rows.map((row, i) => {
        const [lo, hi] = row.delta_ci95;
        return <g key={row.modality} transform={`translate(0 ${i * 44})`}>
          <text x="8" y="14" fill="currentColor">{row.label} · n={row.n}</text>
          <text x="332" y="14" textAnchor="end" fill="currentColor">{formatDelta(row.delta)}</text>
          <path d={`M ${x(lo)} 26 v8 M ${x(lo)} 30 H ${x(hi)} M ${x(hi)} 26 v8`} stroke="currentColor" fill="none" />
          <circle cx={x(row.delta)} cy="30" r="4" className={lo <= 0 && hi >= 0 ? "fill-slate-500" : "fill-teal-600"} />
        </g>;
      })}
      <g transform={`translate(0 ${bottom})`} fill="currentColor">
        <text x="8" y="14">{formatDelta(min)}</text><text x={x(0)} y="14" textAnchor="middle">0</text><text x="332" y="14" textAnchor="end">{formatDelta(max)}</text>
        <text x="170" y="30" textAnchor="middle">Δ C-index</text>
      </g>
    </svg>
  );
}
