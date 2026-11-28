import { formatPct } from "./format";
import type { MriE2eSummary, StageRow } from "./types";

const labels: Record<StageRow["stage"], string> = {
  detection_miss: "Bỏ sót u",
  detection_false_positive: "Báo u nhầm",
  roi_mislocated: "ROI lệch",
  classification_error: "Lỗi phân loại",
};

/** Vẽ tỷ lệ lỗi và KTC 95% trên cùng thang 0–100% cho từng chặng MRI. */
export function StageFunnel({ data }: { data: MriE2eSummary | null }) {
  if (!data?.stages.length) return <p>Chưa có số liệu</p>;
  const width = 324;
  const axis = data.stages.length * 40 + 5;
  return (
    <svg role="img" aria-label="Tỷ lệ lỗi theo chặng MRI và khoảng tin cậy 95%" viewBox={`0 0 340 ${axis + 20}`} className="mb-4 w-full max-w-xl text-slate-200" fontSize="12">
      {data.stages.map((row, i) => {
        const [lo, hi] = row.ci95.map(value => 8 + width * value);
        return <g key={row.stage} transform={`translate(0 ${i * 40})`}>
          <title>{row.label}</title>
          <text x="8" y="13" fill="currentColor">{labels[row.stage]}</text>
          <text x="332" y="13" textAnchor="end" fill="currentColor">{formatPct(row.rate)} · {row.n_error}/{row.n_in}</text>
          <rect x="8" y="21" width={width} height="8" rx="3" className="fill-slate-800" />
          <rect x="8" y="21" width={width * row.rate} height="8" rx="3" className="fill-teal-600" />
          <path d={`M ${lo} 20 v10 M ${lo} 25 H ${hi} M ${hi} 20 v10`} fill="none" stroke="currentColor" strokeWidth="1.5" />
        </g>;
      })}
      <g transform={`translate(0 ${axis})`} fill="currentColor">
        <text x="8" y="10">0%</text><text x="170" y="10" textAnchor="middle">50%</text><text x="332" y="10" textAnchor="end">100%</text>
      </g>
    </svg>
  );
}
