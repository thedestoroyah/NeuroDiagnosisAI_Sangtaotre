import { formatDelta } from "./format";
import type { PrognosisAblation } from "./types";

const cIndex = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 4, maximumFractionDigits: 4 });

/** So sánh C-index ghép cặp trên những ca có mô thức đang xét. */
export function PrognosisAblationTable({ data }: { data: PrognosisAblation | null }) {
  if (!data?.rows.length) return <p>Chưa có số liệu</p>;
  return (
    <>
      <div className="overflow-x-auto">
        <table aria-label="Ảnh hưởng khi bỏ mô thức">
          <thead><tr>
            <th scope="col">Mô thức bỏ đi</th>
            <th scope="col">Số ca có mô thức</th>
            <th scope="col">C-index đủ</th>
            <th scope="col">C-index khi bỏ</th>
            <th scope="col">Δ</th>
            <th scope="col">KTC 95% của Δ</th>
          </tr></thead>
          <tbody>{data.rows.map(row => (
            <tr key={row.modality}>
              <th scope="row">{row.label}</th><td>{row.n}</td>
              <td>{cIndex.format(row.c_full)}</td><td>{cIndex.format(row.c_drop)}</td>
              <td className={row.delta < 0 ? "text-teal-700 dark:text-teal-300" : "text-slate-400"}>{formatDelta(row.delta)}</td>
              <td className="whitespace-nowrap">[{formatDelta(row.delta_ci95[0])}; {formatDelta(row.delta_ci95[1])}]</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p>{data.protocol}</p>
      <p>Chỉ số xếp hạng nguy cơ (C-index), không phải xác suất sống còn.</p>
    </>
  );
}
