import { formatPct } from "./format";
import type { ExpertXaiStats } from "./types";

const methodLabels: Record<string, string> = { odam: "ODAM", seg_eigen_cam: "Seg-Eigen-CAM", finer_cam: "Finer-CAM" };

/** Hiển thị số lượt và điểm bác sĩ theo phương pháp đã ghi nhận. */
export function ExpertXaiPanel({ data }: { data: ExpertXaiStats }) {
  return (
    <>
      <p>Tổng số lượt đánh giá: <strong>{data.total}</strong></p>
      {data.total === 0 ? <p>Chưa có đánh giá của bác sĩ. Bác sĩ chấm trên thẻ kết quả MRI.</p> :
        <div className="overflow-x-auto">
          <table aria-label="Điểm bác sĩ theo phương pháp">
            <thead><tr>
            <th scope="col">Phương pháp</th>
            <th scope="col">Số lượt</th>
            <th scope="col">Điểm TB (1–5)</th>
            <th scope="col">Tỷ lệ ≥ 4 sao</th>
          </tr></thead>
            <tbody>{data.by_method.map(row => (
              <tr key={row.heatmap_method}>
                <th scope="row">{methodLabels[row.heatmap_method] ?? row.heatmap_method}</th><td>{row.n}</td>
                <td>{row.mean_rating.toLocaleString("vi-VN", { maximumFractionDigits: 2 })}</td><td>{formatPct(row.share_ge4)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>}
    </>
  );
}
