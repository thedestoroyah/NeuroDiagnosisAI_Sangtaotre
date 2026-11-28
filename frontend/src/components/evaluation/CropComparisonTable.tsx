import { formatCi, formatPct } from "./format";
import type { MriE2eSummary } from "./types";

/** So sánh độ chính xác theo cách lấy ROI và mẫu số của từng phép đo. */
export function CropComparisonTable({ data }: { data: MriE2eSummary | null }) {
  if (!data?.classification_by_crop.length) return <p>Chưa có số liệu</p>;
  return (
    <>
      <div className="overflow-x-auto">
        <table aria-label="So sánh cách cắt ROI">
          <thead><tr>
            <th scope="col">Cách cắt ROI</th>
            <th scope="col">Số mẫu</th>
            <th scope="col">Đúng</th>
            <th scope="col">Accuracy</th>
            <th scope="col">KTC 95%</th>
          </tr></thead>
          <tbody>{data.classification_by_crop.map(row => (
            <tr key={row.crop}>
              <th scope="row">{row.label}</th><td>{row.n}</td><td>{row.n_correct}</td>
              <td>{formatPct(row.accuracy)}</td><td className="whitespace-nowrap">{formatCi(row.ci95)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p>Mô hình được huấn luyện trên ROI cắt theo hộp nhãn nới 15%; app hiện cắt theo hộp YOLO không nới.</p>
    </>
  );
}
