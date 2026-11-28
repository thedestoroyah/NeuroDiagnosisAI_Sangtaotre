import { formatPct } from "./format";
import type { MriE2eSummary, SegmentationEval } from "./types";

/** Ghép các phép đo XAI còn khả dụng, giữ rõ nguồn hộp nhãn hoặc mask. */
export function XaiAgreementTable({ mri, segmentation }: { mri: MriE2eSummary | null; segmentation: SegmentationEval | null }) {
  const rows = [...(mri?.xai_vs_annotation ?? [])];
  if (segmentation) {
    rows.push({ method: "seg_eigen_cam", label: "Seg-Eigen-CAM", reference: "mask nhãn", ...segmentation.seg_eigen_cam });
  }
  return (
    <>
      {rows.length > 0 && <div className="overflow-x-auto">
        <table aria-label="Mức phù hợp XAI với vùng chú thích">
          <thead><tr>
            <th scope="col">Phương pháp</th>
            <th scope="col">Vùng tham chiếu</th>
            <th scope="col">Số mẫu</th>
            <th scope="col">Pointing game</th>
            <th scope="col">Năng lượng trong vùng</th>
          </tr></thead>
          <tbody>{rows.map(row => (
            <tr key={row.method}>
              <th scope="row">{row.label}</th><td>{row.reference}</td><td>{row.n}</td>
              <td>{formatPct(row.pointing_game)}</td><td>{formatPct(row.energy_in_region)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>}
      {rows.length === 0 ? <p>Chưa có số liệu</p> : <>
        {!mri?.xai_vs_annotation.length && <p>ODAM và Finer-CAM: Chưa có số liệu</p>}
        {!segmentation && <p>Seg-Eigen-CAM: Chưa có số liệu</p>}
      </>}
      <p>Vùng tham chiếu là chú thích của bộ dữ liệu công khai, chưa phải nhãn bác sĩ đã xác minh.</p>
    </>
  );
}
