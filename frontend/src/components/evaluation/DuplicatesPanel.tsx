import { formatPct } from "./format";
import type { DuplicatesReport, SegmentationEval } from "./types";

// Tên tập hiển thị cho người đọc; mã gốc trong duplicates.json giữ nguyên làm khóa.
const SET_LABELS: Record<string, string> = {
  det_test: "Test phát hiện (BRISC424)",
  seg_test: "Test phân đoạn (BRISC424)",
  det_train: "Train phát hiện (Roboflow)",
  seg_train: "Train phân đoạn (Roboflow)",
};

const setLabel = (key: string) => SET_LABELS[key] ?? key;

/**
 * Đối chiếu ảnh gần trùng (dHash), tệp trùng từng byte (SHA-256) và Dice của tập phân đoạn trước, sau lọc.
 * Bảng dHash đứng trước thẻ SHA-256: SHA-256 chỉ bắt tệp giống từng byte nên luôn cho số thấp hơn nhiều,
 * đứng một mình sẽ khiến người đọc hiểu nhầm là dữ liệu không trùng.
 */
export function DuplicatesPanel({ duplicates, segmentation }: { duplicates: DuplicatesReport | null; segmentation: SegmentationEval | null }) {
  const exact = duplicates?.exact_overlap;
  const nFlagged = duplicates?.flagged?.det_test?.length;
  return (
    <>
      {duplicates?.pairs.length ? <>
        <div className="overflow-x-auto">
          <table aria-label="Cặp tập kiểm trùng">
            <thead><tr>
              <th scope="col">Tập kiểm</th>
              <th scope="col">So với</th>
              <th scope="col">Số ảnh kiểm</th>
              <th scope="col">Gần trùng (dHash)</th>
              <th scope="col">Tỷ lệ</th>
            </tr></thead>
            <tbody>{duplicates.pairs.map(pair => (
              <tr key={pair.query + "/" + pair.against}>
                <th scope="row">{setLabel(pair.query)}</th><td>{setLabel(pair.against)}</td><td>{pair.n_query}</td><td>{pair.n_with_near_dup}</td>
                <td>{formatPct(pair.n_query ? pair.n_with_near_dup / pair.n_query : null)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p>Phương pháp: {duplicates.method}. Ngưỡng này rộng nên có thể gắn cờ cả ảnh khác nhau nhưng giống về giải phẫu.</p>
        {nFlagged !== undefined && <p>Hai tập kiểm là cùng 424 ảnh nên không cộng các dòng: <strong>{nFlagged}</strong> ảnh bị cờ ở ít nhất một nguồn train.</p>}
      </> : <p>Kiểm trùng: Chưa có số liệu</p>}
      {exact ? <div className="rounded-lg border-l-4 border-teal-400 bg-slate-950/60 p-4">
        <p className="font-semibold text-slate-100">Đối chiếu tệp ảnh bằng SHA-256 (chặt hơn dHash)</p>
        <p className="text-3xl font-semibold tabular-nums text-teal-700 dark:text-teal-300">{exact.n_exact}/{exact.n_query}</p>
        <p>ảnh test trùng từng byte với ít nhất một ảnh train.</p>
        <p className="mt-2 text-sm text-slate-300">Đã kiểm {exact.train_source_sizes.length} nguồn train ({exact.train_source_sizes.map(n => n.toLocaleString("vi-VN")).join(" và ")} ảnh). SHA-256 chỉ bắt tệp giống từng byte, không bắt ảnh đã nén lại hoặc đổi kích thước, nên không thay thế bảng dHash ở trên.</p>
      </div> : <p>Đối chiếu SHA-256: Chưa có số liệu</p>}
      {segmentation ? <dl className="grid gap-3 rounded-lg bg-slate-950 p-4 sm:grid-cols-3">
        <div><dt>Dice trong ROI trước lọc</dt><dd>{formatPct(segmentation.dice_mean)}</dd></div>
        <div><dt>Dice trong ROI sau lọc theo dHash</dt><dd>{formatPct(segmentation.dice_mean_clean)}</dd></div>
        <div><dt>Ảnh đã phát hiện bị cờ so với train phân đoạn</dt><dd>{segmentation.n_leaked}</dd></div>
      </dl> : <p>Dice phân đoạn: Chưa có số liệu</p>}
    </>
  );
}
