import { formatPct } from "./format";
import type { DuplicatesReport, SegmentationEval } from "./types";

/** Đối chiếu ảnh gần trùng và Dice của tập phân đoạn trước, sau lọc. */
export function DuplicatesPanel({ duplicates, segmentation }: { duplicates: DuplicatesReport | null; segmentation: SegmentationEval | null }) {
  return (
    <>
      {duplicates?.pairs.length ? <>
        <div className="overflow-x-auto">
          <table aria-label="Cặp tập kiểm trùng">
            <thead><tr>
            <th scope="col">Tập kiểm</th>
            <th scope="col">So với</th>
            <th scope="col">Số ảnh kiểm</th>
            <th scope="col">Gần trùng</th>
            <th scope="col">Tỷ lệ</th>
          </tr></thead>
            <tbody>{duplicates.pairs.map(pair => (
              <tr key={pair.query + "/" + pair.against}>
                <th scope="row">{pair.query}</th><td>{pair.against}</td><td>{pair.n_query}</td><td>{pair.n_with_near_dup}</td>
                <td>{formatPct(pair.n_query ? pair.n_with_near_dup / pair.n_query : null)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p>Phương pháp: {duplicates.method}</p>
      </> : <p>Kiểm trùng: Chưa có số liệu</p>}
      {segmentation ? <dl className="grid gap-3 rounded-lg bg-slate-950 p-4 sm:grid-cols-3">
        <div><dt>Dice tất cả ảnh</dt><dd>{formatPct(segmentation.dice_mean)}</dd></div>
        <div><dt>Dice sau khi loại ảnh trùng</dt><dd>{formatPct(segmentation.dice_mean_clean)}</dd></div>
        <div><dt>Số ảnh gần trùng</dt><dd>{segmentation.n_leaked}</dd></div>
      </dl> : <p>Dice phân đoạn: Chưa có số liệu</p>}
    </>
  );
}
