import { formatPct } from "./format";
import type { DuplicatesReport, SegmentationEval } from "./types";

/** Hiện số ảnh test có bản sao từng byte trong các nguồn train đã kiểm. */
export function DuplicatesPanel({ duplicates, segmentation }: { duplicates: DuplicatesReport | null; segmentation: SegmentationEval | null }) {
  const exact = duplicates?.exact_overlap;
  return (
    <>
      {exact ? <div className="rounded-lg border-l-4 border-teal-400 bg-slate-950/60 p-4">
        <p className="font-semibold text-slate-100">Đối chiếu tệp ảnh bằng SHA-256</p>
        <p className="text-3xl font-semibold tabular-nums text-teal-700 dark:text-teal-300">{exact.n_exact}/{exact.n_query}</p>
        <p>ảnh test trùng từng byte với ít nhất một ảnh train.</p>
        <p className="mt-2 text-sm text-slate-300">Đã kiểm {exact.train_source_sizes.length} nguồn train ({exact.train_source_sizes.map(n => n.toLocaleString("vi-VN")).join(" và ")} ảnh). Nén lại hoặc đổi kích thước có thể làm thay đổi SHA-256.</p>
      </div> : <p>Đối chiếu SHA-256: Chưa có số liệu</p>}
      {segmentation ? <dl className="grid gap-3 rounded-lg bg-slate-950 p-4 sm:grid-cols-2">
        <div><dt>Dice trong ROI trước lọc</dt><dd>{formatPct(segmentation.dice_mean)}</dd></div>
        <div><dt>Dice trong ROI sau lọc theo dHash</dt><dd>{formatPct(segmentation.dice_mean_clean)}</dd></div>
      </dl> : <p>Dice phân đoạn: Chưa có số liệu</p>}
    </>
  );
}
