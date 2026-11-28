import { formatCi, formatPct } from "./format";
import { StageFunnel } from "./StageFunnel";
import type { MriE2eSummary } from "./types";

const tableStyle = "w-full text-right text-sm tabular-nums text-slate-200 [&_th]:px-4 [&_th]:py-3 [&_td]:px-4 [&_td]:py-3 [&_thead]:bg-slate-800 [&_thead]:text-slate-300 [&_tbody_tr]:border-t [&_tbody_tr]:border-slate-800";
const sectionStyle = "rounded-2xl border border-slate-800 bg-slate-900 p-4 sm:p-6";

/** Hiển thị kết quả toàn chuỗi và mẫu số riêng của mỗi chặng, mỗi loại u. */
export function StageErrorTable({ data }: { data: MriE2eSummary | null }) {
  const clean = data?.clean_subset;
  const flaggedTotal = data && clean ? data.end_to_end.n_tumor - clean.n_tumor : 0;
  const flaggedCorrect = data && clean ? data.end_to_end.n_correct - clean.n_correct : 0;
  return (
    <section className={sectionStyle} aria-labelledby="evaluation-e2e">
      <h2 id="evaluation-e2e" className="text-xl font-semibold text-slate-100">Kết quả end-to-end</h2>
      {data === null ? <p className="mt-3 text-slate-300">Chưa có số liệu</p> : (
        <>
          <div className="mt-4 rounded-xl border-l-4 border-teal-400 bg-slate-950/60 p-4">
            {clean ? <>
              <p className="text-sm text-slate-300">Số chính thức (tập loại {clean.n_excluded} ảnh gần trùng ảnh huấn luyện)</p>
              <p className="my-1 text-4xl font-semibold tabular-nums text-teal-700 dark:text-teal-300">{formatPct(clean.accuracy)}</p>
              <p className="text-sm text-slate-200">{clean.n_correct}/{clean.n_tumor} ảnh có u được định vị và phân loại đúng · KTC {formatCi(clean.ci95)}</p>
            </> : <p className="text-sm text-slate-300">Số chính thức trên tập không bị cờ: Chưa có số liệu</p>}
          </div>
          <p className="mt-3 text-sm text-slate-300">Tham chiếu trên cả {data.dataset.n_images} ảnh: {data.end_to_end.n_correct}/{data.end_to_end.n_tumor} ảnh có u đạt đầu-cuối ({formatPct(data.end_to_end.accuracy)} · KTC {formatCi(data.end_to_end.ci95)}).</p>
          {clean && flaggedTotal > 0 && <p className="mt-2 text-sm text-slate-300">Trong nhóm bị cờ: {flaggedCorrect}/{flaggedTotal} ảnh có u đạt đầu-cuối ({formatPct(flaggedCorrect / flaggedTotal)}). {flaggedCorrect / flaggedTotal <= clean.accuracy && "Ca bị cờ trùng không đạt cao hơn ca không cờ nên chưa thấy dấu hiệu rò rỉ làm tăng số. Hai nhóm có cơ cấu lớp khác nhau."}</p>}
          <p className="mt-3 text-sm text-slate-300">{data.end_to_end.n_normal_to_review}/{data.end_to_end.n_normal} ảnh không u được chuyển bác sĩ xác nhận (thẻ vàng).</p>

          <h3 id="evaluation-stages" className="mb-3 mt-6 font-semibold text-slate-100">Lỗi theo chặng</h3>
          <StageFunnel data={data} />
          <div className="overflow-x-auto rounded-lg border border-slate-800">
            <table aria-labelledby="evaluation-stages" className={tableStyle + " min-w-[580px]"}>
              <thead><tr>
                <th scope="col" className="text-left">Chặng</th><th scope="col">Vào</th>
                <th scope="col">Lỗi</th><th scope="col">Tỷ lệ</th><th scope="col">KTC 95%</th>
              </tr></thead>
              <tbody>{data.stages.map(row => (
                <tr key={row.stage}>
                  <th scope="row" className="text-left font-normal">{row.label}</th>
                  <td>{row.n_in}</td><td>{row.n_error}</td><td>{formatPct(row.rate)}</td>
                  <td className="whitespace-nowrap">{formatCi(row.ci95)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>

          {data.dataset.name.toUpperCase().includes("BRISC") && <p className="mt-3 text-sm text-slate-300">Hộp nhãn BRISC bao toàn bộ mặt nạ tổn thương. Do hộp được suy từ mặt nạ, “ROI lệch” có thể phản ánh cách định nghĩa hộp nhãn và chưa đủ để quy lỗi cho YOLO.</p>}

          <h3 id="evaluation-classes" className="mb-3 mt-6 font-semibold text-slate-100">Kết quả theo loại u</h3>
          <div className="overflow-x-auto rounded-lg border border-slate-800">
            <table aria-labelledby="evaluation-classes" className={tableStyle + " min-w-[520px]"}>
              <thead><tr>
                <th scope="col" className="text-left">Loại u</th><th scope="col">Số ảnh</th>
                <th scope="col">Phát hiện</th><th scope="col">ROI đúng</th><th scope="col">Đúng đầu-cuối</th>
              </tr></thead>
              <tbody>{data.per_class.map(row => (
                <tr key={row.label}>
                  <th scope="row" className="text-left font-normal capitalize">{row.label}</th>
                  <td>{row.n}</td><td>{row.n_detected}</td><td>{row.n_roi_ok}</td><td>{row.n_e2e_correct}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
