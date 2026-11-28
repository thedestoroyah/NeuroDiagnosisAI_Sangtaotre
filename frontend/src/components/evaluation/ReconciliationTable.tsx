import { formatPct } from "./format";
import type { MriE2eSummary, ReconciliationRow } from "./types";

const statuses = {
  keep: ["Giữ", "bg-green-100 text-green-900 dark:bg-green-950 dark:text-green-300"],
  retract: ["Rút", "bg-red-100 text-red-900 dark:bg-red-950 dark:text-red-300"],
  warn: ["Cảnh báo", "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-300"],
  new: ["Mới", "bg-teal-100 text-teal-900 dark:bg-teal-950 dark:text-teal-300"],
};

/** Truy nguồn từng chỉ số; lấy dòng đo lại từ kết quả MRI cùng phiên. */
export function ReconciliationTable({ data, e2e }: { data: { rows: ReconciliationRow[] } | null; e2e: MriE2eSummary | null }) {
  if (!data?.rows.length) return <p>Chưa có số liệu</p>;
  return (
    <div className="overflow-x-auto">
      <table aria-label="Đối soát số liệu" className="min-w-[850px]">
        <thead><tr>
            <th scope="col">Chỉ số</th>
            <th scope="col">Giá trị</th>
            <th scope="col">Tập đo</th>
            <th scope="col">Nguồn</th>
            <th scope="col">Trạng thái</th>
          </tr></thead>
        <tbody>{data.rows.map(row => {
          const [label, color] = statuses[row.status_kind];
          const value = row.value.startsWith("xem") && e2e
            ? formatPct(e2e.clean_subset?.accuracy ?? e2e.end_to_end.accuracy) : row.value;
          return <tr key={row.metric + "/" + row.value}>
            <th scope="row">{row.metric}</th><td>{value}</td><td>{row.population}</td>
            <td className="break-words [overflow-wrap:anywhere]">{row.source}</td>
            <td><span className={"inline-block rounded px-2 py-0.5 text-xs font-semibold " + color}>{label}</span>
              <div className="mt-1">{row.status}</div>
            </td>
          </tr>;
        })}</tbody>
      </table>
    </div>
  );
}
