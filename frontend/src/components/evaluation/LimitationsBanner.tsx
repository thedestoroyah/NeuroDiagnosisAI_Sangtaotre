import { ShieldAlert } from "lucide-react";

/** Hiển thị giới hạn của kết quả đánh giá trước các bảng số liệu. */
export function LimitationsBanner({ text }: { text: string }) {
  return (
    <aside aria-label="Giới hạn sử dụng" className="flex gap-3 rounded-xl border border-amber-500/40 bg-amber-50 p-4 text-amber-950 dark:bg-amber-950/50 dark:text-amber-100">
      <ShieldAlert className="mt-0.5 size-5 shrink-0" aria-hidden="true" />
      <p className="text-sm leading-6">{text}</p>
    </aside>
  );
}
