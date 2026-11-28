"use client";

import { Suspense, useEffect, useState } from "react";
import { isAxiosError } from "axios";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { LimitationsBanner } from "@/components/evaluation/LimitationsBanner";
import { StageErrorTable } from "@/components/evaluation/StageErrorTable";
import { EVALUATION_LIMITATIONS, MOCK_EVALUATION_SUMMARY } from "@/components/evaluation/mockSummary";
import type { EvaluationSummary } from "@/components/evaluation/types";
import { useAuth } from "@/contexts/AuthContext";
import { evaluationApi } from "@/lib/evaluationApi";

function Results({ summary }: { summary: EvaluationSummary }) {
  return (
    <>
      <LimitationsBanner text={summary.limitations} />
      <StageErrorTable data={summary.mri_e2e} />
    </>
  );
}

type LoadState =
  | { status: "loading" }
  | { status: "error"; httpStatus?: number }
  | { status: "ready"; summary: EvaluationSummary };

function LiveResults() {
  const { logout } = useAuth();
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<LoadState>({ status: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    evaluationApi.getSummary(controller.signal).then(summary => {
      if (!controller.signal.aborted) setState({ status: "ready", summary });
    }).catch(error => {
      if (!controller.signal.aborted) {
        setState({ status: "error", httpStatus: isAxiosError(error) ? error.response?.status : undefined });
      }
    });
    return () => controller.abort();
  }, [attempt]);

  if (state.status === "ready") return <Results summary={state.summary} />;
  return (
    <>
      <LimitationsBanner text={EVALUATION_LIMITATIONS} />
      {state.status === "loading" ? <p role="status">Đang tải kết quả đánh giá…</p> : (
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
          <p role="alert">{state.httpStatus === 401 ? "Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại."
            : state.httpStatus === 404 ? "Chưa có kết quả đánh giá từ máy chủ. Bạn có thể mở bảng minh họa."
            : "Không tải được kết quả đánh giá. Vui lòng thử lại."}</p>
          <div className="mt-3 flex flex-wrap items-center gap-3">
            {state.httpStatus === 401
              ? <button type="button" className="rounded-lg bg-teal-700 px-4 py-2 font-medium text-white hover:bg-teal-600" onClick={logout}>Đăng nhập lại</button>
              : <Link href="/evaluation?mock=1" className="rounded-lg bg-teal-700 px-4 py-2 font-medium text-white hover:bg-teal-600">Xem dữ liệu minh họa</Link>}
            <button type="button" className="rounded-lg border border-slate-700 px-4 py-2 hover:bg-slate-800"
              onClick={() => { setState({ status: "loading" }); setAttempt(value => value + 1); }}>
              Thử lại
            </button>
          </div>
        </div>
      )}
    </>
  );
}

function EvaluationContent() {
  const mock = useSearchParams().get("mock") === "1";
  return (
    <div className="mx-auto w-full min-w-0 max-w-5xl space-y-5 text-slate-200">
      <header className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-bold text-slate-100">Đánh giá lâm sàng</h1>
        {mock && <span className="rounded-full border border-teal-700 bg-teal-950 px-3 py-1 text-sm text-teal-200">Dữ liệu minh họa</span>}
      </header>
      {mock ? <Results summary={MOCK_EVALUATION_SUMMARY} /> : <LiveResults />}
    </div>
  );
}

/** Trang đánh giá chọn nguồn dữ liệu theo tham số mock của URL. */
export default function EvaluationPage() {
  return <Suspense fallback={<p role="status">Đang tải trang đánh giá…</p>}><EvaluationContent /></Suspense>;
}
