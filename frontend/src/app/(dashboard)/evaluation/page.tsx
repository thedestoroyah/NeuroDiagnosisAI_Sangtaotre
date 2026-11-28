"use client";

import { Suspense, useEffect, useState, type ReactNode } from "react";
import { isAxiosError } from "axios";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { LimitationsBanner } from "@/components/evaluation/LimitationsBanner";
import { StageErrorTable } from "@/components/evaluation/StageErrorTable";
import { CropComparisonTable } from "@/components/evaluation/CropComparisonTable";
import { XaiAgreementTable } from "@/components/evaluation/XaiAgreementTable";
import { ExpertXaiPanel } from "@/components/evaluation/ExpertXaiPanel";
import { DuplicatesPanel } from "@/components/evaluation/DuplicatesPanel";
import { PrognosisAblationTable } from "@/components/evaluation/PrognosisAblationTable";
import { ReconciliationTable } from "@/components/evaluation/ReconciliationTable";
import { EVALUATION_LIMITATIONS, MOCK_EVALUATION_SUMMARY } from "@/components/evaluation/mockSummary";
import type { EvaluationSummary } from "@/components/evaluation/types";
import { useAuth } from "@/contexts/AuthContext";
import { evaluationApi } from "@/lib/evaluationApi";

const resultsDir = "backend/evaluation/results/";
const mriSource = resultsDir + "mri_e2e_summary.json";
const segmentationSource = resultsDir + "segmentation_eval.json";

function Source({ source, mock }: { source: string; mock: boolean }) {
  return <p className="mt-2 break-words text-xs leading-5 text-slate-400">{mock && "Dữ liệu minh họa · "}Nguồn: {source}</p>;
}

function EvidenceCard({ title, source, mock, children }: { title: string; source: string; mock: boolean; children: ReactNode }) {
  return (
    <section aria-label={title} className="min-w-0 rounded-2xl border border-slate-800 bg-slate-900 p-4 sm:p-6">
      <h2 className="text-xl font-semibold text-slate-100">{title}</h2>
      <div className="mt-4 space-y-3 text-sm leading-6 text-slate-300 [&_table]:w-full [&_table]:min-w-[520px] [&_table]:text-left [&_table]:tabular-nums [&_th]:px-3 [&_th]:py-2 [&_td]:px-3 [&_td]:py-2 [&_thead]:bg-slate-800 [&_tr]:align-top [&_tbody_tr]:border-t [&_tbody_tr]:border-slate-800 [&_tbody_th]:font-medium [&_dd]:font-semibold">
        {children}
      </div>
      <Source source={source} mock={mock} />
    </section>
  );
}

function Results({ summary, mock = false }: { summary: EvaluationSummary; mock?: boolean }) {
  return (
    <>
      <LimitationsBanner text={summary.limitations} />
      <div>
        <StageErrorTable data={summary.mri_e2e} />
        <Source source={mriSource} mock={mock} />
      </div>
      <EvidenceCard title="So sánh cách cắt ROI" source={mriSource} mock={mock}>
        <CropComparisonTable data={summary.mri_e2e} />
      </EvidenceCard>
      <EvidenceCard title="XAI so với vùng chú thích" source={mriSource + " · " + segmentationSource} mock={mock}>
        <XaiAgreementTable mri={summary.mri_e2e} segmentation={summary.segmentation} />
      </EvidenceCard>
      <EvidenceCard title="Đánh giá của bác sĩ" source="GET /evaluation/summary · expert_xai (bảng expert_validations)" mock={mock}>
        <ExpertXaiPanel data={summary.expert_xai} />
      </EvidenceCard>
      <EvidenceCard title="Kiểm trùng dữ liệu" source={resultsDir + "duplicates.json · " + segmentationSource} mock={mock}>
        <DuplicatesPanel duplicates={summary.duplicates} segmentation={summary.segmentation} />
      </EvidenceCard>
      <EvidenceCard title="Tiên lượng khi bỏ từng mô thức" source={resultsDir + "prognosis_ablation.json"} mock={mock}>
        <PrognosisAblationTable data={summary.prognosis_ablation} />
      </EvidenceCard>
      <EvidenceCard title="Đối soát số liệu" source={resultsDir + "metric_reconciliation.json · " + mriSource} mock={mock}>
        <ReconciliationTable data={summary.reconciliation} e2e={summary.mri_e2e} />
      </EvidenceCard>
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
      {mock ? <Results summary={MOCK_EVALUATION_SUMMARY} mock /> : <LiveResults />}
    </div>
  );
}

/** Trang đánh giá chọn nguồn dữ liệu theo tham số mock của URL. */
export default function EvaluationPage() {
  return <Suspense fallback={<p role="status">Đang tải trang đánh giá…</p>}><EvaluationContent /></Suspense>;
}
