export type Ci = [number, number];
export interface StageRow {
  stage: "detection_miss" | "detection_false_positive" | "roi_mislocated" | "classification_error";
  label: string;
  n_in: number;
  n_error: number;
  rate: number;
  ci95: Ci;
}

export interface CropRow {
  crop: "gt_box_margin15" | "yolo_box_raw" | "yolo_box_margin15";
  label: string;
  n: number;
  n_correct: number;
  accuracy: number;
  ci95: Ci;
}

export interface ClassRow {
  label: string;
  n: number;
  n_detected: number;
  n_roi_ok: number;
  n_e2e_correct: number;
}

export interface XaiRow {
  method: string;
  label: string;
  reference: string;
  n: number;
  pointing_game: number;
  energy_in_region: number;
}

export interface CleanSubset {
  n_excluded: number;
  reason: string;
  n_tumor: number;
  n_correct: number;
  accuracy: number;
  ci95: Ci;
}

export interface MriE2eSummary {
  schema_version: number;
  generated_at: string;
  dataset: { name: string; split: string; n_images: number; n_tumor: number; n_normal: number };
  settings: Record<string, string | number>;
  stages: StageRow[];
  end_to_end: { n_tumor: number; n_correct: number; accuracy: number; ci95: Ci; n_correct_any_roi: number; n_normal: number; n_normal_to_review: number };
  classification_by_crop: CropRow[];
  per_class: ClassRow[];
  xai_vs_annotation: XaiRow[];
  clean_subset: CleanSubset | null;
}

export interface DuplicatePair {
  query: string;
  against: string;
  n_query: number;
  n_with_near_dup: number;
}

export interface DuplicatesReport {
  exact_overlap?: { n_query: number; n_exact: number; train_source_sizes: number[] };
  schema_version: number;
  generated_at: string;
  method: string;
  pairs: DuplicatePair[];
  flagged: Record<string, string[]>;
}

export interface SegmentationEval {
  schema_version: number;
  generated_at: string;
  dataset: { name: string; split: string; n_images: number };
  input: string;
  n_detected: number;
  dice_mean: number;
  iou_mean: number;
  n_leaked: number;
  dice_mean_clean: number | null;
  iou_mean_clean: number | null;
  seg_eigen_cam: { n: number; pointing_game: number; energy_in_region: number };
}

export interface AblationRow {
  modality: "mri" | "wsi" | "rna" | "clinical";
  label: string;
  n: number;
  c_full: number;
  c_drop: number;
  delta: number;
  delta_ci95: Ci;
}

export interface PrognosisAblation {
  schema_version: number;
  generated_at: string;
  protocol: string;
  n_patients: number;
  seeds: number[];
  c_index_full_all: number;
  rows: AblationRow[];
}

export interface ReconciliationRow {
  metric: string;
  value: string;
  population: string;
  source: string;
  status: string;
  status_kind: "keep" | "retract" | "warn" | "new";
}

export interface ExpertXaiMethod {
  heatmap_method: string;
  n: number;
  mean_rating: number;
  share_ge4: number;
}

export interface ExpertXaiStats {
  total: number;
  by_method: ExpertXaiMethod[];
}

export interface EvaluationSummary {
  mri_e2e: MriE2eSummary | null;
  segmentation: SegmentationEval | null;
  duplicates: DuplicatesReport | null;
  prognosis_ablation: PrognosisAblation | null;
  reconciliation: { schema_version: number; rows: ReconciliationRow[] } | null;
  expert_xai: ExpertXaiStats;
  limitations: string;
}
