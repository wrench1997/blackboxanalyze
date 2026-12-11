export type TaskType = "audit_reasoning" | "patch_synthesis" | "payload_mutation" | "agent_trajectory";
export type Preference = "A_BETTER" | "B_BETTER" | "TIE_BOTH_GOOD" | "BOTH_BAD";

export interface PlatformMeta {
  platform: string;
  database: { backend: string; dialect: string; driver: string };
  task_types: Record<string, { label: string; desc: string }>;
  invariants: { id: string; name: string }[];
  reward_dimensions: { key: string; label: string; desc: string }[];
  export_formats: string[];
}

export interface RLHFTask {
  task_id: string;
  task_type: TaskType;
  title: string;
  rule_id: string;
  language: string;
  source_origin: string;
  split: string;
  group_key: string;
  messages: { role: string; content: string }[];
  prompt: string;
  context_code: string;
  cpg_evidence: Record<string, unknown>;
  response_a: string;
  response_b: string;
  model_a: string;
  model_b: string;
  status: "pending" | "annotated";
  priority: number;
  created_at: string;
  updated_at: string;
}

export interface RLHFAnnotation {
  annotation_id: string;
  task_id: string;
  annotator: string;
  mode: string;
  preference: Preference;
  margin: number;
  chosen_text: string;
  rejected_text: string;
  gold_override: string;
  reward_a: number;
  reward_b: number;
  dimensions: Record<string, Record<string, number>>;
  verified_rule_id: string;
  critique: string;
  hallucination_flag: boolean;
  record_sha256: string;
  created_at: string;
}

export interface VerifierResult {
  passed: boolean;
  score: number;
  checks: { name: string; passed: boolean; detail: string }[];
  warnings: string[];
  estimated_tokens: number;
}

export interface PlatformStats {
  total_tasks: number;
  annotated_tasks: number;
  pending_tasks: number;
  total_annotations: number;
  completion_rate: number;
  by_task_type: { task_type: string; total: number; annotated: number }[];
  by_rule_id: { rule_id: string; count: number }[];
  preference_distribution: Record<string, number>;
  avg_reward_a: number;
  avg_reward_b: number;
  hallucination_reports: number;
  model_leaderboard: Record<string, { wins: number; losses: number; ties: number }>;
}

export interface QAReport {
  total_pairs: number;
  avg_prompt_tokens: number;
  avg_chosen_tokens: number;
  avg_rejected_tokens: number;
  length_bias_ratio: number;
  length_bias_warning: boolean;
  over_max_seq_len_count: number;
  max_seq_len: number;
  hallucination_count: number;
  split_counts: Record<string, number>;
}

export interface IAAReport {
  multi_annotated_tasks: number;
  raw_agreement: number | null;
  cohens_kappa: number | null;
  disagreements: {
    task_id: string;
    annotators: { annotator: string; preference: string; rule_id: string }[];
  }[];
}

export interface DatasetSnapshot {
  snapshot_id: string;
  name: string;
  format: string;
  split: string;
  record_count: number;
  dataset_sha256: string;
  qa_summary: Record<string, unknown>;
  created_at: string;
}
