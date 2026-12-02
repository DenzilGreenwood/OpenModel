-- OpenModel v1.0 Append-Only Evidence Ledger Schema for Supabase Postgres
-- Stores ONLY hashes, policy matrices, compliance checks, and eval metrics.
-- Never stores restricted model weights, optimizer moments, or raw training text.

CREATE TABLE IF NOT EXISTS public.openmodel_runs (
    run_id text PRIMARY KEY,
    prev_bundle_sha256 text NOT NULL,
    bundle_sha256 text NOT NULL UNIQUE,
    preset text NOT NULL,
    device text NOT NULL,
    dtype text NOT NULL,
    hardware jsonb NOT NULL,
    model_config jsonb NOT NULL,
    policy jsonb NOT NULL,
    parameter_counts jsonb NOT NULL,
    tokenizer_sha256 text,
    weight_file_sha256 jsonb NOT NULL,
    compliance jsonb NOT NULL,
    benchmark jsonb,
    graph_audit_summary jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.openmodel_phase_audits (
    id bigserial PRIMARY KEY,
    run_id text NOT NULL REFERENCES public.openmodel_runs(run_id) ON DELETE RESTRICT,
    stage_domain text NOT NULL,
    public_digest_before text NOT NULL,
    public_digest_after text NOT NULL,
    public_unchanged boolean NOT NULL,
    frozen_all_unchanged boolean NOT NULL,
    digests_before jsonb NOT NULL,
    digests_after jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.openmodel_eval_metrics (
    id bigserial PRIMARY KEY,
    run_id text NOT NULL REFERENCES public.openmodel_runs(run_id) ON DELETE RESTRICT,
    eval_key text NOT NULL,
    domain text NOT NULL,
    active_experts text[] NOT NULL DEFAULT '{}',
    tokens integer NOT NULL,
    val_loss double precision NOT NULL,
    val_ppl double precision NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Enforce strict append-only immutability at the database engine level
CREATE OR REPLACE FUNCTION public.openmodel_reject_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'OpenModel evidence ledger tables are append-only (% is forbidden on %)', TG_OP, TG_TABLE_NAME;
END;
$$;

DROP TRIGGER IF EXISTS trg_openmodel_runs_immutable ON public.openmodel_runs;
CREATE TRIGGER trg_openmodel_runs_immutable
    BEFORE UPDATE OR DELETE ON public.openmodel_runs
    FOR EACH ROW EXECUTE FUNCTION public.openmodel_reject_mutation();

DROP TRIGGER IF EXISTS trg_openmodel_phase_audits_immutable ON public.openmodel_phase_audits;
CREATE TRIGGER trg_openmodel_phase_audits_immutable
    BEFORE UPDATE OR DELETE ON public.openmodel_phase_audits
    FOR EACH ROW EXECUTE FUNCTION public.openmodel_reject_mutation();

DROP TRIGGER IF EXISTS trg_openmodel_eval_metrics_immutable ON public.openmodel_eval_metrics;
CREATE TRIGGER trg_openmodel_eval_metrics_immutable
    BEFORE UPDATE OR DELETE ON public.openmodel_eval_metrics
    FOR EACH ROW EXECUTE FUNCTION public.openmodel_reject_mutation();

-- Row-Level Security: read-only for authenticated/anon viewers; inserts via service_role
ALTER TABLE public.openmodel_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.openmodel_phase_audits ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.openmodel_eval_metrics ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Allow public read runs" ON public.openmodel_runs;
CREATE POLICY "Allow public read runs" ON public.openmodel_runs
    FOR SELECT USING (true);

DROP POLICY IF EXISTS "Allow public read phase audits" ON public.openmodel_phase_audits;
CREATE POLICY "Allow public read phase audits" ON public.openmodel_phase_audits
    FOR SELECT USING (true);

DROP POLICY IF EXISTS "Allow public read eval metrics" ON public.openmodel_eval_metrics;
CREATE POLICY "Allow public read eval metrics" ON public.openmodel_eval_metrics
    FOR SELECT USING (true);
