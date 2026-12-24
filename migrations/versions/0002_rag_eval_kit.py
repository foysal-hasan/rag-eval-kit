"""RAG eval kit: runs, and one row for each question or answer in them."""

from alembic import op

revision = "rag_eval_kit_01"
down_revision = "0001"

TABLES = ("rag_eval_kit_runs", "rag_eval_kit_items")


def upgrade() -> None:
    op.execute("""
    CREATE TABLE rag_eval_kit_runs (
        id uuid PRIMARY KEY DEFAULT uuidv7(),
        org_id uuid NOT NULL REFERENCES organizations ON DELETE CASCADE,
        kind text NOT NULL CHECK (kind IN ('comparison', 'scores')),
        name text NOT NULL,
        settings jsonb NOT NULL,
        upload jsonb,
        status text NOT NULL DEFAULT 'working' CHECK (status IN ('working', 'ready', 'failed')),
        error text,
        items int NOT NULL,
        answers int NOT NULL DEFAULT 0,
        headline text,
        summary jsonb NOT NULL DEFAULT '{}',
        comparison jsonb,
        judge_status text NOT NULL DEFAULT 'none' CHECK (judge_status IN ('none', 'working', 'ready', 'failed')),
        judge_run int NOT NULL DEFAULT 0,
        judge_error text,
        judge_by text,
        created_by text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE INDEX ON rag_eval_kit_runs (org_id, id DESC);
    CREATE TABLE rag_eval_kit_items (
        id uuid PRIMARY KEY DEFAULT uuidv7(),
        org_id uuid NOT NULL REFERENCES organizations ON DELETE CASCADE,
        run_id uuid NOT NULL REFERENCES rag_eval_kit_runs ON DELETE CASCADE,
        weakness float8 NOT NULL,
        data jsonb NOT NULL,
        judge_run int NOT NULL DEFAULT 0,
        judgement jsonb,
        judge_error text
    );
    CREATE INDEX ON rag_eval_kit_items (org_id, run_id, weakness, id);
    CREATE INDEX ON rag_eval_kit_items (run_id);
    """)
    for table in TABLES:
        op.execute(f"""
        ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
        CREATE POLICY own_organization ON {table} TO app
            USING (org_id = nullif(current_setting('app.org_id', true), '')::uuid)
            WITH CHECK (org_id = nullif(current_setting('app.org_id', true), '')::uuid);
        """)


def downgrade() -> None:
    op.execute(f"DROP TABLE {', '.join(reversed(TABLES))}")
