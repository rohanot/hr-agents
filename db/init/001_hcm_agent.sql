CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS agent_sessions (
  session_id TEXT PRIMARY KEY,
  operation TEXT,
  slots JSONB NOT NULL DEFAULT '{}',
  messages JSONB NOT NULL DEFAULT '[]',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS agent_traces (
  id BIGSERIAL PRIMARY KEY,
  session_id TEXT NOT NULL,
  event TEXT NOT NULL,
  agent TEXT NOT NULL,
  tool_name TEXT,
  payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS human_reviews (
  review_id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  session_id TEXT NOT NULL,
  employee_id TEXT NOT NULL,
  operation TEXT NOT NULL,
  reason TEXT NOT NULL,
  payload JSONB NOT NULL DEFAULT '{}',
  trace JSONB NOT NULL DEFAULT '[]',
  citations JSONB NOT NULL DEFAULT '[]',
  cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0,
  reviewer_notes TEXT NOT NULL DEFAULT '',
  resume_payload JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_documents (
  document_id TEXT PRIMARY KEY,
  filename TEXT NOT NULL,
  namespace TEXT NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}',
  uploaded_by TEXT NOT NULL DEFAULT 'streamlit-demo',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_chunks (
  id BIGSERIAL PRIMARY KEY,
  document_id TEXT,
  namespace TEXT NOT NULL,
  title TEXT NOT NULL,
  source TEXT NOT NULL,
  content TEXT NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}',
  uploaded_by TEXT NOT NULL DEFAULT 'streamlit-demo',
  embedding vector(384),
  search_vector tsvector GENERATED ALWAYS AS (
    to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
  ) STORED,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id BIGSERIAL PRIMARY KEY,
  suite_name TEXT NOT NULL,
  metrics JSONB NOT NULL,
  failures JSONB NOT NULL DEFAULT '[]',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS policy_chunks_embedding_hnsw_idx 
ON policy_chunks 
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS policy_chunks_search_vector_idx
ON policy_chunks
USING GIN (search_vector);

CREATE INDEX IF NOT EXISTS policy_chunks_metadata_idx
ON policy_chunks
USING GIN (metadata);

CREATE INDEX IF NOT EXISTS human_reviews_status_idx
ON human_reviews (status, created_at DESC);
