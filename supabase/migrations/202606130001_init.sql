-- 1. Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Guideline chunks table
CREATE TABLE guideline_chunks (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  source          TEXT NOT NULL,
  section         TEXT,
  page            INT,
  content         TEXT NOT NULL,
  embedding       vector(1536),
  priority_weight FLOAT DEFAULT 1.0,
  guideline_type  TEXT,
  created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX ON guideline_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 3. Query log table
CREATE TABLE query_log (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  query_type  TEXT,
  input_hash  TEXT,
  response    JSONB,
  citations   JSONB,
  created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Vector search RPC function
CREATE OR REPLACE FUNCTION match_chunks(
  query_embedding vector(1536),
  match_threshold float DEFAULT 0.72,
  match_count     int   DEFAULT 3
)
RETURNS TABLE (
  id              uuid,
  source          text,
  section         text,
  page            int,
  content         text,
  priority_weight float,
  similarity      float
)
LANGUAGE sql STABLE AS $$
  SELECT
    id, source, section, page, content, priority_weight,
    1 - (embedding <=> query_embedding) AS similarity
  FROM guideline_chunks
  WHERE 1 - (embedding <=> query_embedding) > match_threshold
  ORDER BY (1 - (embedding <=> query_embedding)) * priority_weight DESC
  LIMIT match_count;
$$;