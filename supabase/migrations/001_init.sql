CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE guideline_chunks (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  source          TEXT NOT NULL,
  section         TEXT,
  page            INT,
  content         TEXT NOT NULL,
  embedding       vector(768),
  priority_weight FLOAT DEFAULT 1.0,
  guideline_type  TEXT,
  created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX ON guideline_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE TABLE query_log (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  query_type  TEXT,
  input_hash  TEXT,
  response    JSONB,
  citations   JSONB,
  created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION match_chunks(
  query_embedding        vector(768),
  match_threshold        float  DEFAULT 0.55,
  match_count            int    DEFAULT 5,
  filter_guideline_type  text   DEFAULT NULL
)
RETURNS TABLE (
  id              uuid,
  source          text,
  section         text,
  page            int,
  content         text,
  guideline_type  text,
  priority_weight float,
  similarity      float
)
LANGUAGE sql STABLE AS $$
  SELECT
    gc.id, gc.source, gc.section, gc.page, gc.content,
    gc.guideline_type, gc.priority_weight,
    s.sim AS similarity
  FROM guideline_chunks gc,
       LATERAL (SELECT 1 - (gc.embedding <=> query_embedding) AS sim) s
  WHERE s.sim > match_threshold
    AND (filter_guideline_type IS NULL OR gc.guideline_type = filter_guideline_type)
  ORDER BY s.sim * gc.priority_weight DESC
  LIMIT match_count;
$$;
