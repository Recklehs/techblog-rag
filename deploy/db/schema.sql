-- techblog-rag 스키마 (D-010). 컨테이너 첫 시작 때 docker-entrypoint-initdb.d 로 한 번 실행된다.
-- 다시 실행해도 안전하다(IF NOT EXISTS). load.py 도 시작할 때 이 파일을 다시 적용한다.
CREATE EXTENSION IF NOT EXISTS vector;

-- DB 에 무엇이 들어 있는지: 말뭉치 부분별로 한 줄. load.py 는 파일 sha256 이 같으면 다시 넣지 않는다(멱등).
CREATE TABLE IF NOT EXISTS db_manifest (
    part           text PRIMARY KEY,             -- 'v1' (posts.jsonl 8,592개), 'addon-2026-11-29' (D-012)
    corpus_version text NOT NULL,                -- 'v1', 또는 둘 다 있으면 'v2'
    chunk_config   text NOT NULL,                -- 's256o0_nohdr' (D-008)
    model          text NOT NULL,                -- 'Qwen/Qwen3-Embedding-8B', 앞 1024차원 MRL + 재정규화
    posts_file     text NOT NULL, posts_sha256  text NOT NULL,
    chunks_file    text NOT NULL, chunks_sha256 text NOT NULL,
    emb_file       text NOT NULL, emb_sha256    text NOT NULL,
    full_file      text, full_sha256 text,
    n_posts        int  NOT NULL, n_chunks int NOT NULL,
    loaded_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS posts (
    post_id    text PRIMARY KEY,
    part       text NOT NULL,                    -- db_manifest.part
    company    text NOT NULL,
    lang       text NOT NULL,
    url        text NOT NULL,
    title      text NOT NULL,
    published  date,
    tags       text[] NOT NULL DEFAULT '{}',
    text       text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    text PRIMARY KEY,
    post_id     text NOT NULL REFERENCES posts(post_id) ON DELETE CASCADE,
    part        text NOT NULL,                   -- posts.part 복사 (말뭉치 부분별 필터·평가용)
    company     text NOT NULL,                   -- 필터용으로 posts 에서 복사(조인 없이 WHERE)
    lang        text NOT NULL,
    published   date,
    chunk_index int  NOT NULL,
    text        text NOT NULL,
    embedding   halfvec(1024) NOT NULL           -- halfvec: 벤치에서 recall 0.990, 크기 절반
);

-- 4096차원 원본 벡터: 별도 테이블, 색인 없음.
-- 이유: (1) 검색 경로(chunks)를 작게 유지한다. 4096차원은 행마다 8KB 라 같은 테이블에 두면 TOAST·캐시를 차지한다.
--       (2) 원본 배열이 이미 fp16 이라 halfvec(4096) 로 손실 없이 담긴다.
--       (3) HNSW 는 halfvec 4,000차원까지라 어차피 색인할 수 없다.
--       (4) 다른 차원(MRL 2048 등) 실험이나 다시 만들 때만 쓰므로, 필요 없으면 테이블째 지우면 된다.
CREATE TABLE IF NOT EXISTS chunk_embedding_full (
    chunk_id  text PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding halfvec(4096) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_company ON chunks (company);
CREATE INDEX IF NOT EXISTS chunks_lang ON chunks (lang);
CREATE INDEX IF NOT EXISTS chunks_published ON chunks (published);
CREATE INDEX IF NOT EXISTS chunks_post_id ON chunks (post_id);
CREATE INDEX IF NOT EXISTS chunks_part ON chunks (part);
