"""말뭉치를 `dev` 의 PostgreSQL + pgvector 에 넣는다 (D-010). Mac 에서 실행, SSH 터널로 COPY.
  python deploy/db/load.py              # v1 + addon (있으면) 넣기
  python deploy/db/load.py --parts v1   # 한 부분만
멱등: db_manifest 에 같은 sha256 의 기록이 있으면 건너뛴다. 파일이 바뀌었으면 그 부분만 지우고 다시 넣는다(한 트랜잭션).
비밀번호: 서버의 deploy/db/.env 를 ssh 로 읽어 메모리에서만 쓴다(출력·저장 안 함).
"""
import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HOST, REMOTE_DIR, LOCAL_PORT = "dev", "~/techblog-rag/deploy/db", 15432
PARTS = {
    "v1": {"posts": "posts.jsonl", "chunks": "chunks_s256o0_nohdr.parquet",
           "emb": "emb_qwen8b_s256o0_nohdr_nanfix.npy", "full": "emb_full/qwen8b_s256o0_nohdr_nanfix_4096.npy"},
    "addon-2026-11-29": {"posts": "posts_addon_merged.jsonl", "chunks": "chunks_s256o0_nohdr_addon.parquet",
                         "emb": "emb_qwen8b_s256o0_nohdr_addon.npy", "full": "emb_full/qwen8b_s256o0_nohdr_addon_4096.npy"},
}
CHUNK_CONFIG, MODEL = "s256o0_nohdr", "Qwen/Qwen3-Embedding-8B (MRL 1024, renormalized)"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_env():
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, f"cat {REMOTE_DIR}/.env"], capture_output=True, text=True, check=True).stdout
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l and not l.startswith("#"))


class Tunnel:
    def __enter__(self):
        self.p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-N",
                                   "-L", f"{LOCAL_PORT}:127.0.0.1:5432", HOST])
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", LOCAL_PORT), 1).close()
                return self
            except OSError:
                time.sleep(0.3)
        self.p.terminate()
        raise SystemExit("SSH 터널을 열지 못했다")

    def __exit__(self, *a):
        self.p.terminate()


def connect(env, host="127.0.0.1", port=LOCAL_PORT):
    import psycopg
    from pgvector.psycopg import register_vector
    c = psycopg.connect(host=host, port=port, user=env["POSTGRES_USER"], password=env["POSTGRES_PASSWORD"],
                        dbname=env["POSTGRES_DB"], connect_timeout=10, autocommit=True)
    c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(c)
    return c


def date_or_none(v):
    m = re.match(r"^(\d{4})[-.](\d{2})[-.](\d{2})", str(v or ""))
    return f"{m[1]}-{m[2]}-{m[3]}" if m else None


def load_part(c, part, files):
    from pgvector import HalfVector
    paths = {k: DATA / v for k, v in files.items()}
    sums = {k: sha(p) for k, p in paths.items()}
    row = c.execute("SELECT posts_sha256, chunks_sha256, emb_sha256, full_sha256 FROM db_manifest WHERE part=%s", (part,)).fetchone()
    if row == (sums["posts"], sums["chunks"], sums["emb"], sums["full"]):
        print(f"{part}: 같은 파일이 이미 들어 있다, 건너뜀")
        return False
    posts = [json.loads(l) for l in paths["posts"].open() if l.strip()]
    df = pd.read_parquet(paths["chunks"], columns=["chunk_id", "post_id", "company", "lang", "published", "chunk_index", "text"])
    emb = np.load(paths["emb"]).astype(np.float32)
    full = np.load(paths["full"], mmap_mode="r")
    assert len(emb) == len(df) == len(full) and np.isfinite(emb).all(), "벡터·청크 수 불일치 또는 NaN"
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    assert set(df.post_id) <= {p["id"] for p in posts}
    t0 = time.time()
    with c.transaction():
        c.execute("DELETE FROM posts WHERE part=%s", (part,))          # 다시 넣기: 그 부분만 (청크·원본 벡터는 CASCADE)
        c.execute("DELETE FROM db_manifest WHERE part=%s", (part,))
        cur = c.cursor()
        with cur.copy("COPY posts (post_id, part, company, lang, url, title, published, tags, text) FROM STDIN") as cp:
            for p in posts:
                cp.write_row([p["id"], part, p["company"], p["lang"], p["url"], p["title"], date_or_none(p.get("published")),
                              p.get("tags") or [], p["text"]])
        with cur.copy("COPY chunks (chunk_id, post_id, part, company, lang, published, chunk_index, text, embedding) "
                      "FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["text", "text", "text", "text", "text", "date", "int4", "text", "halfvec"])
            for i, r in enumerate(df.itertuples(index=False)):
                d = date_or_none(r.published)
                cp.write_row([r.chunk_id, r.post_id, part, r.company, r.lang, pd.Timestamp(d).date() if d else None,
                              int(r.chunk_index), r.text, HalfVector(emb[i])])
        with cur.copy("COPY chunk_embedding_full (chunk_id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["text", "halfvec"])
            for i in range(0, len(df), 4096):
                block = np.asarray(full[i:i + 4096], dtype=np.float32)
                for j, v in enumerate(block):
                    cp.write_row([df.chunk_id.iat[i + j], HalfVector(v)])
        c.execute("""INSERT INTO db_manifest (part, corpus_version, chunk_config, model, posts_file, posts_sha256, chunks_file,
                     chunks_sha256, emb_file, emb_sha256, full_file, full_sha256, n_posts, n_chunks)
                     VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                  (part, "v1" if part == "v1" else "v2", CHUNK_CONFIG, MODEL, files["posts"], sums["posts"], files["chunks"],
                   sums["chunks"], files["emb"], sums["emb"], files["full"], sums["full"], len(posts), len(df)))
    print(f"{part}: 글 {len(posts)}, 청크 {len(df)} 넣음 ({time.time() - t0:.0f}초)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=list(PARTS))
    a = ap.parse_args()
    env = remote_env()
    with Tunnel():
        c = connect(env)
        c.autocommit = True
        c.execute((Path(__file__).parent / "schema.sql").read_text())
        changed = False
        for part in a.parts:
            if all((DATA / f).exists() for f in PARTS[part].values()):
                changed |= load_part(c, part, PARTS[part])
            else:
                print(f"{part}: 파일이 아직 없다, 건너뜀")
        if changed:   # 대량 적재 뒤 색인을 한 번에 다시 만들면 빠르고 품질도 같다
            t0 = time.time()
            c.execute("SET maintenance_work_mem = '2GB'")
            c.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
            c.execute("CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
            c.execute("ANALYZE")
            print(f"HNSW 색인 다시 만듦 ({time.time() - t0:.0f}초)")
        n = c.execute("SELECT part, n_posts, n_chunks FROM db_manifest ORDER BY part").fetchall()
        sizes = c.execute("""SELECT pg_size_pretty(pg_database_size(current_database())),
                             pg_size_pretty(pg_total_relation_size('chunks')), pg_size_pretty(pg_total_relation_size('chunk_embedding_full')),
                             pg_size_pretty(pg_relation_size('chunks_embedding_hnsw'))""").fetchone()
        print("db_manifest:", n)
        print("크기 (DB 전체 / chunks / 원본 4096 / HNSW):", sizes)


if __name__ == "__main__":
    sys.exit(main())
