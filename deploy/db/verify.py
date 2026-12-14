"""`dev` DB 검증 (D-010). Mac 에서 Tailscale 로 직접 접속(PG_HOST 환경변수, 기본 127.0.0.1:5432)해 평가 질문 80개를 다시 돌린다.
- v1 부분만(part='v1') 상위 200 청크 → 글 nDCG@10 을 qrels v3 low/high 로 계산하고, 같은 벡터의 numpy 완전 탐색(0.796 / 0.810)과 비교
- ANN recall@10: 전체 DB(v1 + addon) 상위 10 청크 vs numpy 완전 탐색
- 필터 recall@10: lang='en' AND company='cloudflare', hnsw.iterative_scan = relaxed_order
- 지연 p50/p95 (Mac → Tailscale → DB 왕복, 질문 80개 × 5회, 워밍업 제외)
결과: deploy/db/verify_result.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))
from load import DATA, PARTS, connect, remote_env  # noqa: E402
from pooled_eval import load_grades, ndcg  # noqa: E402

TS_HOST, TOPK, POOLK, REPEATS = os.environ.get("PG_HOST", "127.0.0.1"), 10, 200, 5


def main():
    env = remote_env()
    c = connect(env, host=TS_HOST, port=5432)
    c.autocommit = True
    c.execute("SET hnsw.iterative_scan = relaxed_order")
    c.execute("SET hnsw.ef_search = 40")
    loaded = [r[0] for r in c.execute("SELECT part FROM db_manifest ORDER BY part").fetchall()]
    dfs, embs = [], []
    for part in loaded:
        d = pd.read_parquet(DATA / PARTS[part]["chunks"], columns=["chunk_id", "post_id", "company", "lang"])
        e = np.load(DATA / PARTS[part]["emb"]).astype(np.float32)
        dfs.append(d.assign(part=part)); embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    df, emb = pd.concat(dfs, ignore_index=True), np.vstack(embs)
    n_db = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert n_db == len(df), (n_db, len(df))
    qv = np.load(DATA / "qvec_qwen8b.npy").astype(np.float32)
    S = emb @ qv.T
    cid = df.chunk_id.to_numpy()
    c2p = dict(zip(df.chunk_id, df.post_id))
    v1 = np.flatnonzero((df.part == "v1").to_numpy())
    filt = np.flatnonzero(((df.lang == "en") & (df.company == "cloudflare")).to_numpy())
    grades = {k: {q: {p: d["grade"] for p, d in v.items()} for q, v in load_grades(f).items()}
              for k, f in (("low", DATA / "qrels_v3_consensus.jsonl"), ("high", DATA / "qrels_v3_consensus_high.jsonl"))}

    def posts(ids):
        out = []
        for x in ids:
            p = c2p[x]
            if p not in out:
                out.append(p)
        return out[:TOPK]

    def nd(lists, which):
        g = grades[which]
        return float(np.mean([ndcg([g.get(i, {}).get(p, 0) for p in pl], list(g.get(i, {}).values())) or 0 for i, pl in enumerate(lists)]))

    q_all = "SELECT chunk_id FROM chunks ORDER BY embedding <=> %s::halfvec(1024) LIMIT %s"
    q_v1 = "SELECT chunk_id FROM chunks WHERE part = 'v1' ORDER BY embedding <=> %s::halfvec(1024) LIMIT %s"
    q_f = "SELECT chunk_id FROM chunks WHERE lang = 'en' AND company = 'cloudflare' ORDER BY embedding <=> %s::halfvec(1024) LIMIT %s"
    run = lambda sql, q, k: [r[0] for r in c.execute(sql, (q, k)).fetchall()]
    for q in qv[:5]:
        run(q_all, q, TOPK)
    lat = []
    for _ in range(REPEATS):
        for q in qv:
            t0 = time.perf_counter(); run(q_all, q, TOPK); lat.append(time.perf_counter() - t0)
    got = [run(q_all, q, TOPK) for q in qv]
    exact = [set(cid[np.argsort(-S[:, i])[:TOPK]]) for i in range(len(qv))]
    flat, fgot = [], []
    for q in qv:
        t0 = time.perf_counter(); fgot.append(run(q_f, q, TOPK)); flat.append(time.perf_counter() - t0)
    fexact = [set(cid[filt[np.argsort(-S[filt, i])[:TOPK]]]) for i in range(len(qv))]
    pools = [run(q_v1, q, POOLK) for q in qv]
    ex_pools = [list(cid[v1[np.argsort(-S[v1, i])[:POOLK]]]) for i in range(len(qv))]
    pct = lambda xs, p: round(float(np.percentile(np.asarray(xs) * 1000, p)), 2)
    res = {
        "db": {"parts": loaded, "n_chunks": int(n_db), "pgvector": c.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],
               "postgres": c.execute("SHOW server_version").fetchone()[0], "ef_search": 40, "iterative_scan": "relaxed_order"},
        "ann_recall_at10_all": round(float(np.mean([len(set(g) & e) / TOPK for g, e in zip(got, exact)])), 4),
        "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
        "filter": {"where": "lang='en' AND company='cloudflare'", "selectivity": round(len(filt) / len(df), 4),
                   "recall_at10": round(float(np.mean([len(set(g) & e) / TOPK for g, e in zip(fgot, fexact)])), 4),
                   "latency_ms_p50": pct(flat, 50), "latency_ms_p95": pct(flat, 95)},
        "v1_ndcg10": {"db_low": round(nd([posts(p) for p in pools], "low"), 4), "db_high": round(nd([posts(p) for p in pools], "high"), 4),
                      "exact_low": round(nd([posts(p) for p in ex_pools], "low"), 4), "exact_high": round(nd([posts(p) for p in ex_pools], "high"), 4),
                      "qrels": "v3 (low/high)"},
        "client": f"Mac → Tailscale → {TS_HOST}:5432 (psycopg, 질문당 왕복 시간)",
    }
    (Path(__file__).parent / "verify_result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
