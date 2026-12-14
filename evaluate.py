"""
2-3단계: 임베딩 모델 비교 채점 (RunPod GPU에서 실행, 질문 임베딩에 모델이 필요)

평가셋  data/eval_questions.jsonl  한 줄에 {"q": 질문, "lang": "ko"|"en", "post_id": 정답 글 id,
                                           "cross_lang": 질문 언어 != 글 언어 여부}
채점 단위: "글" 단위. 상위 청크들을 글로 묶어(같은 글의 청크는 가장 높은 점수 하나만)
          정답 글이 몇 번째에 나오는지 본다. 사용자에게 보여주는 것도 결국 글이기 때문.

지표
  Recall@k : 정답 글이 상위 k개 안에 들어온 질문의 비율 (k=5, 10)
  MRR      : 정답 글 순위의 역수 평균 (1등이면 1, 2등이면 0.5, 10등 밖이면 0)

사용법
  python evaluate.py --name qwen8b
  python evaluate.py --name bgem3
  python evaluate.py --name qwen8b --chunks s256o0   # 청크 실험: data/eval_qwen8b_s256o0.json
  -> data/eval_<name>.json 저장, 마지막에 두 결과가 다 있으면 비교표 출력
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embed import DATA, MODELS, chunks_path, encode_queries, load_model, suffix

KS = (1, 5, 10)
SEARCH_TOP = 200   # 상위 청크 200개를 글 단위로 묶어 순위를 매긴다


def post_ranking(scores: np.ndarray, post_ids: np.ndarray) -> list[str]:
    top = np.argsort(-scores)[:SEARCH_TOP]
    seen, ranked = set(), []
    for i in top:
        pid = post_ids[i]
        if pid not in seen:
            seen.add(pid)
            ranked.append(pid)
    return ranked


def score(rows: list[dict], ranks: list[int]) -> dict:
    r = np.array(ranks)  # 0이면 못 찾음, 1부터 순위
    res = {f"recall@{k}": float(np.mean((r > 0) & (r <= k))) for k in KS}
    res["mrr@10"] = float(np.mean(np.where((r > 0) & (r <= 10), 1.0 / np.maximum(r, 1), 0)))
    res["n"] = len(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=MODELS, required=True)
    ap.add_argument("--chunks", default="", help="청크 설정 이름표 (예: s256o0). 생략하면 기준선")
    ap.add_argument("--limit", type=int, default=0, help="시험용: embed.py --limit 과 같은 앞 N개 청크만")
    args = ap.parse_args()
    sfx = suffix(args.chunks)

    chunks = pd.read_parquet(chunks_path(args.chunks), columns=["post_id"])
    if args.limit:
        chunks = chunks.head(args.limit)
    post_ids = chunks.post_id.to_numpy()
    emb = np.load(DATA / f"emb_{args.name}{sfx}.npy").astype(np.float32)
    assert len(emb) == len(post_ids), f"청크 {len(post_ids)}개와 벡터 {len(emb)}개가 다르다 (--chunks/--limit 확인)"
    rows = [json.loads(l) for l in (DATA / "eval_questions.jsonl").open() if l.strip()]

    model = load_model(args.name)
    qv = encode_queries(model, args.name, [r["q"] for r in rows])
    ranks = []
    for r, v in zip(rows, qv):
        ranked = post_ranking(emb @ v, post_ids)
        ranks.append(ranked.index(r["post_id"]) + 1 if r["post_id"] in ranked else 0)

    groups = {"all": list(range(len(rows))),
              "ko_question": [i for i, r in enumerate(rows) if r["lang"] == "ko"],
              "en_question": [i for i, r in enumerate(rows) if r["lang"] == "en"],
              "cross_lang": [i for i, r in enumerate(rows) if r.get("cross_lang")]}
    result = {g: score([rows[i] for i in idx], [ranks[i] for i in idx])
              for g, idx in groups.items() if idx}
    result["misses"] = [rows[i]["q"] for i, k in enumerate(ranks) if k == 0 or k > 10]
    (DATA / f"eval_{args.name}{sfx}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    # 비교표 (같은 청크 설정끼리)
    have = [n for n in MODELS if (DATA / f"eval_{n}{sfx}.json").exists()]
    print(f"\n{'group':12s} {'metric':10s} " + " ".join(f"{n:>8s}" for n in have))
    loaded = {n: json.loads((DATA / f"eval_{n}{sfx}.json").read_text()) for n in have}
    for g in groups:
        for m in [f"recall@{k}" for k in KS] + ["mrr@10"]:
            vals = [loaded[n].get(g, {}).get(m) for n in have]
            if any(v is not None for v in vals):
                print(f"{g:12s} {m:10s} " + " ".join(f"{v:8.3f}" if v is not None else "       -" for v in vals))


if __name__ == "__main__":
    main()
