"""
2-3b단계: 문항별 정답 순위 다시 계산 (Mac MPS 또는 CPU로 충분, GPU 팟 불필요)

왜 필요한가
  evaluate.py 는 전체 점수와 놓친 질문 목록만 저장한다. "왜 이 모델이 나은가"를
  예시로 설명하려면 질문마다 두 모델이 정답 글을 몇 위에 올렸는지가 필요하다.
  문서 벡터(data/emb_*.npy)는 GPU에서 이미 만들었으므로, 여기서는 질문 80개만
  임베딩하면 된다. 그래서 노트북에서도 몇 분~20분이면 끝난다.

계산 방식은 evaluate.py 와 같다
  - 질문 지시문(query_prefix)과 1024차원 자르기·재정규화는 embed.py 의 MODELS/DIM 을 그대로 쓴다.
  - 순위는 evaluate.py 의 post_ranking (상위 200개 청크를 글 단위로 묶음)을 그대로 쓴다.
  - 그래서 여기서 낸 전체 점수가 data/eval_<name>.json 과 같아야 한다. 마지막에 비교해서 출력한다.
    (2026-11-28 실행: 32개 지표 모두 차이 0.000)

추가로 저장하는 값
  - fullrank_*: 정답 글의 전체 순위 (10위·200청크 밖이어도 몇 위인지)
  - gold_cos_*: 정답 글 청크 중 가장 높은 코사인 유사도.
    모델마다 값의 분포가 달라서 모델끼리 직접 비교하면 안 된다. 순위로만 비교한다.
  - top1~3_*: 각 모델이 1~3위에 올린 글 "[회사] 제목"

입력  data/chunks.parquet, data/eval_questions.jsonl, data/emb_qwen8b.npy, data/emb_bgem3.npy
출력  data/eval_per_question.csv

사용법
  pip install -r requirements-gpu.txt   # torch, sentence-transformers 등. 추가 의존성 없음
  python eval_per_question.py
  - Qwen3-Embedding-8B 를 fp16 으로 올리므로 메모리가 약 16GB 필요하다 (M5 Pro 48GB 에서 약 20분).
  - 2026-11-28 에는 Python 3.12 환경에서 실행했다. 프로젝트 .venv 는 Python 3.15 인데,
    이 버전용 torch 가 설치되는지는 확인하지 않았다. 안 되면 3.12 로 별도 가상환경을 만든다.
      uv venv --python 3.12 .venv-embed && uv pip install --python .venv-embed/bin/python -r requirements-gpu.txt
"""

import json
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from embed import DATA, DIM, MODELS
from evaluate import post_ranking, score

SHORT = {"qwen8b": "qwen", "bgem3": "bge"}
GROUPS = {"ko_question": lambda r: r["lang"] == "ko",
          "en_question": lambda r: r["lang"] == "en",
          "cross_lang": lambda r: r.get("cross_lang")}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "mps" else torch.float32   # CPU 는 fp16 연산이 느리거나 안 된다


def embed_queries(name: str, queries: list[str]) -> np.ndarray:
    """embed.py 의 encode_queries 와 같은 처리. 다만 장치를 cuda 대신 MPS/CPU 로 쓴다."""
    m = SentenceTransformer(MODELS[name]["id"], device=DEVICE, model_kwargs={"torch_dtype": DTYPE})
    v = m.encode([MODELS[name]["query_prefix"] + q for q in queries], batch_size=8,
                 convert_to_numpy=True).astype(np.float32)[:, :DIM]
    del m                                   # 다음 모델을 올리기 전에 메모리 반환
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    chunks = pd.read_parquet(DATA / "chunks.parquet", columns=["post_id", "company", "title"])
    post_ids = chunks.post_id.to_numpy()
    codes, uniq = pd.factorize(chunks.post_id)          # 청크 -> 글 번호 (글별 최고 점수 계산용)
    label = (chunks.drop_duplicates("post_id").set_index("post_id")
             .apply(lambda r: f"[{r.company}] {r.title}", axis=1).to_dict())
    rows = [json.loads(l) for l in (DATA / "eval_questions.jsonl").open() if l.strip()]
    out = [{"q": r["q"], "lang": r["lang"], "cross_lang": r["cross_lang"],
            "company": r["company"], "gold_title": r["title"]} for r in rows]

    for name, short in SHORT.items():
        t0 = time.time()
        qv = embed_queries(name, [r["q"] for r in rows])
        emb = np.load(DATA / f"emb_{name}.npy").astype(np.float32)
        S = emb @ qv.T                                    # (청크 수, 질문 수) 코사인 유사도
        ranks = []
        for i, r in enumerate(rows):
            ranked = post_ranking(S[:, i], post_ids)      # evaluate.py 와 같은 순위
            rk = ranked.index(r["post_id"]) + 1 if r["post_id"] in ranked else 0
            ranks.append(rk)
            post_max = np.full(len(uniq), -np.inf, dtype=np.float32)
            np.maximum.at(post_max, codes, S[:, i])       # 글마다 가장 높은 청크 점수
            gold = post_max[uniq.get_loc(r["post_id"])]
            out[i].update({f"rank_{short}": rk,
                           f"fullrank_{short}": int((post_max > gold).sum()) + 1,
                           f"gold_cos_{short}": round(float(gold), 4),
                           **{f"top{k + 1}_{short}": label[p] for k, p in enumerate(ranked[:3])}})

        # evaluate.py 결과와 같은지 확인 (같은 문서 벡터를 쓰므로 거의 같아야 한다)
        agg = {"all": score(rows, ranks)}
        for g, f in GROUPS.items():
            idx = [i for i, r in enumerate(rows) if f(r)]
            agg[g] = score([rows[i] for i in idx], [ranks[i] for i in idx])
        saved = DATA / f"eval_{name}.json"
        old = json.loads(saved.read_text()) if saved.exists() else {}
        print(f"\n{name} ({DEVICE}, {time.time() - t0:.0f}초)")
        for g in agg:
            for k in ("recall@1", "recall@5", "recall@10", "mrr@10"):
                ref = old.get(g, {}).get(k)
                diff = f"차이 {agg[g][k] - ref:+.3f}" if ref is not None else "비교 대상 없음"
                print(f"  {g:12s} {k:10s} {agg[g][k]:.3f}  {diff}")

    df = pd.DataFrame(out)
    cols = ["q", "lang", "cross_lang", "company", "gold_title", "rank_qwen", "rank_bge",
            "fullrank_qwen", "fullrank_bge", "gold_cos_qwen", "gold_cos_bge",
            "top1_qwen", "top2_qwen", "top3_qwen", "top1_bge", "top2_bge", "top3_bge"]
    df[cols].to_csv(DATA / "eval_per_question.csv", index=False)

    q, b = df.fullrank_qwen, df.fullrank_bge
    print(f"\n문항별 승패 (정답 글 순위): Qwen 우세 {(q < b).sum()} / 같음 {(q == b).sum()} / bge-m3 우세 {(q > b).sum()}")
    print("저장:", DATA / "eval_per_question.csv")


if __name__ == "__main__":
    main()
