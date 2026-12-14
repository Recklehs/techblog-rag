"""
2-4단계: RunPod에서 만든 벡터와 상용 API 벡터가 같은지 확인 (결정 기록 D-007)

왜 필요한가
  계획은 "문서는 GPU에서 한 번 임베딩, 서비스 중 질문은 API로 임베딩"이다.
  API 제공처가 양자화(정밀도를 낮춘) 버전을 쓰면 벡터가 미세하게 달라질 수 있다.
  같은 문장을 양쪽에서 임베딩해 코사인 유사도가 0.99 이상이면 그대로 써도 된다.
  그보다 낮으면 문서도 같은 API로 다시 임베딩한다 (비용 약 $0.3).

무엇을 비교하나
  1) 문서 청크 N개 (임베딩 입력 embed_text, 지시문 없음)
     - 1024차원: API 벡터 앞 1024차원을 잘라 다시 정규화 vs data/emb_<name>.npy
     - 전체 차원: API 벡터 그대로 vs data/emb_full/<name>_s512o64_4096.npy (청크 격자 실험의 기준선, 있을 때만)
  2) 평가 질문 Q개 (embed.py 와 같은 질문 지시문을 붙임) vs data/emb_full/qvec_<name>_<차원>.npy
  함께 보고하는 것: 반환 차원, API 벡터가 이미 정규화돼 있는지(노름 평균), 호출 지연 시간.

사용법 (GPU 불필요, Mac에서 된다)
  python api_check.py --provider nebius --name qwen8b --n 50 --queries 5
  python api_check.py --provider deepinfra --name qwen8b --n 50 --queries 5
  - 키는 환경변수(NEBIUS_API_KEY, DEEPINFRA_API_KEY) 또는 프로젝트 루트 .env 에서 읽는다(keys.py). 출력하지 않는다.
  - 결과는 data/api_check_<provider>_<name>.json 에 저장한다.
  - 엔드포인트 주소가 바뀌었으면 --base-url 로 덮어쓴다.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import requests

from embed import DATA, DIM, MODELS, truncate
from keys import get_key

# OpenAI 호환 /embeddings 엔드포인트. 모델 이름은 MODELS[name]["id"] (HuggingFace 이름)를 그대로 보낸다.
PRICE_PER_M = {"nebius": 0.01, "deepinfra": 0.01}   # 2026-11-28 조사 가격 (D-007), 결제 전 재확인

PROVIDERS = {
    "deepinfra": {"url": "https://api.deepinfra.com/v1/openai/embeddings", "key_env": "DEEPINFRA_API_KEY"},
    "nebius": {"url": "https://api.tokenfactory.nebius.com/v1/embeddings", "key_env": "NEBIUS_API_KEY"},
}


USAGE = {"prompt_tokens": 0, "total_tokens": 0, "calls": 0}


def api_embed(url: str, key: str, model_id: str, texts: list[str]) -> tuple[np.ndarray, float]:
    t0 = time.time()
    r = requests.post(url, timeout=120, headers={"Authorization": f"Bearer {key}"},
                      json={"model": model_id, "input": texts, "encoding_format": "float"})
    dt = time.time() - t0
    if not r.ok:   # 오류 본문은 보여주되 키는 출력하지 않는다
        raise SystemExit(f"API 오류 {r.status_code}: {r.text[:300].replace(key, '<redacted>')}")
    body = r.json()
    u = body.get("usage") or {}
    USAGE["prompt_tokens"] += int(u.get("prompt_tokens", 0))
    USAGE["total_tokens"] += int(u.get("total_tokens", u.get("prompt_tokens", 0)))
    USAGE["calls"] += 1
    data = sorted(body["data"], key=lambda d: d.get("index", 0))
    return np.array([d["embedding"] for d in data], dtype=np.float32), dt


def stats(cos: np.ndarray) -> dict:
    return {"mean": round(float(cos.mean()), 5), "min": round(float(cos.min()), 5),
            "median": round(float(np.median(cos)), 5), "n": int(len(cos))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, default="deepinfra")
    ap.add_argument("--base-url", help="엔드포인트 주소 덮어쓰기 (…/embeddings 까지)")
    ap.add_argument("--name", choices=MODELS, default="qwen8b")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--queries", type=int, default=5)
    ap.add_argument("--chunks", default="", help="청크 설정 이름표 (예: s256o0_nohdr_addon). 생략하면 기준선 chunks.parquet")
    args = ap.parse_args()
    tag = f"_{args.chunks}" if args.chunks else ""

    prov = PROVIDERS[args.provider]
    key = get_key(prov["key_env"])
    if not key:
        raise SystemExit(f"{prov['key_env']} 가 환경변수와 .env 어디에도 없다")
    url, model_id = args.base_url or prov["url"], MODELS[args.name]["id"]

    df = pd.read_parquet(DATA / f"chunks{tag}.parquet", columns=["embed_text"])
    idx = np.random.default_rng(0).choice(len(df), size=args.n, replace=False)
    raw, lat = [], []
    for i in range(0, len(idx), 16):
        v, dt = api_embed(url, key, model_id, df.embed_text.iloc[idx[i:i + 16]].tolist())
        raw.append(v)
        lat.append(dt)
    raw = np.vstack(raw)
    res = {"provider": args.provider, "url": url, "model": model_id, "date": time.strftime("%Y-%m-%d"),
           "returned_dim": int(raw.shape[1]), "api_norm_mean": round(float(np.linalg.norm(raw, axis=1).mean()), 5),
           "latency_sec_per_16": {"mean": round(float(np.mean(lat)), 3), "max": round(float(np.max(lat)), 3)}}

    ours = np.load(DATA / f"emb_{args.name}{tag}.npy").astype(np.float32)[idx]
    res["chunks"] = args.chunks or "baseline"
    res["docs_1024"] = stats(np.sum(truncate(raw, DIM) * ours, axis=1))
    full_path = DATA / "emb_full" / f"{args.name}_{args.chunks or 's512o64'}_{raw.shape[1]}.npy"
    if full_path.exists():
        full = np.load(full_path, mmap_mode="r")[idx].astype(np.float32)
        full /= np.linalg.norm(full, axis=1, keepdims=True)
        api_n = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        res["docs_full"] = {**stats(np.sum(api_n * full, axis=1)), "reference": str(full_path.relative_to(DATA.parent))}

    if args.queries:
        rows = [json.loads(l) for l in (DATA / "eval_questions.jsonl").open() if l.strip()][:args.queries]
        qv, dt = api_embed(url, key, model_id, [MODELS[args.name]["query_prefix"] + r["q"] for r in rows])
        qref = np.load(DATA / "emb_full" / f"qvec_{args.name}_{qv.shape[1]}.npy")[:args.queries]
        qn = qv / np.linalg.norm(qv, axis=1, keepdims=True)
        res["queries_full"] = stats(np.sum(qn * (qref / np.linalg.norm(qref, axis=1, keepdims=True)), axis=1))
        res["queries_1024"] = stats(np.sum(truncate(qv, DIM) * truncate(qref, DIM), axis=1))

    res["usage"] = dict(USAGE, est_cost_usd=round(USAGE["total_tokens"] / 1e6 * PRICE_PER_M.get(args.provider, 0), 6),
                        price_per_m_tokens=PRICE_PER_M.get(args.provider))
    ok = res["docs_1024"]["min"] >= 0.99 and res.get("queries_1024", {"min": 1})["min"] >= 0.99
    res["verdict"] = "OK: 질문만 API로 바꿔도 된다 (최소 코사인 0.99 이상)" if ok else "불일치: 문서도 같은 API로 임베딩하는 것을 검토"
    out = DATA / f"api_check_{args.provider}_{args.name}{tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
