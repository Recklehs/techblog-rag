"""
2-2단계: 청크 임베딩 (RunPod GPU에서 실행)

모델 선정 (결정 기록 D-002)
  기준: "오픈 가중치 + 같은 모델이 상용 API로도 제공" -> 문서는 여기서 한 번 임베딩하고,
  서비스 중 사용자 질문은 같은 모델을 API로 호출한다. 질문 벡터와 문서 벡터가
  같은 모델로 만들어져야 같은 공간에 있어서 비교(검색)가 가능하다.
    - qwen8b : Qwen/Qwen3-Embedding-8B (기본). 원래 4096차원이지만 MRL 방식이라
               앞 1024차원만 잘라도 성능 손실이 작다 -> 저장 공간 1/4.
               질문에는 지시문(instruction)을 붙이고 문서에는 붙이지 않는다.
    - bgem3  : BAAI/bge-m3 (비교용). 1024차원, 지시문 없음.

입력  data/chunks.parquet (chunk.py 결과, 두 모델이 같은 청크를 쓴다)
출력  data/emb_<name>.npy  (float16, 청크 순서 그대로, 길이 1로 정규화)
      data/emb_<name>.json (모델 이름, 차원, 소요 시간 등 기록)

사용법
  pip install -r requirements-gpu.txt
  python embed.py --name qwen8b
  python embed.py --name bgem3
  python embed.py --name qwen8b --chunks s256o0   # 청크 실험: data/chunks_s256o0.parquet -> data/emb_qwen8b_s256o0.npy
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DIM = 1024

MODELS = {
    "qwen8b": {
        "id": "Qwen/Qwen3-Embedding-8B",
        "query_prefix": "Instruct: Given a question about a software engineering problem, "
                        "retrieve tech blog passages describing how companies solved similar problems\nQuery: ",
    },
    "bgem3": {"id": "BAAI/bge-m3", "query_prefix": ""},
}


HEADER_MARGIN = 128   # "[회사] 제목" 머리말 + 특수 토큰 여유. 512토큰 청크 -> 640 (기존 값과 같다)


def chunks_path(tag: str = "") -> Path:
    """청크 파일. tag 가 없으면 기준선 data/chunks.parquet, 있으면 data/chunks_<tag>.parquet (chunk.py 출력)."""
    return DATA / (f"chunks_{tag}.parquet" if tag else "chunks.parquet")


def suffix(tag: str = "") -> str:
    """결과 파일 이름 꼬리표. 기준선은 빈 문자열이라 기존 파일 이름이 그대로 유지된다."""
    return f"_{tag}" if tag else ""


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"   # Mac 에서 작은 시험용


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def load_model(name: str, max_seq_length: int = 512 + HEADER_MARGIN, dtype: str = "fp16") -> SentenceTransformer:
    dev = device()
    m = SentenceTransformer(MODELS[name]["id"], device=dev,
                            model_kwargs={"torch_dtype": torch.float32 if dev == "cpu" else DTYPES[dtype]})
    m.max_seq_length = max_seq_length   # 이보다 긴 입력은 잘린다. 청크 파일의 최대 길이에 맞춰 넘긴다
    return m


def encode_full(model, texts: list[str], batch_size: int) -> np.ndarray:
    """모델 원래 차원 그대로(Qwen3-8B 4096, bge-m3 1024) 임베딩한다.
    길이순으로 정렬해 배치를 만들면 패딩 낭비가 줄어 빨라진다. 결과는 원래 순서로 되돌린다."""
    order = np.argsort([len(t) for t in texts])
    v = model.encode([texts[i] for i in order], batch_size=batch_size,
                     show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    out = np.empty_like(v)
    out[order] = v
    return out


def truncate(v: np.ndarray, dim: int = DIM) -> np.ndarray:
    """MRL: 앞 dim 차원만 쓰고 다시 정규화한다 -> 내적 = 코사인 유사도. 저장해 둔 전체 벡터로 다른 차원도 만들 수 있다."""
    v = v[:, :dim].astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def encode(model, texts: list[str], batch_size: int) -> np.ndarray:
    return truncate(encode_full(model, texts, batch_size))


def encode_queries(model, name: str, queries: list[str]) -> np.ndarray:
    prefix = MODELS[name]["query_prefix"]
    v = model.encode([prefix + q for q in queries], convert_to_numpy=True).astype(np.float32)[:, :DIM]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=MODELS, default="qwen8b")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞 N개 청크만")
    ap.add_argument("--chunks", default="", help="청크 설정 이름표 (예: s256o0). 생략하면 기준선")
    ap.add_argument("--save-full", action="store_true",
                    help="잘라내기 전 전체 차원 벡터도 data/emb_full/<name>_<tag>_<차원>.npy 로 저장 (나중에 다른 차원 실험용)")
    ap.add_argument("--dtype", choices=DTYPES, default="fp16",
                    help="GPU 정밀도. fp16 은 'import' 로 시작하는 청크에서 NaN 이 난 적이 있다(experiments/2026-11-29_nanfix) -> 새 임베딩은 fp32")
    ap.add_argument("--strict", action="store_true", help="NaN/inf 벡터가 하나라도 있으면 저장하지 않고 멈춘다")
    args = ap.parse_args()

    df = pd.read_parquet(chunks_path(args.chunks))
    if args.limit:
        df = df.head(args.limit)
    max_seq = int(df.n_tokens.max()) + HEADER_MARGIN
    model = load_model(args.name, max_seq, args.dtype)
    print(f"청크 {len(df)}개, 최대 {df.n_tokens.max()}토큰 -> max_seq_length {max_seq}, 장치 {device()}")

    t0 = time.time()
    full = encode_full(model, df.embed_text.tolist(), args.batch_size)
    secs = time.time() - t0
    emb = truncate(full)
    bad = np.where(~np.isfinite(full).all(axis=1))[0]
    if len(bad):   # fp16 에서 "import" 로 시작하는 청크가 NaN 이 된 적이 있다 (experiments/2026-11-29_nanfix)
        print(f"경고: NaN/inf 벡터 {len(bad)}개 (행 {bad[:10].tolist()}…). fix_nan.py 로 fp32 재임베딩 필요")
        if args.strict:
            raise SystemExit("--strict: NaN/inf 벡터가 있어 저장하지 않는다")

    full_path = None
    if args.save_full:
        (DATA / "emb_full").mkdir(exist_ok=True)
        full_path = DATA / "emb_full" / f"{args.name}_{args.chunks or 'baseline'}_{full.shape[1]}.npy"
        np.save(full_path, full.astype(np.float16))
    out = f"emb_{args.name}{suffix(args.chunks)}"
    np.save(DATA / f"{out}.npy", emb.astype(np.float16))
    meta = {"name": args.name, "model": MODELS[args.name]["id"], "dim": DIM, "full_dim": int(full.shape[1]),
            "full_vectors": str(full_path.relative_to(ROOT)) if full_path else None,
            "full_norm_mean": round(float(np.linalg.norm(full[:1000], axis=1).mean()), 4),
            "chunks": args.chunks or "baseline", "batch_size": args.batch_size, "dtype": args.dtype, "nonfinite_rows": int(len(bad)),
            "n_chunks": len(df), "max_seq_length": max_seq, "seconds": round(secs, 1),
            "chunks_per_sec": round(len(df) / secs, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else device()}
    (DATA / f"{out}.json").write_text(json.dumps(meta, indent=2))
    print(meta)

    # 간단한 눈 검사: 한국어 질문으로 영어 글도 찾아지는지
    for q in ["트래픽 급증 시 데이터베이스 샤딩 전략", "how to reduce Kafka consumer lag"]:
        qv = encode_queries(model, args.name, [q])[0]
        top = np.argsort(-(emb @ qv))[:5]
        print(f"\nQ: {q}")
        for i in top:
            print(f"  {emb[i] @ qv:.3f}  [{df.company.iloc[i]}] {df.title.iloc[i]}")


if __name__ == "__main__":
    main()
