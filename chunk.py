"""
2-1단계: 글을 청크로 자르기 (CPU로 충분, Mac에서 실행 가능)

왜 임베딩과 분리했나
  모델 두 개(Qwen3-Embedding-8B, bge-m3)를 공정하게 비교하려면 "똑같은 청크"를
  두 모델에 넣어야 한다. 그래서 청크는 한 번만 만들어 파일로 저장하고,
  임베딩 스크립트는 이 파일을 읽기만 한다.

자르는 방식 (결정 기록 D-003)
  기본값(현재 기준선): Qwen3 토크나이저 기준 512토큰 창, 64토큰 겹침, "[회사] 제목" 머리말.
  - 겹침: 경계에서 잘린 문장이 앞뒤 청크 중 한쪽에는 온전히 들어가게
  - 머리말: 임베딩 입력(embed_text) 앞에 붙인다. 청크만 보면 무슨 글인지 모를 때가 많아서다.
  - 마지막 꼬리 청크가 40토큰 미만이면 버린다(첫 청크는 예외).
  - 중복 제거는 수집 단계(collect.py)에서 이미 끝났다고 보고 여기서는 하지 않는다.

청크 크기 실험용 옵션 (D-003 실험 계획)
  --size N       창 크기(토큰). 구조 모드에서는 청크 최대 크기
  --overlap N    겹침(토큰). 구조 모드에서는 쓰지 않는다
  --no-header    머리말 없이 본문만 임베딩
  --structure    문단 단위로 자르기: 글의 줄(문단·소제목)을 최대 크기까지 이어 붙이고,
                 소제목으로 보이는 줄에서 새 청크를 시작한다. 겹침 없음.
                 한 문단이 최대 크기보다 길면 그 문단만 창 방식으로 자른다.
  --tag NAME     출력 파일 이름표. 생략하면 옵션에서 만든다(예: s256o0, struct512, s512o64_nohdr)

입력  data/posts.jsonl
출력  기본값이면 data/chunks.parquet, 옵션을 바꾸면 data/chunks_<tag>.parquet
      (chunk_id, post_id, company, lang, title, url, published, chunk_index, text, embed_text, n_tokens)
사용법
  pip install transformers pandas pyarrow
  python chunk.py                              # 기준선 (512/64, 머리말 있음)
  python chunk.py --size 256 --overlap 0
  python chunk.py --size 512 --overlap 64 --no-header
  python chunk.py --structure --size 512
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).parent
IN = ROOT / "data" / "posts.jsonl"
TOKENIZER = "Qwen/Qwen3-Embedding-8B"   # 토크나이저만 받으므로 용량이 작다
DEFAULT_SIZE, DEFAULT_OVERLAP = 512, 64
MIN_TAIL_TOKENS = 40                    # 마지막 꼬리 청크가 이보다 짧으면 버린다
MIN_SECTION_TOKENS = 128                # 구조 모드: 청크가 이만큼 찼으면 소제목에서 새 청크를 시작한다
# ponytail: 소제목 판별은 휴리스틱(짧고 문장부호로 끝나지 않는 줄). 수집 단계에서 HTML 제목 태그를 남기면 정확해진다
HEADING_MAX_CHARS = 60
SENTENCE_END = re.compile(r"[.!?。:;,)\]…]$|[다요죠까니]\s*[.!?]?$")


def load_posts(path: Path = IN) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def window(ids: list[int], size: int, overlap: int) -> list[list[int]]:
    """토큰 목록을 size 크기 창으로, overlap 만큼 겹치게 자른다."""
    step = size - overlap
    out = []
    for i, start in enumerate(range(0, max(len(ids), 1), step)):
        piece = ids[start: start + size]
        if i > 0 and len(piece) < MIN_TAIL_TOKENS:
            break
        out.append(piece)
        if start + size >= len(ids):
            break
    return out


CODE_CHARS = re.compile(r"[{}=;<>()\[\]/\\`|$]")
HAS_LETTER = re.compile(r"[A-Za-z가-힣]")


def is_heading(line: str) -> bool:
    s = line.strip()
    if s.startswith("#"):
        return True
    return (len(s) <= HEADING_MAX_CHARS and HAS_LETTER.search(s) is not None
            and not CODE_CHARS.search(s) and not SENTENCE_END.search(s))


def split_clean(ids: list[int], tok, size: int) -> list[list[int]]:
    """겹침 없이 size 토큰씩 자르되, 한글 한 글자가 토큰 경계에서 쪼개지지 않게 경계를 앞으로 당긴다."""
    out, start = [], 0
    while start < len(ids):
        end = min(start + size, len(ids))
        while end < len(ids) and end > start + 1 and tok.decode(ids[start:end]).endswith("�"):
            end -= 1
        out.append(ids[start:end])
        start = end
    return out


def structure_chunks(text: str, tok, size: int) -> list[tuple[str, int]]:
    """문단(줄)을 최대 size 토큰까지 이어 붙인다. 소제목에서 새 청크를 시작한다. (본문, 토큰 수) 목록."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    if not paras:
        return [("", 0)]
    lens = [len(x) for x in tok(paras, add_special_tokens=False)["input_ids"]]
    out, cur, cur_len = [], [], 0

    def flush():
        nonlocal cur, cur_len
        if cur:
            out.append(("\n".join(cur), cur_len))
        cur, cur_len = [], 0

    for p, n in zip(paras, lens):
        if n > size:                                   # 너무 긴 문단은 단독으로 자른다
            flush()
            ids = tok(p, add_special_tokens=False)["input_ids"]
            out += [(tok.decode(piece), len(piece)) for piece in split_clean(ids, tok, size)]
            continue
        if cur and (cur_len + n > size or (is_heading(p) and cur_len >= MIN_SECTION_TOKENS)):
            flush()
        cur.append(p)
        cur_len += n
    flush()

    # 너무 짧은 청크(저자 소개, 사진 출처 같은 꼬리)는 앞 청크에 붙인다. 넘치면 뒤 청크에 붙인다.
    merged = []
    for body, n in out:
        if not body.strip():
            continue
        if merged and n < MIN_TAIL_TOKENS and merged[-1][1] + n <= size:
            merged[-1] = (merged[-1][0] + "\n" + body, merged[-1][1] + n)
        elif merged and merged[-1][1] < MIN_TAIL_TOKENS and merged[-1][1] + n <= size:
            merged[-1] = (merged[-1][0] + "\n" + body, merged[-1][1] + n)
        else:
            merged.append((body, n))
    return merged or [("", 0)]


def chunk_post(p: dict, tok, args) -> list[dict]:
    text = clean(p["text"])
    if args.structure:
        pieces = structure_chunks(text, tok, args.size)
    else:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        pieces = [(tok.decode(piece), len(piece)) for piece in window(ids, args.size, args.overlap)]
    header = "" if args.no_header else f"[{p['company']}] {p.get('title') or ''}\n"
    return [{
        "chunk_id": f"{p['id']}-{i:03d}",
        "post_id": p["id"],
        "company": p["company"],
        "lang": p["lang"],
        "title": p.get("title") or "",
        "url": p["url"],
        "published": str(p.get("published") or ""),
        "chunk_index": i,
        "text": body,
        "embed_text": header + body,
        "n_tokens": n,
    } for i, (body, n) in enumerate(pieces)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--no-header", action="store_true")
    ap.add_argument("--structure", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--input", default=str(IN), help="글 파일 (기본 data/posts.jsonl; 추가 수집분은 data/posts_addon_merged.jsonl)")
    args = ap.parse_args(argv)
    if args.structure:
        args.overlap = 0
    if not 0 <= args.overlap < args.size:
        ap.error("--overlap 은 0 이상, --size 미만이어야 한다")
    return args


def output_path(args) -> Path:
    if not args.tag and not args.structure and not args.no_header and \
            (args.size, args.overlap) == (DEFAULT_SIZE, DEFAULT_OVERLAP):
        return ROOT / "data" / "chunks.parquet"          # 기준선은 기존 파일 이름 그대로
    tag = args.tag or ((f"struct{args.size}" if args.structure else f"s{args.size}o{args.overlap}")
                       + ("_nohdr" if args.no_header else ""))
    return ROOT / "data" / f"chunks_{tag}.parquet"


def main():
    args = parse_args()
    out = output_path(args)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    posts = load_posts(args.input)
    rows = [c for p in posts for c in chunk_post(p, tok, args)]
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False, compression="zstd")
    print(f"{out.name}: 글 {len(posts)}개 -> 청크 {len(df)}개 (글당 {len(df) / len(posts):.1f}), "
          f"총 {df.n_tokens.sum():,} 토큰, 청크당 평균 {df.n_tokens.mean():.0f} 토큰")
    print(df.groupby("company").agg(posts=("post_id", "nunique"), chunks=("chunk_id", "count")))


if __name__ == "__main__":
    main()
