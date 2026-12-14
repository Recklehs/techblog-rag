"""
2-5단계: 풀링 평가 (TREC 방식). GPU 불필요, Mac MPS/CPU로 충분.

왜 필요한가 (결정 기록 D-006)
  기존 평가(evaluate.py)는 질문마다 정답 글이 하나뿐이다. 다른 회사의 같은 주제 글이
  더 좋은 답이어도 오답으로 집계된다(예: CDC 질문). 그래서 검색 결과로 나온 글들에
  직접 등급을 매겨 다시 채점한다.

등급 기준 (채점자는 어느 모델·설정이 몇 위로 가져왔는지 모른다)
  2 = 비슷한 문제와 구체적인 해결책이 있어 질문에 직접 도움이 됨
  1 = 관련 주제라 일부 참고가 됨
  0 = 도움이 안 됨

명령
  pool    : 질문별 상위 10개 글 + 원래 정답 글로 풀을 만든다.
            질문 벡터는 data/qvec_<name>.npy 를 다시 쓴다(청크 설정과 무관하므로 모든 설정이 같은 질문 벡터를 쓴다).
            기준선(--chunks 없음)은 채점 묶음 data/grading/batch_XX.jsonl 도 만든다(D-006 때 사용).
            청크 설정(--chunks TAG)은 아직 등급이 없는 글의 "가장 잘 맞는 청크"만 풀 파일에 담는다.
  batches : (청크 실험용) 여러 설정의 풀에서 아직 등급이 없는 (질문, 글) 쌍을 모아 중복 없이
            data/grading_new/batch_XX.jsonl 로 만든다. 채점 결과는 같은 폴더의 out_XX.jsonl.
  score   : 지금까지 매긴 모든 등급(data/grading/out_*, data/grading_new/out_*)으로 채점한다.
            - 같은 등급 집합으로 모든 설정을 채점해야 비교할 수 있다. 그래서 새 설정을 채점한 뒤에는
              기준선도 다시 score 한다(이상적 순서와 R@10 분모가 등급 집합 전체에서 계산되기 때문).
            - nDCG@10 : 등급을 반영한 순위 품질 (이득 2^등급-1)
            - P@5     : 상위 5개 중 도움 되는 글 비율 (등급>=1, 등급=2 따로)
            - R@10    : 등급 2 글 중 상위 10개에 들어온 비율
            - MRR@10  : 처음 나온 등급 2 글 순위의 역수
            등급이 없는 글은 0점으로 본다. 그래서 채점된 글을 만든 모델·설정끼리 비교할 때만 공정하다.

사용법
  python pooled_eval.py pool                                   # 기준선, 두 모델 (D-006)
  python pooled_eval.py score
  python pooled_eval.py pool --chunks s256o0 --names qwen8b    # 청크 실험 (RunPod 에서)
  python pooled_eval.py batches --tags s256o0 s512o0 ...       # 새로 채점할 쌍 모으기 (Mac)
  python pooled_eval.py score --chunks s256o0 --names qwen8b
  (Python 3.12 + requirements-gpu.txt 환경. eval_per_question.py 설명 참고)
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from embed import DATA, DIM, MODELS, chunks_path, suffix
from evaluate import post_ranking

TOP = 10
NAMES = ("qwen8b", "bgem3")
GRADE_DIR = DATA / "grading"          # 기준선 풀 (D-006)
NEW_GRADE_DIR = DATA / "grading_new"  # 청크 실험에서 새로 나온 쌍
QUESTIONS_PER_BATCH = 8
CHUNK_CHARS, HEAD_CHARS = 1200, 600   # 채점자에게 보여줄 길이 (가장 잘 맞는 청크, 글 앞부분)
GROUPS = {"all": lambda r: True,
          "ko_question": lambda r: r["lang"] == "ko",
          "en_question": lambda r: r["lang"] == "en",
          "cross_lang": lambda r: r["cross_lang"]}
METRICS = ["ndcg@10", "p@5_rel", "p@5_high", "r@10_high", "mrr@10_high"]


def load_rows():
    return [json.loads(l) for l in (DATA / "eval_questions.jsonl").open() if l.strip()]


def query_vectors(name, rows):
    """질문 벡터. 한 번 계산하면 data/qvec_<name>.npy 에 저장해 다시 쓴다."""
    path = DATA / f"qvec_{name}.npy"
    if path.exists():
        return np.load(path)
    import torch
    from sentence_transformers import SentenceTransformer
    from embed import device
    dev = device()
    m = SentenceTransformer(MODELS[name]["id"], device=dev,
                            model_kwargs={"torch_dtype": torch.float32 if dev == "cpu" else torch.float16})
    v = m.encode([MODELS[name]["query_prefix"] + r["q"] for r in rows], batch_size=8,
                 convert_to_numpy=True).astype(np.float32)[:, :DIM]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.save(path, v)
    return v


def post_heads():
    heads = {}
    with (DATA / "posts.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            heads[p["id"]] = p["text"][:HEAD_CHARS]
    return heads


def load_grades(qrels_file=None):
    """지금까지 매긴 모든 등급: {q_id: {post_id: {"grade", "reason"}}}. 같은 쌍이 두 번 나오면 오류.
    qrels_file 을 주면 그 파일만 쓴다(교차 채점 합의 파일은 final_grade 를 등급으로 쓴다, D-009)."""
    grades = {}
    if qrels_file:
        for line in Path(qrels_file).open():
            if line.strip():
                d = json.loads(line)
                g = d["final_grade"] if "final_grade" in d else d["grade"]
                grades.setdefault(int(d["q_id"]), {})[d["post_id"]] = {"grade": g, "reason": d.get("status", d.get("reason", ""))}
        return grades
    for f in sorted(GRADE_DIR.glob("out_*.jsonl")) + sorted(NEW_GRADE_DIR.glob("out_*.jsonl")):
        for line in f.open():
            if line.strip():
                d = json.loads(line)
                q = grades.setdefault(int(d["q_id"]), {})
                assert d["post_id"] not in q, f"중복 등급: {d['q_id']} {d['post_id']} ({f.name})"
                assert d["grade"] in (0, 1, 2) and str(d.get("reason", "")).strip(), f"잘못된 등급: {d}"
                q[d["post_id"]] = {"grade": d["grade"], "reason": d["reason"]}
    return grades


def build_pool(tag, names, limit):
    rows = load_rows()
    sfx = suffix(tag)
    chunks = pd.read_parquet(chunks_path(tag), columns=["post_id", "company", "title", "text"])
    if limit:
        chunks = chunks.head(limit)
    post_ids = chunks.post_id.to_numpy()
    known = load_grades() if tag else {}

    runs = {n: {} for n in names}            # 모델별 질문별 상위 10개 글 (순위 순)
    best = {}                                # (q_id, post_id) -> 가장 잘 맞는 청크 문장들 (중복 제거)
    for name in names:
        qv = query_vectors(name, rows)
        emb = np.load(DATA / f"emb_{name}{sfx}.npy").astype(np.float32)
        assert len(emb) == len(chunks), f"청크 {len(chunks)}개와 벡터 {len(emb)}개가 다르다 (--chunks/--limit 확인)"
        S = emb @ qv.T
        for i, r in enumerate(rows):
            ranked = post_ranking(S[:, i], post_ids)[:TOP]
            runs[name][i] = ranked
            for pid in set(ranked) | {r["post_id"]}:
                if pid in known.get(i, {}):
                    continue                                  # 이미 등급이 있으면 청크 문장이 필요 없다
                idx = np.flatnonzero(post_ids == pid)
                if not len(idx):                              # --limit 시험에서 정답 글이 범위 밖인 경우
                    continue
                text = chunks.text.iat[idx[np.argmax(S[idx, i])]]
                best.setdefault((i, pid), [])
                if text not in best[(i, pid)]:
                    best[(i, pid)].append(text)

    pool = []
    for i, r in enumerate(rows):
        pids = sorted(set().union(*(runs[n][i] for n in names)) | {r["post_id"]})
        item = {"q_id": i, "q": r["q"], "lang": r["lang"], "cross_lang": r["cross_lang"],
                "gold": r["post_id"], "posts": pids,
                "found_by": {p: [n for n in names if p in runs[n][i]] for p in pids}}
        if tag:
            item["unjudged_best_chunks"] = {p: best[(i, p)] for p in pids if (i, p) in best}
        pool.append(item)
    with (DATA / f"pool{sfx}.jsonl").open("w") as f:
        for p in pool:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (DATA / f"pool_runs{sfx}.json").write_text(json.dumps(runs, ensure_ascii=False))

    sizes = [len(p["posts"]) for p in pool]
    msg = f"풀{sfx}: 질문 {len(pool)}개, (질문, 글) 쌍 {sum(sizes)}개, 질문당 평균 {np.mean(sizes):.1f}"
    if tag:
        msg += f", 등급 없는 쌍 {sum(len(p['unjudged_best_chunks']) for p in pool)}개"
    else:
        write_batches(GRADE_DIR, [(p["q_id"], p["q"], pid, best[(p["q_id"], pid)]) for p in pool for pid in p["posts"]])
    print(msg)


def write_batches(folder: Path, pairs):
    """채점 묶음: 모델·순위·정답 여부를 빼고, 질문 안에서 순서를 섞는다. pairs = [(q_id, q, post_id, [청크 문장])]"""
    meta = (pd.read_parquet(chunks_path(), columns=["post_id", "company", "title"])
            .drop_duplicates("post_id").set_index("post_id"))
    heads = post_heads()
    folder.mkdir(exist_ok=True)
    by_q = {}
    for q_id, q, pid, texts in pairs:
        by_q.setdefault(q_id, (q, []))[1].append((pid, texts))
    rng = random.Random(20261128)
    qids = sorted(by_q)
    for b in range(0, len(qids), QUESTIONS_PER_BATCH):
        with (folder / f"batch_{b // QUESTIONS_PER_BATCH:02d}.jsonl").open("w") as f:
            for q_id in qids[b:b + QUESTIONS_PER_BATCH]:
                q, cands = by_q[q_id]
                rng.shuffle(cands)
                for pid, texts in cands:
                    m = meta.loc[pid]
                    f.write(json.dumps({"q_id": q_id, "q": q, "post_id": pid, "company": m.company, "title": m.title,
                                        "best_chunk": "\n---\n".join(t[:CHUNK_CHARS] for t in texts[:2]),
                                        "post_head": heads.get(pid, "")}, ensure_ascii=False) + "\n")
    print(f"채점 묶음 {folder}: 쌍 {len(pairs)}개, 묶음 {(len(qids) + QUESTIONS_PER_BATCH - 1) // QUESTIONS_PER_BATCH}개")


def build_new_batches(tags):
    """여러 청크 설정의 풀에서 등급 없는 쌍을 모아 중복 없이 한 번에 채점 묶음으로 만든다."""
    assert not list(NEW_GRADE_DIR.glob("out_*.jsonl")), f"{NEW_GRADE_DIR} 에 채점 결과가 이미 있다. 덮어쓰지 않는다"
    known, rows = load_grades(), load_rows()
    merged = {}
    for tag in tags:
        for line in (DATA / f"pool{suffix(tag)}.jsonl").open():
            p = json.loads(line)
            for pid, texts in p["unjudged_best_chunks"].items():
                if pid in known.get(p["q_id"], {}):
                    continue
                cur = merged.setdefault((p["q_id"], pid), [])
                cur += [t for t in texts if t not in cur]
    write_batches(NEW_GRADE_DIR, [(q, rows[q]["q"], pid, texts) for (q, pid), texts in sorted(merged.items())])


# ---------- 채점 ----------

def ndcg(grades_ranked, all_grades, k=TOP):
    gain = lambda g: (2 ** g) - 1
    dcg = sum(gain(g) / np.log2(r + 2) for r, g in enumerate(grades_ranked[:k]))
    ideal = sorted(all_grades, reverse=True)[:k]
    idcg = sum(gain(g) / np.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None


def bootstrap_ci(values, n_boot=10000, seed=0, alpha=0.05):
    """질문 단위 재표집(bootstrap) 평균의 95% 신뢰구간. values: 질문별 값(또는 두 설정의 질문별 차이).
    80문항처럼 작은 평가셋에서 차이가 우연인지 가늠하는 데 쓴다. 반환: (평균, 하한, 상한)"""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def per_question(ranked, qrel):
    g = [qrel.get(p, 0) for p in ranked]              # 등급 없는 글은 0
    n2 = sum(1 for v in qrel.values() if v == 2)
    first2 = next((r + 1 for r, v in enumerate(g) if v == 2), 0)
    return {"ndcg@10": ndcg(g, list(qrel.values())),
            "p@5_rel": sum(v >= 1 for v in g[:5]) / 5,
            "p@5_high": sum(v == 2 for v in g[:5]) / 5,
            "r@10_high": (sum(v == 2 for v in g) / n2) if n2 else None,
            "mrr@10_high": 1 / first2 if first2 else 0.0}


def score(tag, names, qrels_file=None):
    rows = load_rows()
    sfx = suffix(tag)
    qtag = Path(qrels_file).stem.replace("qrels_", "") if qrels_file else ""   # 결과 파일에 등급 버전을 붙인다
    qrels = load_grades(qrels_file)
    pool = [json.loads(l) for l in (DATA / f"pool{sfx}.jsonl").open()]
    missing = [(p["q_id"], pid) for p in pool for pid in p["posts"] if pid not in qrels.get(p["q_id"], {})]
    assert not missing, f"등급 없는 쌍 {len(missing)}개 (batches 로 채점 묶음을 만들어 채점할 것): {missing[:5]}"
    if not tag and not qrels_file:   # 기준선 풀의 등급 파일 (D-006). 새 설정 등급은 grading_new 에 따로 남는다
        with (DATA / "qrels.jsonl").open("w") as f:
            for p in pool:
                for pid in p["posts"]:
                    d = qrels[p["q_id"]][pid]
                    f.write(json.dumps({"q_id": p["q_id"], "post_id": pid, "grade": d["grade"],
                                        "reason": d["reason"]}, ensure_ascii=False) + "\n")
    grade = {q: {pid: d["grade"] for pid, d in v.items()} for q, v in qrels.items()}
    n_graded = sum(len(v) for v in grade.values())

    runs = json.loads((DATA / f"pool_runs{sfx}.json").read_text())
    names = [n for n in names if n in runs]
    per = {n: {int(q): per_question(r, grade[int(q)]) for q, r in runs[n].items()} for n in names}
    res = {}
    for n in names:
        res[n] = {}
        for g, f in GROUPS.items():
            idx = [i for i, r in enumerate(rows) if f(r)]
            res[n][g] = {m: float(np.mean([per[n][i][m] for i in idx if per[n][i][m] is not None])) for m in METRICS}
            res[n][g]["n"] = len(idx)
        (DATA / f"eval_pooled_{n}{sfx}{'_' + qtag if qtag else ''}.json").write_text(json.dumps(
            {"chunks": tag or "baseline", "qrels": qrels_file or "data/grading + data/grading_new (Claude)",
             "graded_pairs_used": n_graded, "summary": res[n], "per_question": per[n]},
            ensure_ascii=False, indent=2))
    print(f"\n[{tag or 'baseline'}] 등급 {qrels_file or 'Claude 채점'} {n_graded}쌍")
    print(f"{'group':12s} {'metric':12s} " + " ".join(f"{n:>8s}" for n in names))
    for g in GROUPS:
        for m in METRICS:
            print(f"{g:12s} {m:12s} " + " ".join(f"{res[n][g][m]:8.3f}" for n in names))

    gold_not2 = [(p["q_id"], grade[p["q_id"]][p["gold"]]) for p in pool if grade[p["q_id"]][p["gold"]] != 2]
    for n in names:
        m, lo, hi = bootstrap_ci([per[n][i]["ndcg@10"] for i in range(len(rows))])
        print(f"{n} nDCG@10 {m:.3f} (95% CI {lo:.3f}~{hi:.3f}, 질문 단위 bootstrap 10,000회)")
    if len(names) == 2:
        a, b = names
        m, lo, hi = bootstrap_ci([per[a][i]["ndcg@10"] - per[b][i]["ndcg@10"] for i in range(len(rows))])
        print(f"{a} - {b} nDCG@10 차이 {m:+.3f} (95% CI {lo:+.3f}~{hi:+.3f})")
    print(f"\n원래 정답 글이 2점이 아닌 질문: {len(gold_not2)}개 {gold_not2}")
    for n in names:
        old_hit = {i: r["post_id"] in runs[n][str(i)] for i, r in enumerate(rows)}
        new_hit = {i: per[n][i]["mrr@10_high"] > 0 for i in range(len(rows))}
        rescued = [i for i in new_hit if new_hit[i] and not old_hit[i]]
        lost = [i for i in new_hit if not new_hit[i] and old_hit[i]]
        print(f"{n}: 단일 정답으로는 10위 밖이었지만 등급 2 글을 10위 안에 찾은 질문 {len(rescued)}개 {rescued}, "
              f"반대 {len(lost)}개 {lost}")
    if not tag and not qrels_file and not (DATA / "qrels_spotcheck.csv").exists():   # 사용자가 채우는 중일 수 있어 덮어쓰지 않는다
        spotcheck(rows, qrels)


def spotcheck(rows, qrels, n_per_grade=10):
    """사용자 점검용 30쌍: 등급별 10쌍씩, 등급마다 서로 다른 질문에서 뽑는다. user_grade 칸은 비워 둔다."""
    meta = (pd.read_parquet(chunks_path(), columns=["post_id", "company", "title", "url"])
            .drop_duplicates("post_id").set_index("post_id"))
    rng = random.Random(7)
    picked = []
    for g in (2, 1, 0):
        cands = [(q, pid) for q, v in qrels.items() for pid, d in v.items() if d["grade"] == g]
        rng.shuffle(cands)
        used = set()
        for q, pid in cands:                         # 한 질문에서 등급마다 하나만
            if q not in used:
                used.add(q)
                picked.append((q, pid))
            if len(used) == n_per_grade:
                break
    rng.shuffle(picked)                              # 등급 순서가 드러나지 않게 섞는다
    out = [{"q_id": q, "question": rows[q]["q"], "company": meta.loc[pid].company, "post_title": meta.loc[pid].title,
            "url": meta.loc[pid].url, "grade": qrels[q][pid]["grade"], "reason": qrels[q][pid]["reason"],
            "user_grade": ""} for q, pid in picked]
    pd.DataFrame(out).to_csv(DATA / "qrels_spotcheck.csv", index=False, encoding="utf-8-sig")  # 엑셀에서 한글 안 깨지게
    print(f"점검용 시트: {DATA / 'qrels_spotcheck.csv'} ({len(out)}쌍)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "batches", "score"])
    ap.add_argument("--chunks", default="", help="청크 설정 이름표 (예: s256o0). 생략하면 기준선")
    ap.add_argument("--names", nargs="+", choices=NAMES, default=list(NAMES))
    ap.add_argument("--tags", nargs="+", default=[], help="batches: 새 쌍을 모을 청크 설정들")
    ap.add_argument("--limit", type=int, default=0, help="시험용: embed.py --limit 과 같은 앞 N개 청크만")
    ap.add_argument("--qrels", help="score: 이 등급 파일로 채점 (예: data/qrels_v2_consensus.jsonl)")
    a = ap.parse_args()
    if a.cmd == "pool":
        build_pool(a.chunks, a.names, a.limit)
    elif a.cmd == "batches":
        build_new_batches(a.tags)
    else:
        score(a.chunks, a.names, a.qrels)
