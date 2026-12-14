"""
교차 채점: 서로 다른 모델 계열의 채점자 두 명(Claude, GPT)이 같은 (질문, 글) 쌍을 따로 채점하고,
의견이 다른 쌍만 서로의 근거를 보고 다시 판단해 합의 등급을 만든다. (절차: docs/eval_process.md)

GPT 쪽은 Codex CLI 로 호출한다 (ChatGPT 로그인, 기본 모델 gpt-6.2-astra, 추론 강도 high).
  - codex exec 비대화 모드, 읽기 전용 샌드박스, 작업 폴더는 experiments/eval_process/raw/ 아래 임시 폴더
  - 채점 항목은 프롬프트 안에 직접 넣는다. Codex 가 프로젝트 파일을 읽을 필요가 없다.
  - 프롬프트, 최종 응답, 이벤트 로그(JSONL, 토큰 사용량 포함)를 모두 raw/ 에 남긴다.

명령
  round1  --batches data/grading/batch_*.jsonl --tag v1
          GPT 가 각 묶음을 독립적으로 채점한다 -> experiments/eval_process/gpt_round1_<tag>/out_XX.jsonl
  agree   --claude data/grading --gpt experiments/eval_process/gpt_round1_v1
          일치율, Cohen's kappa, 가중 kappa(이차), 혼동 행렬. 불일치 목록을 disagreements_<tag>.jsonl 로 저장
  round2  --tag v1
          불일치 쌍만 GPT 에게 Claude 의 등급·이유를 보여주고 다시 판단하게 한다 -> gpt_round2_<tag>.jsonl
          (Claude 쪽 재판단은 Claude 세션이 같은 형식으로 claude_round2_<tag>.jsonl 에 쓴다)
  final   --tag v1 --out data/qrels_v2_consensus.jsonl
          합의 등급 파일을 만든다. 상태: agreed(1차 일치) / converged(2차에서 같아짐) / unresolved(낮은 등급을 임시 사용)
"""

import argparse
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
EP = ROOT / "experiments" / "eval_process"
RAW = EP / "raw"
MODEL, EFFORT = "gpt-6.2-astra", "high"

RUBRIC = """Rubric (judge the post's usefulness for answering this question):
- 2 = directly helps: the post deals with the same or a closely similar problem AND gives a concrete solution/approach the asker could apply.
- 1 = related topic, partially useful (same area or one aspect of the problem, or a product announcement/overview without a concrete transferable approach).
- 0 = not useful for this question (different problem, only shares surface keywords).
Be consistent and strict about 2: being on the same broad topic is not enough. Base the grade on title + best_chunk + post_head; do not browse the web."""

RUBRIC_V1 = RUBRIC


def load_rubric(path=None):
    """채점 기준 문장. path 가 없으면 v1(위 RUBRIC). 있으면 그 마크다운의 RUBRIC_PROMPT_START~END 블록(예: docs/rubric_v2.md)."""
    if not path:
        return RUBRIC_V1
    t = Path(path).read_text()
    return t.split("<!-- RUBRIC_PROMPT_START -->")[1].split("<!-- RUBRIC_PROMPT_END -->")[0].strip()


ROUND1_TEMPLATE = """You are grading search results for an information-retrieval evaluation.
Each item below is one (question, candidate post) pair: pair_id, q (a developer's question, Korean or English), company, title, best_chunk (the passage of the post that best matched the question; up to two passages separated by ---), post_head (first ~600 characters of the post).
Candidates for the same question are shuffled. You are NOT told which search system found them, their rank, or which one was the intended answer. Ignore company names and language when judging (a post in a different language from the question can still be a 2).

{rubric}

Do not run any commands or read any files; everything you need is in this message.
Return JSON matching the schema: {"grades": [{"pair_id": ..., "grade": 0|1|2, "reason": "<one short Korean sentence, max ~80 chars>"}]} with exactly one entry per item, same pair_id strings.

Items (JSON lines):
"""

ROUND2_TEMPLATE = """You graded (question, post) pairs for an information-retrieval evaluation. Another grader from a different model family graded the same pairs and disagreed.
For each pair you see the question, the post (title, best_chunk, post_head), YOUR earlier grade and reason, and the OTHER grader's grade and reason.
Re-judge each pair carefully with the same rubric. You may keep your grade or change it; do not change it just to agree. Give a new one-sentence Korean reason that addresses the other grader's argument.

{rubric}

Do not run any commands or read any files; everything you need is in this message.
Return JSON matching the schema: {"grades": [{"pair_id": ..., "grade": 0|1|2, "reason": "..."}]} with exactly one entry per item.

Items (JSON lines):
"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["grades"],
          "properties": {"grades": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["pair_id", "grade", "reason"],
              "properties": {"pair_id": {"type": "string"}, "grade": {"type": "integer", "enum": [0, 1, 2]},
                             "reason": {"type": "string"}}}}}}


def pid(d):
    return f"{d['q_id']}:{d['post_id']}"


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def call_codex(name, prompt, expected_ids, tries=3):
    """Codex 한 번 호출. 프롬프트·응답·이벤트를 raw/<name>.* 로 남기고, 검증된 {pair_id: (grade, reason)} 을 돌려준다."""
    RAW.mkdir(parents=True, exist_ok=True)
    work = RAW / "codex_workdir"            # 읽기 전용 샌드박스의 작업 폴더 (비어 있음)
    work.mkdir(exist_ok=True)
    schema = RAW / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    (RAW / f"{name}.prompt.txt").write_text(prompt)
    for attempt in range(1, tries + 1):
        out = RAW / f"{name}.out.json"
        t0 = time.time()
        r = subprocess.run(["codex", "exec", "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
                            "-s", "read-only", "-C", str(work), "--skip-git-repo-check", "--ephemeral",
                            "--output-schema", str(schema), "-o", str(out), "--json", "-"],
                           input=prompt, capture_output=True, text=True, timeout=3600)
        (RAW / f"{name}.events.attempt{attempt}.jsonl").write_text(r.stdout)
        (RAW / f"{name}.stderr.attempt{attempt}.txt").write_text(r.stderr)
        try:
            grades = json.loads(out.read_text())["grades"]
            got = {g["pair_id"]: (int(g["grade"]), g["reason"].strip()) for g in grades}
            assert len(got) == len(grades), "중복 pair_id"
            assert set(got) == set(expected_ids), f"누락 {len(set(expected_ids) - set(got))}, 엉뚱한 id {len(set(got) - set(expected_ids))}"
            assert all(g in (0, 1, 2) and reason for g, reason in got.values()), "잘못된 등급 또는 빈 이유"
            print(f"  {name}: {len(got)}쌍 OK ({time.time() - t0:.0f}초, 시도 {attempt})", flush=True)
            return got
        except Exception as e:   # 형식이 틀리면 다시 묻는다
            print(f"  {name}: 시도 {attempt} 실패 ({type(e).__name__}: {str(e)[:120]}), rc={r.returncode}", flush=True)
    raise SystemExit(f"{name}: {tries}번 모두 실패. raw/{name}.* 확인")


def item_for_prompt(d):
    return {"pair_id": pid(d), "q": d["q"], "company": d["company"], "title": d["title"],
            "best_chunk": d["best_chunk"], "post_head": d["post_head"]}


def round1(batches, tag, limit=0, rubric=None):
    out_dir = EP / f"gpt_round1_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in batches:
        items = read_jsonl(b)[:limit] if limit else read_jsonl(b)
        name = f"round1_{tag}_{Path(b).stem}" + (f"_first{limit}" if limit else "")
        dest = out_dir / (Path(b).stem.replace("batch", "out") + (f"_first{limit}" if limit else "") + ".jsonl")
        if dest.exists():
            print(f"  {dest.name} 이미 있음, 건너뜀")
            continue
        prompt = ROUND1_TEMPLATE.replace("{rubric}", load_rubric(rubric)) + "\n".join(json.dumps(item_for_prompt(d), ensure_ascii=False) for d in items)
        got = call_codex(name, prompt, [pid(d) for d in items])
        with dest.open("w") as f:
            for d in items:
                g, reason = got[pid(d)]
                f.write(json.dumps({"q_id": d["q_id"], "post_id": d["post_id"], "grade": g, "reason": reason},
                                   ensure_ascii=False) + "\n")


def load_grades(folder):
    return {pid(d): d for f in sorted(glob.glob(f"{folder}/out_*.jsonl")) for d in read_jsonl(f)}


def kappa(a, b, weights=None, k=3):
    a, b = np.asarray(a), np.asarray(b)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.zeros((k, k)) if weights is None else None
    if weights is None:
        W = 1 - np.eye(k)
    else:   # quadratic
        W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    return 1 - (W * O).sum() / (W * E).sum(), O


def agree(claude_dir, gpt_dir, tag):
    c, g = load_grades(claude_dir), load_grades(gpt_dir)
    ids = sorted(set(c) & set(g))
    assert ids, "겹치는 쌍이 없다"
    a = [c[i]["grade"] for i in ids]
    b = [g[i]["grade"] for i in ids]
    k, O = kappa(a, b)
    kw, _ = kappa(a, b, weights="quadratic")
    exact = float(np.mean(np.array(a) == np.array(b)))
    res = {"tag": tag, "n_pairs": len(ids), "exact_agreement": round(exact, 4), "cohen_kappa": round(float(k), 4),
           "quadratic_weighted_kappa": round(float(kw), 4),
           "confusion_rows_claude_cols_gpt": O.astype(int).tolist(),
           "claude_grade_counts": np.bincount(a, minlength=3).tolist(), "gpt_grade_counts": np.bincount(b, minlength=3).tolist()}
    (EP / f"agreement_{tag}.json").write_text(json.dumps(res, indent=2))
    with (EP / f"disagreements_{tag}.jsonl").open("w") as f:
        for i in ids:
            if c[i]["grade"] != g[i]["grade"]:
                f.write(json.dumps({"pair_id": i, "q_id": c[i]["q_id"], "post_id": c[i]["post_id"],
                                    "claude_grade": c[i]["grade"], "claude_reason": c[i]["reason"],
                                    "gpt_grade": g[i]["grade"], "gpt_reason": g[i]["reason"]}, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2))
    print("혼동 행렬 (행 Claude 0/1/2, 열 GPT 0/1/2):")
    for r_, row in enumerate(O.astype(int)):
        print(f"  {r_}: {row.tolist()}")


def round2_items(tag, batches_glob, me):
    """불일치 쌍에 대해 채점자 me('gpt' 또는 'claude') 관점의 2차 프롬프트 항목을 만든다."""
    src = {pid(d): d for f in glob.glob(batches_glob) for d in read_jsonl(f)}
    other = "claude" if me == "gpt" else "gpt"
    items = []
    for d in read_jsonl(EP / f"disagreements_{tag}.jsonl"):
        s = src[d["pair_id"]]
        items.append({**item_for_prompt(s), "your_grade": d[f"{me}_grade"], "your_reason": d[f"{me}_reason"],
                      "other_grade": d[f"{other}_grade"], "other_reason": d[f"{other}_reason"]})
    return items


def round2(tag, batches_glob, chunk=60, rubric=None):
    items = round2_items(tag, batches_glob, "gpt")
    dest = EP / f"gpt_round2_{tag}.jsonl"
    done = {d["pair_id"] for d in read_jsonl(dest)} if dest.exists() else set()
    todo = [x for x in items if x["pair_id"] not in done]
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        prompt = ROUND2_TEMPLATE.replace("{rubric}", load_rubric(rubric)) + "\n".join(json.dumps(x, ensure_ascii=False) for x in part)
        got = call_codex(f"round2_{tag}_part{(len(done) + i) // chunk:02d}", prompt, [x["pair_id"] for x in part])
        with dest.open("a") as f:
            for x in part:
                g, reason = got[x["pair_id"]]
                f.write(json.dumps({"pair_id": x["pair_id"], "grade": g, "reason": reason}, ensure_ascii=False) + "\n")
    # Claude 쪽 2차 입력도 같은 형식으로 저장해 둔다 (Claude 세션이 이 파일을 읽고 claude_round2_<tag>.jsonl 을 쓴다)
    with (EP / f"claude_round2_input_{tag}.jsonl").open("w") as f:
        for x in round2_items(tag, batches_glob, "claude"):
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def final(tag, claude_dir, gpt_dir, out):
    c, g = load_grades(claude_dir), load_grades(gpt_dir)
    g2 = {d["pair_id"]: d for d in read_jsonl(EP / f"gpt_round2_{tag}.jsonl")} if (EP / f"gpt_round2_{tag}.jsonl").exists() else {}
    c2 = {d["pair_id"]: d for d in read_jsonl(EP / f"claude_round2_{tag}.jsonl")} if (EP / f"claude_round2_{tag}.jsonl").exists() else {}
    stats = {"agreed": 0, "converged": 0, "unresolved": 0}
    with Path(out).open("w") as f:
        for i in sorted(set(c) & set(g), key=lambda s: (int(s.split(":")[0]), s)):
            rec = {"q_id": c[i]["q_id"], "post_id": c[i]["post_id"],
                   "claude_grade": c[i]["grade"], "claude_reason": c[i]["reason"],
                   "gpt_grade": g[i]["grade"], "gpt_reason": g[i]["reason"]}
            if c[i]["grade"] == g[i]["grade"]:
                rec.update(final_grade=c[i]["grade"], status="agreed")
            else:
                assert i in g2 and i in c2, f"2차 판단 없음: {i}"
                rec.update(claude_round2_grade=c2[i]["grade"], claude_round2_reason=c2[i]["reason"],
                           gpt_round2_grade=g2[i]["grade"], gpt_round2_reason=g2[i]["reason"])
                if c2[i]["grade"] == g2[i]["grade"]:
                    rec.update(final_grade=c2[i]["grade"], status="converged")
                else:
                    rec.update(final_grade=min(c2[i]["grade"], g2[i]["grade"]), status="unresolved")
            stats[rec["status"]] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{out}: {stats}")


# ---------- 추가 합의 라운드 (unresolved 쌍만, 같은 기준으로 반복) ----------
# 상태 파일 한 줄 = {pair_id, q_id, post_id, claude_grade, claude_reason, gpt_grade, gpt_reason} (각 채점자의 마지막 판단)
# 라운드 k: 각자에게 자기 마지막 판단과 상대의 마지막 판단을 보여주고 최종 등급·이유를 다시 받는다.
#   GPT: Codex 로 실행 -> experiments/eval_process/gpt_<tag>_r<k>.jsonl
#   Claude: claude_<tag>_r<k>_input.jsonl 을 Claude 세션(하위 에이전트)이 읽고 claude_<tag>_r<k>.jsonl 을 쓴다
# merge: 같아진 쌍은 해결, 다르면 다음 라운드 상태로 넘긴다.

def state_from_consensus(qrels_file, out):
    """합의 파일의 unresolved 쌍으로 첫 상태를 만든다 (마지막 판단 = 2차 판단)."""
    with Path(out).open("w") as f:
        for d in read_jsonl(qrels_file):
            if d["status"] == "unresolved":
                f.write(json.dumps({"pair_id": pid(d), "q_id": d["q_id"], "post_id": d["post_id"],
                                    "claude_grade": d["claude_round2_grade"], "claude_reason": d["claude_round2_reason"],
                                    "gpt_grade": d["gpt_round2_grade"], "gpt_reason": d["gpt_round2_reason"]},
                                   ensure_ascii=False) + "\n")
    print(f"{out}: {sum(1 for _ in Path(out).open())}쌍")


def round_k_items(state, batches_glob, me):
    src = {pid(d): d for f in glob.glob(batches_glob) for d in read_jsonl(f)}
    other = "claude" if me == "gpt" else "gpt"
    return [{**item_for_prompt(src[d["pair_id"]]), "your_grade": d[f"{me}_grade"], "your_reason": d[f"{me}_reason"],
             "other_grade": d[f"{other}_grade"], "other_reason": d[f"{other}_reason"]} for d in read_jsonl(state)]


def round_k(state, tag, k, batches_glob, rubric, chunk=60):
    """GPT 쪽 k 라운드 실행 + Claude 쪽 입력 파일 생성."""
    with (EP / f"claude_{tag}_r{k}_input.jsonl").open("w") as f:
        for x in round_k_items(state, batches_glob, "claude"):
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    items = round_k_items(state, batches_glob, "gpt")
    dest = EP / f"gpt_{tag}_r{k}.jsonl"
    done = {d["pair_id"] for d in read_jsonl(dest)} if dest.exists() else set()
    todo = [x for x in items if x["pair_id"] not in done]
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        prompt = ROUND2_TEMPLATE.replace("{rubric}", load_rubric(rubric)) + "\n".join(json.dumps(x, ensure_ascii=False) for x in part)
        got = call_codex(f"{tag}_r{k}_part{(len(done) + i) // chunk:02d}", prompt, [x["pair_id"] for x in part])
        with dest.open("a") as f:
            for x in part:
                g, reason = got[x["pair_id"]]
                f.write(json.dumps({"pair_id": x["pair_id"], "grade": g, "reason": reason}, ensure_ascii=False) + "\n")


def merge_k(state, tag, k, next_state):
    """k 라운드 결과 병합: 해결된 쌍은 resolved 파일로, 남은 쌍은 다음 상태로. 반환: (해결 수, 남은 수)"""
    cur = {d["pair_id"]: d for d in read_jsonl(state)}
    g = {d["pair_id"]: d for d in read_jsonl(EP / f"gpt_{tag}_r{k}.jsonl")}
    c = {d["pair_id"]: d for d in read_jsonl(EP / f"claude_{tag}_r{k}.jsonl")}
    assert set(g) == set(cur) == set(c), "라운드 출력의 쌍 집합이 상태와 다르다"
    resolved, left = [], []
    for i, d in cur.items():
        nd = {**d, "claude_grade": c[i]["grade"], "claude_reason": c[i]["reason"],
              "gpt_grade": g[i]["grade"], "gpt_reason": g[i]["reason"], "round": k}
        (resolved if nd["claude_grade"] == nd["gpt_grade"] else left).append(nd)
    with (EP / f"{tag}_r{k}_resolved.jsonl").open("w") as f:
        for d in resolved:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with Path(next_state).open("w") as f:
        for d in left:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"라운드 {k}: 해결 {len(resolved)}, 남음 {len(left)}")
    return len(resolved), len(left)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["round1", "agree", "round2", "final", "state", "roundk", "mergek"])
    ap.add_argument("--state", help="state/roundk/mergek: 상태 파일")
    ap.add_argument("--next-state", help="mergek: 다음 상태 파일")
    ap.add_argument("--k", type=int, default=3, help="roundk/mergek: 라운드 번호")
    ap.add_argument("--qrels-in", help="state: unresolved 를 뽑을 합의 파일")
    ap.add_argument("--batches", nargs="*", default=[])
    ap.add_argument("--batches-glob", default="data/grading/batch_*.jsonl")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--claude", default="data/grading")
    ap.add_argument("--gpt", default="")
    ap.add_argument("--out", default="data/qrels_v2_consensus.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 묶음마다 앞 N쌍만")
    ap.add_argument("--rubric", help="채점 기준 마크다운 (예: docs/rubric_v2.md). 생략하면 v1")
    a = ap.parse_args()
    gpt_dir = a.gpt or str(EP / f"gpt_round1_{a.tag}")
    if a.cmd == "round1":
        round1(a.batches, a.tag, a.limit, a.rubric)
    elif a.cmd == "agree":
        agree(a.claude, gpt_dir, a.tag)
    elif a.cmd == "round2":
        round2(a.tag, a.batches_glob, rubric=a.rubric)
    elif a.cmd == "final":
        final(a.tag, a.claude, gpt_dir, a.out)
    elif a.cmd == "state":
        state_from_consensus(a.qrels_in, a.state)
    elif a.cmd == "roundk":
        round_k(a.state, a.tag, a.k, a.batches_glob, a.rubric)
    else:
        merge_k(a.state, a.tag, a.k, a.next_state)
