# 평가 채점 표준 절차: 교차 채점과 합의

결정 기록: `docs/decisions.md` D-006(풀링 평가), D-009(이 절차 도입). 스크립트: `pooled_eval.py`, `cross_grade.py`.

## 1. 왜 서로 다른 모델 계열의 채점자 두 명인가
- 검색 결과가 질문에 도움이 되는지는 사람이 매기는 게 가장 좋지만, 1,000쌍이 넘으면 비용이 크다. 그래서 LLM 이 채점한다.
- LLM 채점자 한 명은 그 모델의 습관(엄격함, 특정 표현에 끌림)이 그대로 점수에 들어간다. 특히 평가 질문을 쓴 것도 Claude 라서, Claude 만 채점하면 "질문을 쓴 의도"와 비슷하게 판단하는 편향이 생길 수 있다.
- 그래서 다른 계열인 GPT 를 두 번째 채점자로 두고, 둘의 일치도를 잰 뒤 의견이 다른 쌍만 서로의 근거를 보고 다시 판단하게 한다. 사람 평가에서 두 명이 따로 채점하고 불일치를 조정하는 방식과 같다.
- 실제로 2026-11-28 첫 적용에서 두 채점자는 등급 기준이 체계적으로 달랐다(GPT 가 더 후함). 한 명만 썼다면 점수의 절대값이 채점자에 따라 크게 달라졌을 것이다(아래 결과).

## 2. 채점 기준 (두 채점자에게 같은 문장을 그대로 준다)

**표준은 v2(`docs/rubric_v2.md`)다** (2026-11-28부터, `cross_grade.py --rubric docs/rubric_v2.md`). v2 는 판단 순서(핵심 문제가 같은가 → 보이는 글에 적용 가능한 구체적 방법이 있는가), 0/1·1/2 경계 규칙, 기준 예시 9개를 담고 있다. 아래는 첫 적용(v1)에 쓴 문장이다.
```
Rubric (judge the post's usefulness for answering this question):
- 2 = directly helps: the post deals with the same or a closely similar problem AND gives a concrete solution/approach the asker could apply.
- 1 = related topic, partially useful (same area or one aspect of the problem, or a product announcement/overview without a concrete transferable approach).
- 0 = not useful for this question (different problem, only shares surface keywords).
Be consistent and strict about 2: being on the same broad topic is not enough. Base the grade on title + best_chunk + post_head; do not browse the web.
```
- 이유는 한국어 한 문장으로 쓰게 한다.

## 3. 눈가림(blinding)
- 채점자가 보는 것: 질문, 회사 이름, 글 제목, 질문과 가장 잘 맞는 청크(최대 1,200자 × 2개), 글 앞부분 600자.
- 숨기는 것: 어느 검색 모델·청크 설정이 가져왔는지, 몇 위였는지, 평가셋의 원래 정답 글인지, 다른 채점자의 1차 등급.
- 같은 질문의 후보들은 순서를 섞는다(시드 고정). 회사 이름과 언어는 판단에 쓰지 말라고 지시한다.
- 두 채점자에게 같은 묶음 파일(`data/grading*/batch_XX.jsonl`)을 그대로 준다.

## 4. 진행 순서
1. **풀 만들기** (`pooled_eval.py pool`): 비교할 검색 결과(모델·설정)마다 질문별 상위 10개 + 원래 정답 글을 모은다.
2. **채점 묶음** (`pool` 이 기준선용으로, `batches` 가 추가 설정용으로 만든다): 아직 등급이 없는 쌍만, 질문 8개 단위로 묶는다.
3. **1차, 독립 채점**
   - Claude: Claude Code 하위 에이전트가 묶음마다 채점해 `out_XX.jsonl` 을 쓴다.
   - GPT: `cross_grade.py round1` 이 Codex CLI 로 묶음마다 채점한다.
   - 두 쪽 모두 출력 검증: 누락·중복·엉뚱한 id 없음, 등급 0/1/2, 이유 비어 있지 않음.
4. **일치도** (`cross_grade.py agree`): 완전 일치율, Cohen's kappa, 이차 가중 kappa, 혼동 행렬. 불일치 목록을 저장한다.
5. **2차, 합의 (불일치 쌍만)** (`cross_grade.py round2`): 각 채점자에게 자기 1차 등급·이유와 상대의 등급·이유를 보여주고 다시 판단하게 한다. "상대에 맞추려고 바꾸지 말고, 고집하려고 유지하지도 말라"고 지시하고, 상대 논거에 답하는 새 이유를 쓰게 한다.
   - GPT 쪽: Codex 로 60쌍씩.
   - Claude 쪽: `claude_round2_input_<tag>.jsonl` 을 하위 에이전트가 읽고 `claude_round2_<tag>.jsonl` 을 쓴다.
6. **최종 등급** (`cross_grade.py final`)
   - `agreed`: 1차에서 같은 등급
   - `converged`: 2차에서 같아진 등급
   - `unresolved`: 2차에서도 다르면 **낮은 등급을 임시로** 쓰고, 두 의견을 모두 기록한다. 사용자 검토용 CSV 를 만든다.
7. **채점** (`pooled_eval.py score --qrels <합의 파일>`): 지표와 질문 단위 bootstrap 95% 신뢰구간. unresolved 를 높은 등급으로 바꿔서도 한 번 계산해 결론이 흔들리는지 본다.

## 5. 지표
- nDCG@10: 등급을 반영한 순위 품질. 이득 2^등급−1, 이상적 순서는 그 질문의 등급 있는 글 전체에서 계산한다.
- P@5: 상위 5개 중 1점 이상 비율, 2점 비율.
- R@10: 2점 글 중 상위 10개에 들어온 비율.
- MRR@10: 처음 나온 2점 글 순위의 역수.
- 등급 없는 글은 0점이다. 그래서 같은 등급 집합으로 채점한 결과끼리만 비교한다. 비교 대상이 늘면 새 쌍을 같은 절차로 채점해 버전을 올린 뒤 모두 다시 채점한다.

## 6. 파일과 버전
| 파일 | 내용 |
|---|---|
| `data/grading/batch_XX.jsonl` | 기준선 풀(1,278쌍) 채점 묶음 (눈가림 입력) |
| `data/grading/out_XX.jsonl` | Claude 1차 등급 |
| `data/qrels_v1_claude.jsonl` | v1, Claude 1차 (= `data/qrels.jsonl`) |
| `data/qrels_v1_gpt.jsonl` | v1, GPT 1차 |
| `data/qrels_v2_consensus.jsonl` | v2, 합의. 한 줄 = `{q_id, post_id, claude_grade, claude_reason, gpt_grade, gpt_reason, (claude_round2_grade, claude_round2_reason, gpt_round2_grade, gpt_round2_reason), final_grade, status}` |
| `data/qrels_v2_unresolved.csv` | 합의 안 된 쌍 (사용자 검토용, `user_grade` 칸) |
| `data/qrels_v2_1_consensus.jsonl` | v2.1 = v2 의 unresolved 322쌍을 기준 v2 로 다시 교차 채점·합의한 버전 (`rubric`, `v2_status`, `v2_final_grade` 필드 추가) |
| `data/qrels_v2_1_unresolved.csv` | v2.1 에서도 합의 안 된 195쌍 |
| `data/qrels_v3_consensus.jsonl` | v3 = v2 + 청크 격자 실험에서 새로 나온 쌍 (같은 절차) |
| `experiments/eval_process/gpt_round1_<tag>/out_XX.jsonl` | GPT 1차 원본 |
| `experiments/eval_process/agreement_<tag>.json` | 일치도 |
| `experiments/eval_process/disagreements_<tag>.jsonl` | 불일치 목록 |
| `experiments/eval_process/{gpt,claude}_round2_<tag>.jsonl` | 2차 판단 |
| `experiments/eval_process/raw/` | Codex 에 보낸 프롬프트, 최종 응답, 이벤트 로그(토큰 사용량 포함), 출력 스키마 |
| `data/eval_pooled_<모델>[_<청크설정>]_<등급버전>.json` | 그 등급 버전으로 낸 점수 |

## 7. 실행 방법
```bash
# GPT 1차 (Codex CLI, ChatGPT 로그인 필요. 3개 동시)
ls data/grading/batch_*.jsonl | xargs -P 3 -I{} python cross_grade.py round1 --batches {} --tag v1
python cross_grade.py agree --tag v1                      # 일치도, 불일치 목록
python cross_grade.py round2 --tag v1                     # GPT 2차 + Claude 2차 입력 파일 생성
#   (Claude 2차: claude_round2_input_v1.jsonl -> claude_round2_v1.jsonl, 하위 에이전트)
python cross_grade.py final --tag v1 --out data/qrels_v2_consensus.jsonl
python pooled_eval.py score --qrels data/qrels_v2_consensus.jsonl
```
- Codex 호출: `codex exec -m gpt-6.2-astra -c model_reasoning_effort="high" -s read-only -C <빈 작업 폴더> --skip-git-repo-check --ephemeral --output-schema <스키마> -o <응답 파일> --json -`. 채점 항목은 프롬프트 안에 넣는다. Codex 는 파일을 읽거나 쓰지 않는다(읽기 전용 샌드박스).
- 사용자가 지정한 이름 "gpt-6.2 astra high" 는 Codex CLI 0.172.0 에서 모델 `gpt-6.2-astra` + 추론 강도 `high` 다.
- 응답 형식이 틀리면 같은 묶음을 최대 3번 다시 묻는다(첫 적용에서는 재시도 0회).
- API 키는 쓰지 않는다(ChatGPT 로그인). 다른 API 키가 필요한 스크립트는 `keys.py` 로 환경변수 → `.env` 순서로 읽는다.

## 8. 첫 적용 결과 (2026-11-28, 기준선 풀 1,278쌍)
**1차 일치도**
- 완전 일치 62.4%, Cohen's kappa 0.44(중간 정도), 이차 가중 kappa 0.66
- 혼동 행렬 (행 Claude, 열 GPT)

| | GPT 0 | GPT 1 | GPT 2 |
|---|---|---|---|
| Claude 0 | 333 | 265 | 19 |
| Claude 1 | 4 | 282 | 186 |
| Claude 2 | 0 | 6 | 183 |
- 불일치는 거의 한 방향이다. GPT 가 한 단계 후하게 매긴 경우가 451건이고 반대는 10건뿐이다. 무작위 잡음이 아니라 "2점의 기준"에 대한 엄격함 차이다. 등급 분포: Claude 617/472/189, GPT 337/553/388 (0/1/2).

**2차 합의 (불일치 480쌍)**
- Claude 는 123건을 바꿨고 그중 105건이 GPT 쪽 등급이다. GPT 는 58건을 바꿨고 그중 54건이 Claude 쪽 등급이다.
- 최종: agreed 798, converged 158, unresolved 322
- unresolved 는 거의 한 단계 차이다: Claude 0 vs GPT 1 195건, Claude 1 vs GPT 2 118건. 나머지 9건 중 7건은 2차에서 서로 자리를 바꾼 경우다(Claude 2, GPT 1).
- v2 최종 등급 분포: 0점 576, 1점 446, 2점 256

**등급 버전에 따른 점수 (Qwen3-8B / bge-m3, 전체 80문항)**

| 등급 | nDCG@10 | P@5(1점 이상) | P@5(2점) | R@10(2점) | MRR@10(2점) | nDCG 차이 (95% CI) |
|---|---|---|---|---|---|---|
| v1 Claude | 0.896 / 0.690 | 0.830 / 0.578 | 0.365 / 0.285 | 0.974 / 0.842 | 0.947 / 0.793 | +0.207 (+0.164~+0.253) |
| v1 GPT | 0.913 / 0.694 | 0.935 / 0.762 | 0.590 / 0.400 | 0.931 / 0.679 | 0.988 / 0.867 | +0.219 (+0.179~+0.260) |
| **v2 합의** | **0.900 / 0.668** | 0.845 / 0.600 | 0.463 / 0.325 | 0.959 / 0.757 | 0.969 / 0.805 | **+0.232 (+0.186~+0.281)** |
| v2, unresolved 를 높은 등급으로 | 0.911 / 0.677 | | | | | +0.233 (+0.191~+0.278) |
- 절대값(특히 P@5, R@10)은 채점자에 따라 크게 달라진다. 하지만 **두 모델의 차이와 순위는 어떤 등급을 써도 같다.** 그래서 이 절차는 절대 점수보다 같은 등급 집합 안의 비교에 쓴다.
- v2 에서 원래 정답 글이 2점이 아닌 질문은 2개다(q39 Shopify Marshal 1부, q67 Cloudflare 에이전트 컴퓨터 글).

**비용·시간**
| 단계 | 시간 | 사용량 |
|---|---|---|
| Claude 1차 (하위 에이전트 10개 동시) | 약 3분 | 약 144만 토큰 |
| GPT 1차 (Codex 10회, 3개 동시) | 약 7분 (묶음당 104~112초) | 입력 약 117만, 출력 약 7.1만 토큰 |
| Claude 2차 (하위 에이전트 4개 동시) | 약 3분 | 약 56만 토큰 |
| GPT 2차 (Codex 8회, 순차) | 약 10분 (60쌍당 73~76초) | 입력 약 58만, 출력 약 3.9만 토큰 |
- GPT 는 ChatGPT 로그인으로 호출해서 호출당 요금이 따로 보이지 않는다. 토큰 수는 Codex 이벤트 로그(`raw/*.events.*.jsonl`)의 `usage` 를 합친 값이다. 입력 토큰에는 Codex 자체 시스템 프롬프트(호출당 약 2.5만)가 포함된다.

## 9. 채점 기준 보정: v2.1 (2026-11-28)
- v1 합의에서 남은 unresolved 322쌍이 거의 모두 한 단계 차이였다. 기준 문장이 모호하다고 보고 `docs/rubric_v2.md` 를 만들었다(판단 순서, 경계 규칙, 1차에서 두 채점자가 똑같이 매긴 쌍에서 고른 기준 예시 9개).
- 322쌍만 v2 기준으로 두 채점자가 다시 **독립** 채점(이전 등급 비공개)하고, 불일치는 같은 2차 합의를 거쳤다. v2 파일은 그대로 두고 결과를 `data/qrels_v2_1_consensus.jsonl` 에 합쳤다(나머지 956쌍은 v2 그대로, `rubric` 필드로 구분).
- 322쌍 1차 일치: 완전 일치 21.4%(69쌍), Cohen's kappa −0.04, 가중 kappa 0.26. 혼동 행렬(행 Claude, 열 GPT): 0 → [38, 133, 37], 1 → [0, 24, 83], 2 → [0, 0, 7]. 이 322쌍은 처음부터 "두 채점자가 갈린 쌍"만 모은 것이라 일치도가 낮게 나오는 것이 당연하다(선택 편향). 그래도 **GPT 가 한 단계 후한 방향은 그대로였다.** 두 채점자 모두 v2 에서 조금 엄격해졌지만(GPT 1→0 38건, 2→1 14건 / Claude 1→0 22건) 서로의 차이는 줄지 않았다.
- 2차 후: 합의 69 + 수렴 58 = **127쌍 해결**, 195쌍은 여전히 unresolved(Claude 0 vs GPT 1 112건, Claude 1 vs GPT 2 76건). 전체 1,278쌍 중 unresolved 는 322(25%) → 195(15%).
- v2.1 등급 분포: 0점 553, 1점 437, 2점 288. Qwen − bge-m3 nDCG@10 **+0.240 (95% CI +0.195~+0.287)**, unresolved 를 높은 등급으로 바꾸면 +0.227. 결론은 그대로다.
- 해석: 기준 문장을 고쳐도 경계 사례에서 두 모델의 엄격함 차이는 남는다. 이 차이는 문장보다 채점자 성향에 가깝다. 그래서 (1) 합의 절차를 유지하고, (2) unresolved 는 낮은 등급을 쓰되 높은 등급으로도 계산해 결론이 흔들리지 않는지 매번 확인한다.
- v2 기준이 무작위 표본에서 일치도를 얼마나 올리는지는 이 322쌍으로는 알 수 없다. 청크 격자 실험의 새 쌍(`qrels_v3`)은 선택되지 않은 표본이라 그 1차 kappa 가 v2 기준의 실제 일치도다.
- 사용량: GPT 입력 약 63만, 출력 약 4.1만 토큰. 사용자 검토 목록: `data/qrels_v2_1_unresolved.csv` (195쌍).

## 10. 추가 합의 라운드: v2.2 (2026-11-28)
- 사용자 결정: 합의 채점은 멈추지 않고 끝까지 진행한다. v2.1 의 unresolved 195쌍에 기준 v2 로 라운드를 더 돌렸다.
- 방식: 라운드마다 각 채점자에게 자기 마지막 등급·이유와 상대의 마지막 등급·이유를 보여주고 최종 등급과 이유를 다시 받는다. "근거가 맞을 때만 바꾸고, 중간값으로 타협하지 말 것"을 지시했다. 새로 해결되는 쌍이 없으면 멈추고, 최대 3라운드(3~5)까지만 한다.
- `cross_grade.py state` (첫 상태) → `roundk` (GPT 실행 + Claude 입력 생성) → Claude 하위 에이전트 → `mergek` (해결/남음 분리) 를 반복한다. 마지막에 `experiments/eval_process/build_v2_2.py` 로 합친다.

| 라운드 | 시작 쌍 | GPT 수정 | Claude 수정 | 해결 | 남음 |
|---|---|---|---|---|---|
| 3 | 195 | 17 | 12 | 26 | 169 |
| 4 | 169 | 7 | 5 | 11 | 158 |
| 5 | 158 | 4 | 4 | 8 | 150 |
- 라운드마다 해결 수가 줄었다(26 → 11 → 8). 남은 150쌍(전체의 12%)은 두 채점자가 근거를 서로 본 뒤에도 각자 판단을 유지한 경우다. Claude 0 vs GPT 1 96건, Claude 1 vs GPT 2 53건, 그 반대 1건.
- `data/qrels_v2_2_consensus.jsonl`: 상태 agreed 867, converged 261(1·2차 + 3~5라운드), unresolved 150. 등급 분포 0점 547, 1점 426, 2점 305. unresolved 는 낮은 등급을 쓰고 `final_grade_high` 에 높은 등급을 남겼다. 높은 등급 버전은 `data/qrels_v2_2_consensus_high.jsonl`.
- 점수 (Qwen3-8B / bge-m3)

| 등급 | nDCG@10 | P@5(1점 이상) | P@5(2점) | R@10(2점) | MRR@10(2점) | nDCG 차이 (95% CI) |
|---|---|---|---|---|---|---|
| v2.2 (낮은 등급) | 0.895 / 0.658 | 0.852 / 0.622 | 0.515 / 0.353 | 0.942 / 0.722 | 0.969 / 0.816 | **+0.237 (+0.191~+0.284)** |
| v2.2 (높은 등급) | 0.895 / 0.666 | 0.885 / 0.677 | 0.555 / 0.388 | 0.919 / 0.685 | 0.975 / 0.835 | +0.229 (+0.184~+0.276) |
- 사용량: GPT 3~5라운드 입력 약 68만, 출력 약 5.0만 토큰.
- 사용자 검토 목록: `data/qrels_v2_2_unresolved.csv` (150쌍, 두 채점자의 마지막 등급·이유, 낮은/높은 점수, `user_grade` 칸).
- **표준 절차로 정함**: 1차 독립 채점 → 2차 합의 → 해결이 0이 될 때까지 최대 3라운드 추가 → 남은 쌍은 낮은 등급 + 높은 등급 민감도 확인. 청크 격자 실험의 새 쌍(v3)도 이 절차를 그대로 따른다.

## 12. 청크 격자 새 쌍: v3 (2026-11-29)
- 916쌍, v2 기준, 같은 절차(1차 → 2차 → 라운드 3~5). 1차 일치 48.3%, κ 0.24, 가중 κ 0.44.
- 최종: agreed 442, converged 237, unresolved 237. 미해결 비율(26%)이 v2.2(12%)보다 높다. 새 쌍은 경계에 있는 글이 많기 때문으로 보인다(이미 채점된 쉬운 쌍은 v2 에 있음).
- 결과 파일: `data/qrels_v3_consensus.jsonl`, `_high.jsonl`, 원자료 `experiments/eval_process/` (gpt_round1_v3/, claude/gpt_v3x_r*.jsonl, v3x_state_r*.jsonl, raw/).
- v3.1 (리랭커 새 쌍 422개): 1차 일치 47.6%, κ 0.21, 가중 κ 0.42 → agreed 201, converged 107(2차 67, 라운드 3~5 에서 26·12·2), unresolved 114. `data/qrels_v3_1_consensus.jsonl`, `experiments/eval_process/build_v3_1.py`, 원자료 `*v3r*`, `*v3rx*`.
- v3.2 (리랭커 v2 새 쌍 77개): 1차 일치 67.5%, κ 0.45, 가중 κ 0.61 → agreed 52, converged 15, unresolved 10. `data/qrels_v3_2_consensus.jsonl`, `experiments/eval_process/build_v3_2.py`, 원자료 `*v3s*`, `*v3sx*`.
- v4 (평가셋 확장, 새 쌍 1,021개): 1차 일치 50.3%, κ 0.27, 가중 κ 0.54 → agreed 514, converged 214(2차 105, 라운드 3~5 에서 62·29·18), unresolved 293. `data/qrels_v4_consensus.jsonl`, `experiments/eval_process/build_v4.py`, `experiments/2026-11-29_eval_v4/`.
- v4.1 (STEP 2 하이브리드 결합 설정 새 쌍 1,437개): 1차 일치 74.2%, κ 0.26, 가중 κ 0.41 → agreed 1,066, converged 182, unresolved 189. `data/qrels_v4_1_consensus.jsonl`, `experiments/eval_process/build_v4_1.py`, 원자료 `*v41*`.
- 같은 교차 채점 절차를 추가 수집 글의 기술/비기술 분류에도 썼다(D-001, `experiments/eval_process/addon_filter/`, κ 0.638).

## 11. 한계
- 두 채점자 모두 LLM 이다. 계열이 달라도 둘 다 같은 방향으로 틀릴 수 있다. 사람 점검(`data/qrels_spotcheck.csv`, `data/qrels_v2_unresolved.csv`)으로 보완한다.
- unresolved 를 낮은 등급으로 두는 것은 보수적인 임시 규칙이다. 결론이 이 규칙에 민감하면(위처럼 높은 등급으로 바꿔 다시 계산해서 확인) 사용자 판단을 받는다.
- 채점자는 글 전체가 아니라 제목, 가장 잘 맞는 청크, 글 앞부분만 본다. 해결책이 글 뒷부분에만 있는 글은 낮게 매겨질 수 있다.
