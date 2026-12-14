# techblog-rag

한국어·영어 기술 블로그 검색(RAG) 파이프라인의 **수집·청킹·임베딩·리랭킹·벡터 DB 의사결정**과 **이중 LLM-as-a-Judge 블라인드 교차 채점 평가 프레임워크**를 기록한 저장소입니다.

- **Part 2 (GCP 멀티에이전트 배포 & 동일 평가셋 비교)**: [Recklehs/techblog-rag-gcp-agent](https://github.com/Recklehs/techblog-rag-gcp-agent) — 본 저장소(Part 1)의 말뭉치 v2(9,384편)와 `qrels v4.4` 평가셋(116문항)을 그대로 사용해 GCP Cloud Run 4개 서비스 · Terraform · Vertex AI RAG Engine · Google ADK/MCP/A2A 기반 서빙 배포, A2A 근거 검증기(20문항 근거 일치율 `0.975 → 1.000`, 링크 오류율 `0.000`), 자체 RAG 기준선 대비 정량 비교를 구현한 저장소입니다.

> **데이터 및 저작권 안내**: 본 저장소에는 제3자 기술 블로그 원문, 청크 텍스트, 임베딩 바이너리, 원시 프롬프트 로그(`data/`, 원시 `experiments/` 산출물)를 포함하지 않습니다. 재현 가능한 파이프라인 코드, 채점 기준·절차 문서, 의사결정 로그, 그리고 집계된 평가 수치(CSV/JSON)만 공개합니다.

---

## 핵심 하이라이트: Dual LLM-as-a-Judge 블라인드 교차 채점

검색 품질 평가에서 사람이 1,000쌍 이상을 직접 채점하기 어렵기 때문에 LLM 채점을 도입했지만, **평가 질문 생성에 Claude를 사용했으므로 Claude 단독 채점은 같은 모델 계열의 편향이 겹칠 위험**이 있었습니다. 이를 검증하고 보정하기 위해 서로 다른 모델 계열(Claude + GPT)이 독립 채점 후 불일치 쌍만 상호 근거를 검토해 합의하는 절차를 구축했습니다([`docs/eval_process.md`](docs/eval_process.md), [`cross_grade.py`](cross_grade.py)).

### 1. 블라인드 교차 채점 설계
- **채점자 구성**: Claude + GPT(`gpt-6.2-astra`, reasoning `high`, Codex CLI 읽기 전용 샌드박스)
- **눈가림(Blinding)**: 질문, 회사명, 글 제목, 질문과 가장 잘 맞는 청크(최대 1,200자 × 2), 본문 앞 600자만 제공. 어느 모델/설정이 몇 위로 찾았는지와 원래 정답 여부는 비공개하고, 질문별 후보 순서를 고정 시드로 셔플.
- **3단계 등급**: `2`(핵심 문제 일치 + 적용 가능한 구체적 해결책), `1`(관련 주제·부분 유용), `0`(무관·표면 키워드만 겹침).

### 2. 1차 독립 채점에서 발견한 체계적 편향 (기준선 풀 1,278쌍)
[`experiments/eval_process/agreement_v1.json`](experiments/eval_process/agreement_v1.json) 기준:

- **완전 일치율**: **62.4%** (798 / 1,278쌍), Cohen's κ **0.44** (`0.4377`), 이차 가중 κ **0.66** (`0.6569`)
- **체계적 관대함 편향(Leniency Bias)**: 불일치 **480건 중 451건**이 GPT가 Claude보다 한 단계 후하게 매긴 경우였고, 반대 방향은 **10건**에 불과했습니다. 무작위 오차가 아니라 등급 엄격함의 구조적 차이였습니다.

| Claude \ GPT | GPT 0 | GPT 1 | GPT 2 | 합계 |
|---|---:|---:|---:|---:|
| **Claude 0** | 333 | 265 | 19 | 617 |
| **Claude 1** | 4 | 282 | 186 | 472 |
| **Claude 2** | 0 | 6 | 183 | 189 |
| **합계** | 337 | 553 | 388 | 1,278 |

- **단일 채점자 의존의 위험**: 같은 모델(`Qwen3-Embedding-8B`)의 상위 5개 2점 정답 비율(`P@5 (2점)`)이 채점자에 따라 **0.365**(Claude 단독)와 **0.590**(GPT 단독)으로 크게 갈렸습니다.

### 3. 기준 v2 보정 및 다단계 합의: 미해결 쌍 25% → 12% 축소
1. **2차 합의 (v2)**: 1차 불일치 480쌍에 대해 서로의 1차 등급과 이유를 공개하고 재판정("상대에 맞추기 위해 바꾸지 말 것") → `agreed 798 / converged 158 / unresolved 322` (**25.2%**).
2. **채점 기준 보정 (v2.1, [`docs/rubric_v2.md`](docs/rubric_v2.md))**: 판단 순서, 0/1·1/2 경계 규칙, 1차 일치 쌍에서 뽑은 기준 예시 9개를 명시해 미해결 322쌍을 독립 재채점·합의 → 127쌍 해결, `unresolved 195` (**15.3%**).
3. **반복 합의 라운드 3~5 (v2.2)**: 남은 195쌍에 대해 상대 근거를 반영한 재판정을 최대 3라운드 수행(해결 26 → 11 → 8건) → 최종 `agreed 867 / converged 261 / unresolved 150` (**11.7%**, 약 **25% → 12%**로 절반 이하 축소).

### 4. 민감도 분석(Sensitivity Analysis): 결론 불변성 검증
합의되지 않은 150쌍에 대해 **낮은 등급(`low`)**과 **높은 등급(`high`)** 두 버전을 모두 계산하여 모델 우열이 흔들리지 않는지 매 실험마다 검증했습니다(80문항, 질문 단위 10,000회 bootstrap 95% CI).

| 등급 집합 | Qwen3-8B nDCG@10 | bge-m3 nDCG@10 | P@5 (2점, Qwen / bge) | nDCG@10 차이 (95% CI) |
|---|---:|---:|---:|---:|
| v1 Claude 단독 | 0.896 | 0.690 | 0.365 / 0.285 | +0.207 (+0.164 ~ +0.253) |
| v1 GPT 단독 | 0.913 | 0.694 | 0.590 / 0.400 | +0.219 (+0.179 ~ +0.260) |
| v2 합의 (low / high) | 0.900 / 0.911 | 0.668 / 0.677 | 0.463 / 0.325 | +0.232 (+0.186 ~ +0.281) / +0.233 |
| **v2.2 합의 (low)** | **0.895** | **0.658** | **0.515 / 0.353** | **+0.237 (+0.191 ~ +0.284)** |
| **v2.2 합의 (high)** | **0.895** | **0.666** | **0.555 / 0.388** | **+0.229 (+0.184 ~ +0.276)** |

- 절대 점수는 채점자와 처리 규칙에 따라 변하지만, **두 모델 간 순위와 유의미한 격차는 모든 조건에서 동일**했습니다.
- **오픈 모델 대량 판정 검증**: 도그푸딩(2,519문항)용 판정 모델 `Qwen3-235B-A22B-Instruct-2507`을 Claude+GPT 합의 qrels 6,851쌍과 대조한 결과, 정확 일치 57.9%, Cohen's κ **0.334**(가중 κ 0.528; high 기준 κ 0.388 / 가중 0.598)로 확인되어([`judge_qrels_agreement.json`](experiments/2026-11-29_dogfood/judge_qrels_agreement.json)) **정식 qrels 채점에서는 제외**하고 실패 유형 탐색용으로만 제한했습니다.
- 동일한 교차 채점·민감도 절차를 청크 격자(v3, 2,194쌍), 리랭커(v3.2, 2,693쌍), 평가셋 확장(v4, 116문항 3,714쌍), 하이브리드·문서 보강 실험까지 확장해 최종 **qrels v4.4(7,814쌍)**을 구축했습니다.

---

## 주요 아키텍처 실험 및 의사결정 요약

모든 결정은 **"무엇을 정했는지 / 왜 / 버린 대안 / 정량 근거"** 형식으로 [`docs/decisions.md`](docs/decisions.md)에 기록했습니다.

| 영역 | 결정 | 핵심 근거 및 검증 결과 | 근거 문서 |
|---|---|---|---|
| **데이터 수집 (D-001, D-012)** | RSS + 사이트맵 + 공개 API (봇 차단 우회 금지) | 국내·외 기술 블로그 27개(국내 12·해외 15) 소스 설정(`sources.json`). 인코딩 깨짐(3,570편) 원인 규명·재수집 및 추가 수집 비기술 글 교차 필터링(κ 0.638) 후 말뭉치 v2 **9,384편 / 100,407청크** 구축. | [`docs/decisions.md`](docs/decisions.md) |
| **임베딩 모델 (D-002, D-004, D-007)** | **Qwen3-Embedding-8B** (MRL 앞 1024차원 재정규화) | 단일 정답 Recall@10 `0.963 vs 0.887`, 교차 언어(한→영) Recall@1 `0.750 vs 0.500`. 풀링 v2.2 nDCG@10 `+0.237`. 로컬 fp16 벡터와 Nebius API 벡터 최소 코사인 **0.99988** 확인 → 오프라인 GPU 문서 임베딩 + 서비스 질의 API 분리 검증. | [`docs/decisions.md`](docs/decisions.md) |
| **청킹 전략 (D-008)** | **256토큰 고정, 겹침 0, 머리말 없음 (`s256o0_nohdr`)** | 18개 격자 실험(qrels v3 2,194쌍): low **0.796** / high **0.810**으로 모두 1위. 겹침·머리말·구조 분할 주효과 ±0.005 내외로 미미. fp16 임베딩 NaN 10청크 발견 후 fp32 재계산으로 수정. | [`chunk_grid/analysis.md`](experiments/2026-11-28_chunk_grid/analysis.md) |
| **벡터 DB (D-010)** | **PostgreSQL 17 + pgvector 0.8.0 (`halfvec(1024)`)** | Qdrant 1.12.4와 검색 품질 동등(ANN recall@10 `0.993~1.000`, p50 `0.82ms` vs `2.63ms`). 필터 검색 시 pgvector 기본 HNSW recall **0.386** 함정 발견 → `hnsw.iterative_scan = relaxed_order`로 `0.956~0.989` 회복 검증. `halfvec`로 용량 `1.39GB → 0.63GB` 절감. | [`vectordb_bench/analysis.md`](experiments/2026-11-29_vectordb_bench/analysis.md) |
| **리랭커 (D-011)** | **Nemotron-3.5-Rerank-8B @50** (on/off 가능) | 7개 모델 비교(qrels v3.2 2,693쌍): 전체 low **+0.024 (+0.002~+0.044)**, 특히 **교차 언어(한→영) low +0.058 (+0.024~+0.091) / high +0.036 (+0.009~+0.063)**로 유일하게 양쪽 유의 개선. 경량 리랭커(`0.6B`, `bge-v2-m3`, `VL-1B`)는 오히려 −0.03~−0.08 하락. DeepInfra API 일치도 Spearman **0.9993**(top-10 10/10). | [`reranker/v2/table_v3_2.md`](experiments/2026-11-29_reranker/v2/table_v3_2.md) |
| **하이브리드 검색 (D-013)** | **도입 기각** (Dense + Reranker 유지) | Postgres FTS 3종 + BM25 2종 + RRF 결합(평가셋 v4 116문항): 리랭커 병용 시 이득 없음(`±0.004`, RRF −0.02~−0.03), 지연만 수십 배 증가. | [`docs/decisions.md`](docs/decisions.md) |
| **문서 보강 실험 (doc2query)** | **doc2query (0.5:0.5 가중 결합) + 리랭커 권장** | 평가셋 v4(116문항), qrels v4.4(7,814쌍): 운영 기준선(`0.7403`) 대비 low **+0.0171 (+0.0059~+0.0287)** / high **+0.0187 (+0.0089~+0.0287)**. 씨앗 글 제외 편향 검증(`d2q_w0.5_noseedpost|rr`)에서도 low **+0.0176 (+0.0064~+0.0289)** 유지. | [`results_v4_4_consensus.csv`](experiments/2026-11-29_doc2query/results_v4_4_consensus.csv) |

---

## 저장소 구조

```text
.
├── collect.py              # RSS·사이트맵·목록 페이지 기반 기술 블로그 수집기 (robots.txt·비우회 준수)
├── backfill.py             # 추가 소스 수집 및 백오프·차단 즉시 중단 처리
├── merge_addon.py          # 기술 글 필터링 결과를 반영한 말뭉치 v2 병합
├── chunk.py                # 고정 크기 / 구조 기반 청킹 (Qwen3 토크나이저)
├── embed.py                # GPU 배치 임베딩 (MRL 1024차원 절단·재정규화, NaN 검사)
├── api_check.py            # 로컬 GPU 벡터 vs 상용 추론 API(Nebius/DeepInfra) 코사인 일치도 검증
├── evaluate.py             # 단일 정답 기반 Recall@k / MRR@10 평가
├── eval_per_question.py    # 문항별 순위 비교 및 승패 분석
├── pooled_eval.py          # TREC 풀링 평가 (풀 생성, 눈가림 배치 생성, nDCG/P@5/R@10/MRR 채점)
├── cross_grade.py          # Claude + GPT(Codex CLI) 블라인드 교차 채점·일치도·다단계 합의 파이프라인
├── keys.py                 # 환경변수 → .env 순서 API 키 로더
├── sources.json            # 국내·외 기술 블로그 27개(국내 12·해외 15) 수집 설정
├── deploy/db/              # PostgreSQL 17 + pgvector 0.8.0 Docker 구성, 스키마, 적재·검증·백업 스크립트
├── docs/
│   ├── eval_process.md     # Dual LLM-as-a-Judge 교차 채점 표준 절차 및 결과 기록
│   ├── rubric_v2.md        # 채점 기준 v2 (판단 순서, 경계 규칙, 기준 예시 9개)
│   └── decisions.md        # D-001 ~ D-013 아키텍처 의사결정 로그
└── experiments/            # 실험별 집계 결과(CSV/JSON) 및 분석 보고서(원문·임베딩·원시 로그 제외)
```

---

## 실행 흐름 (로컬 재현)

```bash
# 1. 환경 설정 (.env.example 참고해 API 키 구성)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU 임베딩·평가 시: pip install -r requirements-gpu.txt

# 2. 수집 → 청킹 → 임베딩 (로컬 data/ 생성, .gitignore로 제외됨)
python collect.py
python chunk.py --size 256 --overlap 0 --no-header --tag s256o0_nohdr
python embed.py --chunks s256o0_nohdr --names qwen8b

# 3. 로컬 GPU 벡터와 추론 API 벡터 호환성 확인
python api_check.py --provider nebius --name qwen8b

# 4. TREC 풀링 및 Dual LLM-as-a-Judge 교차 채점
python pooled_eval.py pool
python cross_grade.py round1 --batches data/grading/batch_*.jsonl --tag v1 --rubric docs/rubric_v2.md
python cross_grade.py agree --tag v1
python cross_grade.py round2 --tag v1 --rubric docs/rubric_v2.md
python cross_grade.py final --tag v1 --out data/qrels_v2_consensus.jsonl
python pooled_eval.py score --qrels data/qrels_v2_consensus.jsonl
```

---

## 한계와 향후 과제
- **LLM 채점자의 공통 편향**: 서로 다른 모델 계열(Claude·GPT)을 교차 적용했지만, 두 채점자 모두 LLM이므로 사람 표본 검수로 지속 보완해야 합니다.
- **부분 본문 기반 채점**: 채점자는 글 전체가 아니라 제목·최적 청크·앞부분 600자만 보므로 글 후반부에 해결책이 있는 경우 과소평가될 수 있습니다.
- **실제 사용자 질문 검증**: 평가셋(80→116문항)과 도그푸딩 질문(2,519문항) 모두 LLM이 생성한 질문이므로, 실제 사용자 쿼리 로그 기반의 오프라인·온라인 재평가가 필요합니다.
