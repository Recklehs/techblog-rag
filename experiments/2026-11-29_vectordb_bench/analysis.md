# 벡터 DB 비교 결과 (2026-11-29)

조건: Mac(Apple M5 Pro) Docker VM(15 CPU, 7.7GB), 벡터 91,382 × 1024, 질문 80개, 검색 지연은 80질문 × 5회(워밍업 제외), Python 클라이언트 왕복 시간 포함.
완전 탐색(numpy) 기준 글 단위 nDCG@10: low 0.796 / high 0.810 (청크 격자 결과와 같음).

## 기본 검색 (상위 10 청크)

| | pgvector 기본 (m16, ef_search 40) | pgvector 조정 (m32, efc128, ef200) | pgvector halfvec (m16, ef40) | Qdrant 기본 (m16, ef100) | Qdrant 조정 (m32, ef200) |
|---|---|---|---|---|---|
| ANN recall@10 | 0.993 | 1.000 | 0.990 | 1.000 | 1.000 |
| 지연 p50 / p95 (ms) | **0.82 / 1.04** | 3.39 / 4.55 | 0.96 / 1.39 | 2.63 / 3.44 | 3.27 / 4.19 |
| 글 nDCG@10 low / high | 0.794 / 0.806 | 0.796 / 0.810 | – | 0.796 / 0.810 | 0.796 / 0.810 |
| 적재 / 색인 (초) | 3.0 / 10.0 | – / 26.0 | – / 5.7 | 18.2 / 2.0 | 27.9 / (적재 중 색인) |

- 검색 품질은 사실상 같다. 기본값 pgvector 가 recall 0.993 으로 아주 조금 낮고 nDCG 차이는 0.002 이다.
- 지연은 둘 다 수 ms 이하라 서비스에서 문제가 되지 않는다(질문 임베딩 API 와 LLM 응답 시간이 훨씬 길다). Qdrant 는 REST 클라이언트로 쟀다. gRPC 를 쓰면 더 빠를 수 있다(측정 안 함).
- Qdrant 는 적재 직후 일부 세그먼트가 아직 색인되지 않았다(indexed 87,286 / 91,382, 작은 세그먼트는 완전 탐색). 그래서 recall 1.0 에 그 영향이 섞여 있다.

## 필터 검색 (lang='en' AND company='cloudflare', 상위 10)

조건에 맞는 청크: 30,286 / 91,382 (33.1%). cloudflare 글은 모두 영어라 사실상 회사 필터 하나다.

| | recall@10 | p50 / p95 (ms) |
|---|---|---|
| pgvector 기본, 반복 탐색 끔 | **0.386** | 0.99 / 1.74 |
| pgvector 기본, ef_search 200, 끔 | 0.749 | 2.33 / 2.98 |
| pgvector 기본, `iterative_scan = relaxed_order` | 0.956 | 2.05 / 8.78 |
| pgvector 조정, `relaxed_order` | 0.983 | 2.77 / 10.97 |
| pgvector 조정, ef 200, `relaxed_order` | 0.989 | 4.14 / 12.23 |
| Qdrant 기본 | 0.994 | 2.48 / 2.89 |
| Qdrant 조정 | 1.000 | 2.95 / 3.64 |

- pgvector 의 HNSW 는 기본으로 "먼저 ef_search 개를 뽑고 나중에 거른다". 그래서 통과 비율이 33% 인 이 필터에서도 상위 10개가 크게 어긋났다(질문 근처의 후보 대부분이 다른 회사 글이기 때문으로 보인다). 0.8 의 `hnsw.iterative_scan` 을 켜면 0.96~0.99 로 회복되지만, p95 가 9~12ms 로 늘어난다.
- Qdrant 는 payload 색인과 필터를 아는 HNSW 덕분에 설정 없이 0.99 이상이고, 지연도 안정적이다.
- 회사·언어 필터를 자주 쓴다면 Qdrant 가 유리하다. pgvector 를 쓰면 `SET hnsw.iterative_scan = relaxed_order` 를 반드시 켠다.

## 회사당 2개 제한 (상위 10개 글)

| | 방법 | p50 / p95 (ms) | nDCG@10 low |
|---|---|---|---|
| pgvector 기본 / 조정 | SQL 한 문장(상위 200 청크 → 글별 최소 거리 → `row_number() over (partition by company)` ≤ 2) | 1.02 / 1.28, 4.95 / 6.22 | 0.688 / 0.700 |
| Qdrant 기본 / 조정 | `query_points_groups(group_by="post_id")` + 회사 제한은 클라이언트 코드 | 5.52 / 7.19, 6.89 / 8.55 | 0.700 / 0.700 |

- 두 방식 모두 제한을 지켰다(cap_ok). 제한을 걸면 nDCG 가 0.796 → 0.70 으로 떨어진다. 정답 글이 한 회사에 몰린 질문이 있기 때문이다. 제한은 "다양성" 옵션으로만 두고 기본값으로 쓰지 않는 편이 낫다.
- pgvector 는 SQL 한 문장으로 끝난다. Qdrant 는 그룹을 한 필드로만 묶을 수 있어서, 회사 제한은 클라이언트에서 한 번 더 걸러야 한다.

## 크기와 메모리

| | 크기 | 메모리(docker stats) |
|---|---|---|
| pgvector vector(1024) | 1.39GB (heap 129MB + TOAST 505MB + 색인 752MB, HNSW 748MB) | 1.14~1.20GB |
| pgvector halfvec(1024) | **0.63GB** (heap 128MB + TOAST 254MB + 색인 249MB), recall 0.990 | – |
| Qdrant 기본 / 조정 | 디스크 1.32GB / 0.75GB | 1.73GB / 1.20GB (payload 를 메모리에 둠) |

본문 텍스트(payload)가 크기의 상당 부분이다. 본문을 DB 밖(파일·객체 저장소)에 두면 더 줄어든다(측정 안 함).

## 코드 복잡도
- 두 클라이언트 클래스 모두 약 50줄로 비슷하다(`bench.py` PG 50줄, QD 49줄, 빈 줄 제외).
- pgvector: 적재 COPY 한 번, 필터·회사 제한·글 묶기가 모두 SQL 이고, 메타데이터와 같은 DB 에 둘 수 있다. 대신 필터 검색은 `iterative_scan` 설정을 알아야 한다.
- Qdrant: 필터가 기본으로 정확하고 groups API 가 있다. 대신 서비스가 하나 더 늘고, 회사 제한은 클라이언트 코드로 해야 한다.

## 무료 요금제 (2026-11-29 조회)

| 서비스 | 무료 한도 | 우리 데이터(s256o0_nohdr) | 비고 |
|---|---|---|---|
| Supabase (pgvector) | DB 500MB/프로젝트, 활성 프로젝트 2개, 1주 활동 없으면 일시 정지 | ✗ (halfvec 0.63GB 도 초과) | s512o0_nohdr + halfvec 이면 약 0.35GB 로 들어갈 것으로 추정(측정 안 함). 유료 Pro $25/월부터 8GB |
| Neon (pgvector) | 1GB/프로젝트, 총 20GB, 100 CU-시간/월/프로젝트, 초과 과금 없음 | **○ (halfvec 0.63GB)**, vector(1024) 1.39GB 는 ✗ | 한도 초과 시 쓰기가 실패한다 |
| Qdrant Cloud | 1GB RAM, 0.5 vCPU, 4GB 디스크, 노드 1개, 카드 불필요 | 디스크 ○, **RAM 은 기본 설정 ✗** (로컬 측정 1.2~1.7GB) | payload on_disk + int8 양자화면 들어갈 가능성이 크다(측정 안 함). 7일 비활성 시 정지한다는 제3자 자료 있음(공식 확인 못 함) |

출처: Qdrant https://qdrant.tech/pricing/ , https://qdrant.tech/documentation/cloud/create-cluster/ ; Supabase https://supabase.com/pricing , https://supabase.com/changelog/33121-relaxing-database-size-limit-on-free-plan-0-5-gb-database-size-per-project ; Neon https://neon.com/pricing , https://neon.com/docs/introduction/plans , https://neon.com/blog/neon-free-plan-1-gb-per-project . 가격·한도는 자주 바뀌므로 가입 전에 다시 확인한다.

## 정리 (선택은 HyoSeung 님 몫)
- **품질은 같다.** 차이는 필터 처리, 운영 형태, 무료 용량이다.
- **pgvector + Neon 무료(halfvec)**: 지금 데이터가 무료 한도 안에 들어가는 유일한 측정된 조합이다. 글·메타데이터·벡터를 DB 하나에 두고 SQL 로 모두 처리한다. 필터 검색은 `iterative_scan` 을 켜야 하고 p95 가 10ms 안팎이 된다.
- **Qdrant Cloud 무료**: 필터 검색이 가장 정확하고 안정적이다. 다만 RAM 1GB 에 맞추려면 on_disk/양자화 설정이 필요하고(미측정), 메타데이터용 DB 가 따로 필요할 수 있다.
- 추천을 하나 고르라면 **pgvector(halfvec) + Neon** 이다. 이유는 단순함(DB 하나)과 측정된 무료 한도 적합성이다. 필터 정확도가 중요해지거나 데이터가 1GB 를 넘으면 Qdrant 를 다시 검토한다.
