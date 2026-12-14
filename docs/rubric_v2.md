# 채점 기준 v2 (2026-11-28)

v1 기준(`docs/eval_process.md` 2절)으로 Claude·GPT 교차 채점을 했을 때, 합의되지 않은 322쌍이 거의 모두 한 단계 차이였다(Claude 0 vs GPT 1: 195건, Claude 1 vs GPT 2: 118건). 기준 문장이 "같은 주제지만 직접 도움은 안 되는 글"과 "기술은 다르지만 방법은 옮겨 쓸 수 있는 글"을 어떻게 볼지 정하지 않아서다. v2는 경계를 판단 순서로 정하고, 두 채점자가 1차에서 똑같이 매긴 쌍에서 기준 예시를 뽑았다(합의 안 된 쌍은 예시로 쓰지 않았다).

## 판단 순서 (한국어 설명)
1. **질문의 핵심 문제**를 한 문장으로 정한다. 질문자가 실제로 해결하려는 것이다(예: "30분 걸리는 작업 때문에 Kafka 리밸런싱이 일어나 중복 처리된다").
2. **글이 같은 핵심 문제를 다루는가?**
   - 기술·도메인이 달라도 상황이 같으면 "같은 문제"다(예: RabbitMQ 글이 Kafka 질문과 같은 문제를 다룰 수 있다).
   - 같은 분야이거나, 같은 단어·같은 기술이 나오지만 **다른 목적**이면 같은 문제가 아니다.
   - 핵심 문제의 한 부분(부차적 측면, 인접 문제)만 다루면 최대 1점이다.
3. **보이는 글에 질문자가 적용할 수 있는 구체적인 방법이 있는가?** 설계, 절차, 설정, 코드, 판단 기준, 측정한 교훈 같은 것이다.
   - 있으면 2점. 기술 스택이나 도메인을 바꿔 끼우기만 하면 적용되는 수준이면 2점이다.
   - 없으면 1점. 제품 발표, 개요, 문제 제기만 있는 경우, 원인 분석만 있고 해결이 없는 경우, 해결책이 다른 편(2부 등)에 있는 경우가 여기에 해당한다.
4. **0점과 1점의 경계**: 1점은 이 글을 읽으면 질문자가 핵심 문제에 대해 무언가를 다르게 하거나 알게 되는 경우다(한 단계, 한 가지 제약, 관련 동작 원리). 배경 지식이나 "알아두면 좋은" 수준, 같은 분야라는 것만으로는 0점이다.

추가 규칙
- **보이는 글로만 판단한다.** "글 뒷부분에 아마 있을 것"은 점수에 넣지 않는다(올리는 쪽도 내리는 쪽도 마찬가지).
- **제품 발표 글**: 제품을 사지 않고도 따라 할 수 있을 만큼 동작 방식이 설명돼 있으면 일반 글처럼 판단한다. 그렇지 않으면 최대 1점이다.
- 회사 이름, 언어, 글의 유명도는 판단에 쓰지 않는다.

## 기준 예시 (두 채점자가 1차에서 똑같이 매긴 쌍)
| 등급 | 질문 (요약) | 글 | 왜 |
|---|---|---|---|
| 2 | 30분 걸리는 엑셀 작업을 Kafka 컨슈머에서 처리하니 리밸런싱으로 중복 처리된다 | 장시간 비동기 작업, Kafka 대신 RDB 기반 Task Queue로 해결하기 | 같은 문제, 원인과 해결 설계를 구체적으로 설명 |
| 2 | 팀 공용 문서를 Git으로 관리하고 자동 배포할 정적 사이트 생성기 고르기 | How GitHub uses GitHub to document GitHub | 고른 도구는 다르지만 Git 기반 문서 작성·빌드·배포 구성을 그대로 참고할 수 있다 |
| 2 | Go 서버에서 GC 때문에 CPU·지연이 튄다, 프로파일링과 GC 설정 | Go, don't collect my garbage | 같은 문제, gctrace 분석과 GOGC 조정 방법 |
| 1 | 테스트 기반 API 문서에 Swagger UI 처럼 호출 가능한 문서도 붙이고 싶다 | 모두가 행복해지는 API 문서 통합과 자동화 (springdoc) | Swagger UI 제공은 다루지만 핵심(테스트 기반 문서와의 연계)은 없다 |
| 1 | Kafka 메시지 자체를 암호화하고 싶다(브로커 접근 제어만으로는 불안) | Kafka NetworkClient Internals (TLS 설정) | 전송 구간 암호화라는 관련 동작은 알려주지만 메시지 단위 암호화 방법은 없다 |
| 1 | 에이전트마다 컨테이너를 띄우기엔 느리고 비싸다, 어떤 런타임 구조가 좋나 | Agents have their own computers with Sandboxes GA | 같은 문제를 짚지만 제품 발표라 옮겨 쓸 구조 설명이 없다 |
| 0 | 운영 MySQL 변경분을 실시간으로 별도 DB에 복제(CDC) | MQ를 이용한 SNS 글쓰기 성능 개선 | DB 부하와 MQ라는 같은 분야지만 다른 문제 |
| 0 | 기존 템플릿 엔진 어드민에 Vue 를 점진적으로 도입 | FE 파트 개발자 인터뷰 (Vue 를 고른 배경) | Vue 라는 단어만 같고 점진 도입에 도움 되는 내용이 없다 |
| 0 | 토큰 발급과 사용을 서버가 연결하지 못하게(비연결성) 하는 암호학적 방법 | Securing data in SaaS to SaaS applications (토큰 분할 보관) | 토큰이 나오지만 탈취 방지라는 다른 목적 |

## 채점 프롬프트에 넣는 문장 (영어, `cross_grade.py --rubric docs/rubric_v2.md` 가 아래 블록을 그대로 쓴다)
<!-- RUBRIC_PROMPT_START -->
Rubric v2 (judge the post's usefulness for answering this question). Decide in this order:
1. State to yourself the asker's CORE problem in one sentence (what they are actually trying to fix).
2. Does the post deal with the same core problem? A different tech stack or domain still counts as the same problem if the situation is the same (e.g., a RabbitMQ post can address a Kafka question). Sharing the same field, keywords, or technology but for a DIFFERENT purpose does NOT count. If the post covers only a secondary aspect or an adjacent problem, the grade is at most 1.
3. Does the VISIBLE text give a concrete approach the asker could apply (design, procedure, configuration, code, decision criteria, measured lessons)? If yes and it addresses the core problem -> 2, even if the asker would need to swap the stack or domain. If no (announcement, overview, problem statement only, diagnosis without a fix, or the fix is in another part of the series) -> 1.
4. 0 vs 1: give 1 only if reading the post would change or inform what the asker does about their core problem (one usable step, constraint, or relevant mechanism). Background knowledge, "good to know", or merely the same field -> 0.
Extra rules: judge only what is visible (do not credit content the post "probably" contains, in either direction). Product announcements: judge like any post only if the mechanism is explained well enough to replicate without the product; otherwise at most 1. Ignore company names, language, and fame.
Grades: 2 = same core problem + concrete applicable approach; 1 = partially useful (secondary aspect, or core problem without a concrete approach); 0 = not useful.
Anchor examples (graded identically by two independent graders):
- 2: Q "30-min Excel job in a Kafka consumer triggers rebalances and duplicate processing" / "Long-running async jobs: an RDB task queue instead of Kafka" — same problem, cause and concrete design.
- 2: Q "choose a static site generator for Git-managed, auto-deployed team docs" / "How GitHub uses GitHub to document GitHub" — different tool chosen, but the Git-based authoring/build/deploy setup is directly reusable.
- 2: Q "Go GC causes CPU/latency spikes; profile and tune" / "Go, don't collect my garbage" — same problem, gctrace analysis and GOGC tuning.
- 1: Q "add a callable Swagger UI to test-based API docs" / "API doc integration with springdoc" — covers Swagger UI, not the core (link to test-based docs).
- 1: Q "encrypt Kafka message payloads, broker ACLs are not enough" / "Kafka NetworkClient internals (TLS settings)" — related mechanism (transport encryption), no message-level method.
- 1: Q "per-agent containers are slow/expensive; what runtime architecture" / "Agents have their own computers with Sandboxes GA" — names the problem, announcement without a transferable architecture.
- 0: Q "replicate production MySQL changes in real time to another DB (CDC)" / "Improving SNS write performance with MQ" — same field (DB load, MQ), different problem.
- 0: Q "incrementally adopt Vue in a template-rendered admin" / "FE team interview (why we chose Vue)" — only the keyword matches.
- 0: Q "tokens the server cannot link between issuance and use (unlinkability)" / "Securing data in SaaS-to-SaaS apps (split token storage)" — tokens, but a different purpose (theft prevention).
<!-- RUBRIC_PROMPT_END -->

## 적용
- 합의 안 된 322쌍을 v2 기준으로 두 채점자가 다시 독립 채점하고 합의한 결과: `data/qrels_v2_1_consensus.jsonl` (v2 파일은 그대로 둔다). 127쌍 해결, 195쌍은 여전히 한 단계 차이. 자세한 수치는 `docs/eval_process.md` 9절.
- 청크 격자 실험에서 새로 나온 쌍(`qrels_v3`)부터는 v2 기준이 표준이다.
