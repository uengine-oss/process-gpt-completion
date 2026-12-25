# 검증 — instance-semantic-naming (2026-12-25 14:46 · 단계 A+B)

## 요약
proposal · 스펙 델타 · design · record와 실제 코드(`semantic_naming.py`, `workitem_processor.py`, `process_engine.py`, `mapper_runtime.py`)를 대조했다. 시험은 돌리지 않았고 코드만 읽었다. 이름 짓기를 한 곳으로 모으고 아는 값과 비교하는 설계는 타당하다.
가장 중요한 지적은 이름 언어다. 변수 매핑이 한 번 저장되면 `variables_data`가 list에서 dict로 바뀌는데, 읽는 함수는 list만 알아서 영어 건이 한국어로 떨어진다. 또 `/initiate`로 시작한 건은 이름 언어를 받지 않으며, `/generate-name` 시나리오 하나는 입력과 결과가 맞지 않는다.

## A. 요구사항
| # | 항목 | 근거(파일 · 요구) | 판정 | 조치 제안 |
|---|---|---|---|---|
| A1-1 | 시나리오의 입력과 결과가 모순 | spec 「이름 짓기 요청은 AI 가 지은 이름인지 함께 돌려준다」: 「모델이 없을 때」가 앞의 `Quote request` 요청과 「같은 요청」이라면서 결과는 「견적 요청 · …」. `fallback_semantic_name`은 받은 프로세스 이름을 그대로 쓴다 | ❌ | 결과를 「Quote request · …」로 고치거나 한국어 요청을 따로 적는다 |
| A1-2 | 「한 단계에서만 정한다」와 하위 건 이름 | spec 첫 요구는 이름 짓기 단계 하나에서만(SHALL). 하위 건은 다중 인스턴스 계획기의 까닭으로 「까닭:순번」 이름을 받고 유지된다(`workitem_processor.py:1578`). D1에 그대로 둔다고 적힘 | ⚠️ | 자리 표시 이름과 하위 건 까닭 이름을 요구의 예외로 적는다 |
| A1-3 | 기계적인 값의 범위가 proposal과 다름 | proposal은 「key 값」도 포함. 스펙은 정의 id 전체만 보고, 잘린 key 이름과 이미 저장된 「<정의 이름> · {…」는 진행 중 건에서도 다시 짓지 않는다. design 되채우기 계획 2 · 4에 설명 있음 | ⚠️ | 두 꼴은 되채우기에서만 다룬다고 스펙이나 proposal에 적는다 |
| A1-4 | 빈 입력 규칙이 형식 있는 경우와 어긋남 | spec 「AI 가 이름을 짓지 못하면…」과 D3은 입력이 비면 모델을 안 부른다. 코드는 형식이 있으면 빈 입력에도 부른다(`semantic_naming.py:214`) | ⚠️ | 스펙에 예외를 적거나 코드를 맞춘다 |
| A2-1 | 관찰 가능한 결과 · 시나리오 | 요구 6개 모두 시나리오가 있고 실패 · 빈 입력 · 다음 제출 재시도를 다룬다 | ✅ | — |
| A2-2 | 하위 건의 이름 언어가 빠짐 | 하위 건 변수에는 매퍼 결과만 들어가고 부모의 `__name_language`는 넘어가지 않는다(`workitem_processor.py:1585`). 까닭 없는 「:0」을 다시 지으면 한국어가 된다 | ⚠️ | 부모 언어를 물려받는 요구와 시나리오를 더한다 |
| A2-3 | 「사람 단계」만이라는 말이 실제와 다름 | `handle_workitem`은 에이전트가 끝낸 단계, scriptTask, callActivity도 처리한다(`polling_service.py:74`) | ⚠️ | 「단계가 제출될 때마다」로 고치거나 사람 단계로 한정한 까닭을 적는다 |
| A3-1 | 개인정보 노출 | 프롬프트가 이름에 사람 · 회사 · 날짜를 넣게 한다. 이름은 목록에 보이고 알림 본문 정리 코드도 건 이름을 다룬다(`fcm_service/recipients.py:106`). 민감한 값에 대한 요구가 없다 | ⚠️ | 건강 · 급여 · 연락처 같은 값은 이름에 넣지 말라는 요구와 프롬프트 지시를 더한다 |
| A3-2 | 시간 제한 | 이름 짓기는 단계 처리 안에서 기다린다. 기본값은 읽기 120초 · 재시도 2회(`polling_service/llm_factory.py:25`)이고 장애 중에는 제출마다 되풀이된다 | ⚠️ | 이름 짓기 전용의 짧은 제한 시간을 정하거나 공통값을 쓰는 까닭을 적는다 |
| A3-3 | API 설명서 | `name_language`, `language`, `pattern`, `generated`가 저장소 `README.md`에 없다. 새 환경 변수는 없음 | ⚠️ | README의 `/complete` 설명에 새 칸을 더하고 `/generate-name`을 적는다 |
| A4 | 기존 스펙과 충돌 | `openspec/specs/`가 없고 델타는 ADDED뿐이다 | ✅ | — |
| A5 | 열린 다른 change와 겹침 | 이 저장소에는 다른 change가 없다. 함께 가는 Lite `instance-name-ai`는 다른 저장소라 확인 못 함 | ⚠️ | Lite 쪽 검증에서 `name_language`와 `generated` 계약을 맞춰 본다 |

## B. 설계
| # | 항목 | 근거(파일 · 모듈) | 판정 | 조치 제안 |
|---|---|---|---|---|
| B1 | 재사용 | 기존 `semantic_naming`을 넓혔고, 루트 파일은 다시 내보내기만 하며, `/generate-name`도 같은 함수를 쓴다. 이름 언어는 `__start_event_id`와 같은 자리를 쓴다. 본판의 다른 저장소는 확인 못 함 | ✅ | — |
| B2-1 | 알림의 uuid 자르기와 이름 형식 | `readable_instance_name`은 끝의 `_<uuid>`를 뗀다(`fcm_service/recipients.py:101-120`). D5가 존중하는 「uEngine_<uuid>」는 알림에서 「uEngine」만 남는다 | ⚠️ | 형식으로 지은 이름의 알림 표시를 design에 적는다 |
| B2-2 | 병렬 단계의 저장 경쟁 | design은 「둘 다 뜻 있는 이름」이라 괜찮다고 한다. 하지만 한쪽이 못 짓고 옛 행을 읽은 뒤 저장하면, `upsert_process_instance`가 이름까지 통째로 써서 자리 표시가 새 이름을 덮을 수 있다(`polling_service/database.py:779`) | ⚠️ | 이 경우를 위험에 적거나, 이름은 옛 이름이 그대로일 때만 바꾸는 조건부 저장으로 한다 |
| B3-1 | 뜻을 규칙으로 판정하는가 | 건 이름은 아는 값과의 비교와 자기 uuid 포함 여부로만 본다(`semantic_naming.py:103-154`). 구조 비교라 원칙에 맞다 | ✅ | — |
| B3-2 | 채팅 대체 이름의 정규식 | `fallback_semantic_name`이 「만들어 줘」 같은 사람 말의 어미를 낱말 목록으로 자른다(`semantic_naming.py:30-35`). 채팅 이름은 design Non-Goals | ⚠️ | 이번 범위 밖으로 두고 후속 일감으로 남긴다 |
| B3-3 | design 형식 · 여러 대 | classDiagram · sequenceDiagram · 「배포 변화 없음」 · 여러 사용자 절이 모두 있다. 상태는 DB에 있다 | ✅ | — |
| B3-4 | 저장소의 원칙 문서 | `openspec/config.yaml`, `openspec/schemas/`, `CLAUDE.md`, `AGENTS.md`, 이 change의 `tasks.md`가 없다. `.gitignore:179`가 `openspec/`을 무시해 `git add -f`로 넣었다(record) | ⚠️ | 사용자 원칙만으로 판정했다. 무시 규칙 때문에 뒤에 더한 문서가 빠지지 않는지 본다 |
| B4-1 | 이름 언어가 건과 함께 남지 않음 | spec 「이름 언어는 건을 시작할 때 받아 그 건과 함께 남긴다」. 변수 매핑이 있으면 `merge_variables_data`가 list를 dict로 바꿔 저장한다(`mapper_runtime.py:26,103`). `name_language_of`는 list만 읽어 `ko`를 돌려준다(`semantic_naming.py:81`). 첫 이름 짓기가 실패한 영어 건은 다음 제출에서 한국어가 된다 | ❌ | 기존 `read_variables_data`로 두 꼴을 모두 읽고, 매핑 뒤 재시도 시험을 더한다 |
| B4-2 | `/initiate` 시작 경로가 빠짐 | 같은 요구는 「건을 시작하는 요청」에서 언어를 받으라고 한다. `initiate_workitem`은 `name_language`를 읽지도 넘기지도 않는다(`process_engine.py:554`). D4는 `submit_workitem`만 다룬다 | ❌ | `/initiate`도 넘기게 하거나, 요구를 `/complete`로 좁히고 까닭을 적는다 |
| B4-3 | `/generate-name`의 형식에 값이 없음 | 형식 요구는 부를 수 있는 값도 함께 넘기라고 한다. 이 요청은 `pattern`만 넘기고 `context`는 없다(`process_engine.py:85-91`). id를 부르는 형식은 채울 수 없다 | ⚠️ | 값을 받을 칸을 더하거나 id 형식은 지원하지 않는다고 적는다 |
| B4-4 | D1 저장 조건 설명 | 「다음 셋이 모두 맞을 때만」이라면서 조건은 둘이고 셋째는 결과 설명이다 | ⚠️ | 「둘」로 고치고 결과 문장을 목록에서 뺀다 |

## 고칠 것
1. **A1-1** — 「모델이 없을 때」 시나리오의 결과를 요청의 프로세스 이름(`Quote request`)에 맞춘다.
2. **B4-1** — `name_language_of`가 dict 꼴 `variables_data`도 읽게 하고, 변수 매핑 뒤 다시 짓는 시험을 더한다.
3. **B4-2** — `/initiate`에서도 이름 언어를 받아 남긴다. 아니면 요구 범위를 `/complete`로 좁히고 까닭을 적는다.

## 사람에게 물을 것
없음

판정: 고칠 것 3 · 물을 것 0

<!-- spec-check · 2026-12-25 14:46 · 단계 all · 모델 opus · 113초 · docs=cc42e6ecc1886423 · 이 파일은 spec-check.py 가 씀 — 손으로 판정을 바꾸지 않는다 -->
