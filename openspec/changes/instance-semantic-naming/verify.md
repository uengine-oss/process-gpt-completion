# 검증 — instance-semantic-naming (2026-12-25 15:07 · 단계 A+B)

## 요약
proposal · 스펙 델타 · design · record 를 실제 코드(`semantic_naming.py`, `workitem_processor.py`, `process_engine.py`, `mapper_runtime.py`)와 시험 코드에 대조했다. 시험은 돌리지 않았다. 지난 검증의 ❌ 3건(시나리오 결과, 사전 꼴 변수의 언어, `/initiate`)은 코드와 문서에서 고쳐졌다.
남은 문제는 둘 다 이름 형식(instanceNamePattern)이다. 형식에 넘기는 인스턴스 id 가 스펙 시나리오와 다른 값이고 50자에서 잘린다. 또 역할 endpoint 를 넣는 형식은 「연락처 금지」와 부딪친다. 되채우기 계획은 적힌 대로면 대체 이름 156건을 고치지 못한다(⚠️).

## A. 요구사항
| # | 항목 | 근거(파일 · 요구) | 판정 | 조치 제안 |
|---|---|---|---|---|
| A1-1 | 연락처 금지와 이름 형식이 부딪침 | 「이름은 프로세스 이름과 그 건의 입력으로 짓고…」는 연락처(이메일 포함)를 예외 없이 금지한다. 「정의의 이름 형식이 있으면 그 형식을 따른다」는 역할 값을 넘겨 형식을 따르게 한다. 프롬프트는 `roles.<역할>.endpoint` 를 채우라고 하는데(`semantic_naming.py:206`), `/initiate` 는 이 값에 이메일을 넣는다(`process_engine.py:556`). id 에는 형식 예외가 있지만 연락처에는 없다 | ❌ | 어느 쪽이 우선인지 스펙과 프롬프트에 적는다. 예: 형식이 있어도 연락처는 빼고, 역할은 표시 이름만 넘긴다 |
| A1-2 | 「사람 단계」와 「모든 단계」가 섞임 | 스펙은 「사람 단계 · 에이전트 단계 모두」. design Goals · D1 · 결과와 `README.md:93` 은 「사람 단계 제출마다」 | ⚠️ | design 과 README 를 스펙 문구에 맞춘다 |
| A1-3 | proposal 의 「key 값」 | proposal 은 key 도 기계적 이름으로 본다. 스펙은 key 를 자른 이름을 되채우기에서만 다룬다고 하고, design 되채우기 4 는 이 계획에 안 잡힌다고 한다 | ⚠️ | 스펙 문구를 「날짜 범위를 따로 정할 때만」으로 맞춘다 |
| A2-1 | 관찰 가능한 결과 · 실패 흐름 | 요구 6개 모두 시나리오가 있다. 모델 실패와 다음 제출 재시도도 시나리오로 있다 | ✅ | — |
| A2-2 | 새로 더한 규칙에 시나리오가 없음 | 하위 건의 언어 물려받기, `/initiate` 의 언어, 형식이 있을 때의 빈 입력은 본문에만 있다. 앞의 둘은 시험이 있다(`tests/test_instance_naming.py:216, 234`) | ⚠️ | 시나리오를 하나씩 더한다 |
| A2-3 | 서비스 단계가 빠짐 | serviceTask 는 `handle_service_workitem` 이 곧바로 DONE 으로 저장하고 이름 짓기를 부르지 않는다(`workitem_processor.py:5294`). 스펙에 언급이 없다 | ⚠️ | 서비스 단계에서는 짓지 않는다고 예외에 적는다 |
| A3-1 | 개인정보 · 시간 제한 · 설명서 | 연락처와 민감 정보를 빼라는 지시가 두 프롬프트에 있다. 공통 제한 시간을 쓰는 까닭은 D1 에, API 칸은 README 에 있다. 새 환경 변수는 없다 | ✅ | — |
| A3-2 | `/generate-name` 의 권한 · 사용 한도 | 이 요청의 입력 칸을 늘렸지만 권한과 사람별 · 회사별 상한은 스펙과 design 에 없다. 기존 경로를 넓힌 것이다 | ⚠️ | 기존 경로의 정책을 그대로 따른다는 점과 그 근거를 design 에 한 줄 적는다 |
| A4 | 기존 스펙과의 충돌 | `openspec/specs/` 가 없고 델타는 ADDED 뿐이다 | ✅ | — |
| A5 | 열린 다른 change 와 겹침 | 이 저장소에는 다른 change 가 없다. 함께 가는 Lite `instance-name-ai` 는 작업 폴더 밖이라 확인 못 함 | ⚠️ | Lite 쪽 검증에서 `name_language` · `generated` 계약을 맞춰 본다 |

## B. 설계
| # | 항목 | 근거(파일 · 모듈) | 판정 | 조치 제안 |
|---|---|---|---|---|
| B1-1 | 이름 짓기 재사용 | 기존 `semantic_naming` 을 넓혔다. 루트 파일은 다시 내보내기만 하고 `/generate-name` 도 같은 함수를 쓴다. 본판의 다른 저장소는 확인 못 함 | ✅ | — |
| B1-2 | 변수의 두 꼴 읽기가 겹침 | `name_language_of` · `_has_name_language` 가 목록 · 사전 꼴을 직접 푼다. 같은 일을 `mapper_runtime.read_variables_data` 가 이미 한다(`mapper_runtime.py:9`) | ⚠️ | 그 함수를 쓰거나, 루트에서도 불러 쓰는 모듈이라 따로 둔 까닭을 적는다 |
| B2-1 | 하위 건 이름의 언어 | 다중 인스턴스 계획기는 까닭을 「한국어로」 쓰라고 고정돼 있다(`workitem_processor.py:3385`). 까닭 있는 이름은 유지되므로, 언어를 물려받아도 영어 건의 하위 건 이름은 한국어로 남는다 | ⚠️ | 계획기에 이름 언어를 넘기거나 이번 범위 밖이라고 적는다 |
| B2-2 | 저장할 때 이름 형식을 못 읽음 | `_persist_process_data` 는 `process_definition.instanceNamePattern` 을 읽는다(`workitem_processor.py:1931`). `ProcessDefinition` 에는 그 칸이 없어(`process_definition.py:105`) 늘 빈 값이다. 보통은 새 이름과 지금 이름이 같아 드러나지 않는다 | ⚠️ | 모델에 칸을 더하거나 형식을 인자로 넘겨 D2 와 맞춘다 |
| B2-3 | 병렬 덮어쓰기 · 알림의 uuid 떼기 | design Risks 와 D5 에 까닭과 회복 방법이 적혀 있다 | ⚠️ | 그대로 둔다(위임 판단) |
| B3-1 | 뜻을 규칙으로 판정하는가 | `needs_instance_name` 은 아는 값과의 비교와 자기 uuid 포함 여부만 본다. 새 코드에 이름의 뜻을 읽는 정규식 · 낱말 목록이 없다 | ✅ | — |
| B3-2 | 채팅 대체 이름의 낱말 목록 | `semantic_naming.py:30` 이 「만들어 줘」 같은 어미를 자른다. design 에 범위 밖 · 다음 일로 적혀 있다 | ⚠️ | 후속 일감으로 남긴다 |
| B3-3 | design 형식 · 여러 대 | classDiagram · sequenceDiagram · 「배포 변화 없음」 · 여러 사용자 절이 있다. 상태는 DB 에 있다 | ✅ | — |
| B3-4 | 저장소의 원칙 문서 | `openspec/config.yaml` · `openspec/schemas/` · `CLAUDE.md` · `AGENTS.md` 가 없어 사용자 원칙으로만 판정했다. tasks.md 가 없는 까닭은 record 에 있다. `.gitignore:179` 가 `openspec/` 을 무시한다 | ⚠️ | 뒤에 더한 문서도 `git add -f` 로 들어갔는지 본다 |
| B4-1 | 형식에 넘기는 인스턴스 id 가 시나리오와 다름 | 시나리오는 「uEngine_<%=instance.instanceId%>」가 「uEngine_<이 건의 uuid>」가 된다고 한다. 코드는 `<정의 id>.<uuid>` 전체를 넘긴다(`semantic_naming.py:288`, `workitem_processor.py:4974`). 한국어 이름은 50자에서 잘린다(`:250`). `uEngine_sales_activity_process.<uuid>` 는 67자라 uuid 뒤가 잘리고, 다시 지어지지도 않는다. 시험은 uuid 만 넘기거나 모델 대역이 uuid 를 답해 이를 못 잡는다 | ❌ | 넘길 값을 uuid 로 할지 전체 id 로 할지 정해 스펙과 맞춘다. 형식이 있으면 길이 제한을 늘리고, 실제 id 로 `resolve_instance_name` 시험을 더한다 |
| B4-2 | 되채우기 계획이 대체 이름을 못 고침 | 계획 2-3 은 `resolve_instance_name` 을 부른다. 「<정의 이름> · {…」는 기계적인 값이 아니어서 이 함수는 모델 없이 옛 이름을 돌려준다(`semantic_naming.py:273`). 대상 189건 중 156건이 그대로 남는다. 계획만 있고 실행은 범위 밖이다 | ⚠️ | 후보를 확인한 뒤 `generate_instance_name` 을 직접 부르도록 고친다 |
| B4-3 | 되채우기 세기에서 하위 건 이름이 빠짐 | 스펙은 「:<실행 범위>」도 기계적인 값으로 본다. design 의 SQL 에는 이 조건이 없다 | ⚠️ | `n = ':' \|\| execution_scope` 조건을 더하고 다시 센다 |
| B4-4 | 나머지 요구와 설계의 일치 | 단계 판정 프롬프트의 이름 규칙 제거, 대체 이름 저장 안 함, `generated` 답, 두 시작 요청의 언어 저장이 D1 · D3 · D4 · D6 과 코드에 모두 있다 | ✅ | — |

## 고칠 것
1. **A1-1** — 이름 형식이 역할 endpoint(이메일일 수 있음)를 부를 때 연락처 금지와 형식 중 무엇이 우선인지 정해 스펙과 프롬프트에 적는다.
2. **B4-1** — 형식에 넘기는 `instance.instanceId` 값을 시나리오와 맞추고, 형식으로 지은 이름이 50자에서 잘리지 않게 한다. 실제 꼴의 인스턴스 id 로 시험한다.

## 사람에게 물을 것
없음

판정: 고칠 것 2 · 물을 것 0

<!-- spec-check · 2026-12-25 15:07 · 단계 all · 모델 opus · 103초 · docs=8cfb6f00968996f3 · 이 파일은 spec-check.py 가 씀 — 손으로 판정을 바꾸지 않는다 -->
