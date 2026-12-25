# 기록 — instance-semantic-naming

## 요청 · 첨부

- 2026-12-25 13:56 PO 채팅. 같은 날 화면 기록 13:37 을 함께 보냈다. 그 화면에서는 보드 카드와 업무 화면의 건 이름이 uuid 로 보여 서로 구분되지 않았다.
  - 요청 원문: 「프로세스 제목들이 뭔가 의미있는 이름들로 남아야 하는데 … uuid 는 의미로 구분이 안된다. 이름을 구분될 수 있는 명칭을 작명하는 AI 단계가 있어야 하는데. completion 이나 어딘가 그런게 있나?」
  - 해석은 proposal.md 에 있다.
- 함께 가는 change 는 process-gpt-lite `instance-name-ai` 다.

## 피드백

- 2026-12-25 16:11 spec-check 4회차에서 고칠 것 1 이 나와 처리했다.
  - B4-1: LLM 키가 없으면 `/generate-name` 이 모델을 만들다 500 을 냈다. 이제 모델을 만들지 못하면 이름 짓기의 실패로 보고 대체 이름과 `generated: false` 로 답한다(`process_engine._model_for_naming`). 키가 없을 때의 시험을 더했다(건 · 채팅 둘 다).
- 2026-12-25 16:08 spec-check 3회차에서 고칠 것 1 이 나와 처리했다.
  - B4-1: 이름 형식을 읽는 곳을 `name_pattern_of` 하나로 모았다. 짓는 쪽(`resolve_instance_name`)과 저장하는 쪽(`_persist_process_data` → `needs_instance_name`)이 같은 함수를 쓴다. 그래서 형식 칸이 「null」이면 저장하는 쪽도 형식이 없는 것으로 읽는다. 형식이 「null」이고 이름이 「<옛 정의 이름>_<uuid>」인 진행 중 건에 새 이름이 저장되는지 시험했다. 형식이 id 를 넣게 한 건은 그대로 둔다.
- 2026-12-25 15:07 spec-check 2회차에서 고칠 것 2 가 나와 모두 처리했다.
  - A1-1: 연락처를 빼는 규칙이 이름 형식보다 앞선다. 형식에는 역할 이름만 넘기고 담당자 endpoint(이메일)는 넘기지 않는다. 이를 스펙과 프롬프트에 적었다.
  - B4-1: 형식의 `instance.instanceId` 는 엔진의 인스턴스 id 그대로로 하고 시나리오를 맞췄다. 형식 이름은 160자까지 두어 잘리지 않는다. 실제 꼴의 id 로 시험을 더했다.
  - 함께 고친 ⚠️:
    - design · README 의 「사람 단계」 문구(A1-2), key 이름의 범위(A1-3)
    - 시나리오 셋: 시작만 하는 요청 · 하위 건 언어 · 형식이 있으면 빈 입력도 짓기(A2-2)
    - 서비스 단계는 이름을 짓지 않음(A2-3)
    - `/generate-name` 의 접근 · 한도는 기존 규칙 그대로(A3-2)
    - 변수 두 꼴을 직접 읽는 까닭(B1-2)
    - 하위 건 까닭은 한국어 고정 — 다음에 할 일(B2-1)
    - 정의 모델에 `instanceNamePattern` 칸을 더함(B2-2)
    - 되채우기에서 대체 이름은 `generate_instance_name` 을 곧바로 부름(B4-2)
    - 세기 쿼리에 까닭 없는 하위 건을 더함(B4-3, 다시 세니 0)
  - 실제 실행: 이 작업 트리의 `/generate-name` 을 로컬 Ollama `qwen2.5-coder:7b` 로 띄워 돌렸다(운영 모델 아님).
    - 한 · 영 이름은 `generated: true` 였다.
    - 전화 · 이메일이 든 본문에서도 이름에 연락처가 들어가지 않았다.
    - 이름 형식은 이 7B 모델이 따르지 않았다(「견적 요청 · 금형 40벌」).

- 2026-12-25 14:46 spec-check(verify.md)에서 고칠 것 3 이 나왔다. 처리한 것:
  - A1-1: 「모델이 없을 때」 시나리오의 결과를 받은 프로세스 이름 「Quote request · …」에 맞췄다.
  - B4-1: 변수 매핑 뒤 `variables_data` 가 사전 꼴이어도 `name_language_of` 가 읽는다. 시험 2건을 더했다.
  - B4-2: `/initiate` 도 `name_language` 를 받아 남긴다. 시험 1건을 더했다.
  - 함께 고친 ⚠️:
    - 하위 건이 부모의 이름 언어를 물려받는다(A2-2).
    - 「단계가 제출될 때마다(사람 · 에이전트)」로 고쳐 쓰고, 자리 표시 · 하위 건 까닭 이름 · 되채우기만 다루는 이름을 예외로 적었다(A1-2 · A1-3 · A2-3).
    - 형식이 있으면 빈 입력도 짓는다(A1-4).
    - 프롬프트에 연락처 · 민감한 개인 정보를 빼라는 지시를 넣었다(A3-1).
    - 제한 시간은 단계 판정과 같은 모델 · 같은 제한이라는 까닭을 적었다(A3-2).
    - README 에 API 칸을 적었다(A3-3).
    - 알림의 `_<uuid>` 떼기를 적었다(B2-1).
    - 병렬 덮어쓰기는 스스로 회복된다고 위험에 적었다(B2-2).
    - `/generate-name` 이 `context` 를 받는다(B4-3).
    - D1 문구를 고쳤다(B4-4).
    - 채팅 대체의 낱말 목록은 다음에 할 일로 남겼다(B3-2).

## 결정 · 번호

- 갈래 A 로 진행했다. 곧바로 구현하고, 스펙 · 설계는 구현 뒤에 역으로 썼다. PO 요청이므로 proposal 승인은 없다.
- 가지는 origin/main 2e29a7e 에서 갈라졌다.
- 결정은 design.md D1~D6 이다. 따로 D-MMDD-NN 을 두지 않았다.
- 운영 SQL · 설정 바꿈은 없다(deploy.json 없음). 기존 건 되채우기는 design.md 「기존 건 되채우기 계획」에 계획만 적었고 실행하지 않았다.
- 이 저장소의 `.gitignore` 에 `openspec/` 이 들어 있다. 그래서 이 change 폴더는 `git add -f` 로 넣었다. `.gitignore` 에서 `openspec/` 을 뺄지는 PO 가 고를 일이다.

## 확인할 것의 답

- ① 실제 uuid 같은 이름이 생기는 길은 셋이다. 근거는 design.md Context 에 있다.
  - 옛 polling 이 이름을 「<정의 이름>_<uuid>」로 붙였다(07-20 커밋 `c10c844` 전 코드).
  - 그 뒤 코드는 이름이 정의 이름과 같을 때만 다시 지었다. 그래서 uuid 이름이 굳었다.
  - AI 가 실패했을 때의 대체 이름 「<정의 이름> · {…」도 저장돼 굳었다.
  - 단계 판정 프롬프트의 `processDefinitionId.key` 대체 규칙은 그 출력이 병합되지 않아 효과가 없는 글이었다. 다만 그보다 옛 코드에서는 key 를 자른 이름이 생겼다.
  - 로컬 개발 DB: 모든 건 684 가운데 기계적 33 · 대체 이름 156.
- ② instance_name_pattern 을 쓰는 정의는 로컬에 0건이다. 그래도 형식이 있으면 이름 짓기 단계가 그 형식을 따르게 했다(D5).

## 한 일

- **이름 짓기 한 단계**: `polling_service/semantic_naming.py`
  - `needs_instance_name` · `mechanical_instance_names`: 아는 값과 비교한다.
  - `generate_instance_name`: 한 · 영 프롬프트, 이름 형식을 따르고, 못 지으면 None 을 돌려준다.
  - `resolve_instance_name`: 뜻 있는 이름이면 그대로 두고, 기계적이면 짓고, 실패하면 자리 표시를 돌려준다.
  - `name_language_of` · `name_language_variable`.
  - 루트 `semantic_naming.py` 는 이 이름들을 다시 내보낸다.
- **polling**: `polling_service/workitem_processor.py`
  - 단계 판정 프롬프트에서 이름 규칙 · key 대체 · 이름 형식 입력을 지웠다.
  - handle_workitem 이 `resolve_instance_name` 을 부른다. 이름 언어는 건 변수에서, 이름 형식은 정의에서 읽는다.
  - `_persist_process_data` 는 지금 이름이 기계적일 때만 바꾼다.
- **시작 · 이름 요청**: `process_engine.py`
  - `/complete` 가 `name_language` 를 받아 건 변수 `__name_language` 로 남긴다.
  - `/initiate` 도 같은 `name_language` 를 받는다.
  - `/generate-name` 이 `kind: instance` 의 `language` · `pattern` · `context` 를 받고, `generated` 를 함께 돌려준다.
  - 하위 건은 부모의 이름 언어를 물려받는다(`inherit_name_language`).
- `README.md` 「건 이름」 절에 API 를 적었다.
- tasks.md 는 없다. 갈래 A(구현 뒤 역으로)라 할 일 목록 대신 이 기록의 「한 일」에 적었다.

## 시험

- `tests/test_instance_naming.py` 31건(새로 씀).
  - 언제 짓는가: 빔 · 정의 이름 · 정의 id · 인스턴스 id · uuid · 옛 「<정의>_<uuid>」 · 정의 이름이 바뀐 뒤의 같은 꼴 · 하위 건 「:0」.
  - 뜻 있는 이름은 그대로 둔다. 다른 건의 uuid 는 상관없다. id 를 넣는 형식은 작성자의 선택이다.
  - 프롬프트: 한국어 · 영어 · 형식과 값. id · key 가 없다.
  - 실패하면 None 이고, 빈 입력이면 모델을 부르지 않는다. 옛 호출자의 대체는 그대로다.
  - resolve: 그대로 둠 · 다시 지음 · 자리 표시 · 언어와 형식을 넘김.
  - 이름 언어: 건 변수에 남긴다 · 사전 꼴도 읽는다 · 하위 건이 물려받는다 · `/initiate` 도 받는다.
  - 프롬프트에 연락처 · 민감한 정보를 빼라는 지시가 있다.
  - `/generate-name` 이 형식이 부를 값(`context`)을 받는다.
  - 형식 이름은 실제 꼴의 인스턴스 id 로도 잘리지 않고, 다음 단계에서 다시 짓지 않는다. 형식이 있으면 빈 입력도 짓는다. 형식에는 연락처를 빼라는 규칙이 앞선다.
  - `/generate-name` 의 `generated`: true · false.
  - 형식 칸 「null」은 어디서나 형식 없음이다(3회차).
  - LLM 키가 없으면 `/generate-name` 은 500 이 아니라 대체 이름과 `generated: false` 다(4회차).
- `polling_service/tests/test_workitem_processor_unit.py` 이름 시험 13건(더함).
  - 정의 이름 → 첫 제출로 이름 · 옛 uuid 이름 다시 짓기 · 뜻 있는 이름은 모델 없이 그대로 · 이름 언어 en · 변수 매핑 뒤에도 en · 이름 형식이 프롬프트로 · AI 가 없으면 자리 표시.
  - 단계 판정 프롬프트에 이름 규칙이 없다.
  - persist: 옛 이름 바꿈 · 뜻 있는 이름 안 덮음 · NEW 이름 · 형식 「null」인 옛 uuid 이름 바꿈 · id 를 넣는 형식 이름은 그대로(3회차).
- 모두 돌린 결과: `tests` 340 passed, `polling_service/tests` 362 passed. 모델은 대역이다.

## 영상

- 데모: https://youtu.be/97dcQw-aZC8 · 2:21 · Lite 화면에서 본 이 change — 「＋ 신청」 뒤 시작 시각 → 이름 짓기 단계가 첫 입력으로 지은 이름 · 영어 화면 신청은 영어 이름(name_language en) · 한국어로 지은 이름은 그대로 — 대역: 이 저장소의 실제 /generate-name(process_engine.handle_generate_name)만 띄워 로컬 Ollama qwen2.5-coder 7B 로(운영 모델 아님) · 첫 제출에 이름을 넣는 polling 자리와 단계 진행은 Lite 의 fakeCompletion · 화면 · Lite 서버 · 개발 DB 는 실제 · 이름은 가상 · 일부 공개
- 구현 설명: https://youtu.be/HUZgQ-2ZIus · 3:11 · 원인 넷과 로컬 수 · 구성 · 판단 순서 · 이름 언어 · 고르지 않은 안 · 실제 화면 · 돌린 시험과 돌리지 않은 시험 · 되채우기는 계획만 — Lite instance-name-ai 와 함께 한 편 · 화면 사진은 Lite e2e 시험 사진(사진 속 새 이름은 시험의 이름 짓기 대역) · 일부 공개
- 제작 파일 삭제 · 2026-12-25 16:00 · 지운 곳 10곳 · 244.7 MB

## 검증

## 영상 요청

- 영상 · 2026-12-25 14:48 · 만드는 중 · 에이전트가 녹화
- 검증 · 2026-12-25 14:46 · 단계 A+B · 고칠 것 3 · 물을 것 0 → 곧바로 구현하는 change — 계획 검토 없이: 고칠 것은 구현자가 고치고, 물을 것은 오케스트레이터가 사용자에게 (verify.md)
- 검증 · 2026-12-25 15:07 · 단계 A+B · 고칠 것 2 · 물을 것 0 → 곧바로 구현하는 change — 계획 검토 없이: 고칠 것은 구현자가 고치고, 물을 것은 오케스트레이터가 사용자에게 (verify.md)
- 검증 · 2026-12-25 15:16 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 곧바로 구현하는 change — 계획 검토 없이: 고칠 것은 구현자가 고치고, 물을 것은 오케스트레이터가 사용자에게 (verify.md)
- 검증 · 2026-12-25 16:09 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 곧바로 구현하는 change — 계획 검토 없이: 고칠 것은 구현자가 고치고, 물을 것은 오케스트레이터가 사용자에게 (verify.md)
- 검증 · 2026-12-25 16:13 · 단계 A+B · 통과 (verify.md)
- 검증 · 2026-12-25 16:15 · 단계 A+B · 통과 (verify.md)

## 검수 요청

- 검수 요청 · 2026-12-25 16:18
