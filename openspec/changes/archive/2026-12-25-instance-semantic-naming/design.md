# ADR: 건 이름은 이름 짓기 한 단계(semantic_naming)가 짓는다 · 기계적인 이름은 아는 값과 비교해 가린다 · 이름 언어는 건과 함께 남긴다

- 상태: 제안 · 2026-12-25
- 결정 기록: 이 문서의 D1~D6(따로 D-MMDD-NN 을 두지 않음). 근거는 2026-12-25 PO 채팅과 같은 날 화면 기록 13:37.
- 스펙: `openspec/changes/instance-semantic-naming/specs/instance-naming`. 새 능력이며 요구사항 6개를 더한다.
- 함께 가는 change: process-gpt-lite `openspec/changes/instance-name-ai`. Lite 가 이름 언어를 넘기고, 지도 건 이름을 이 단계에 맡기며, 이름이 생기기 전에는 화면에 「<프로세스> · <시작 시각>」을 보인다.
- PR: uengine-oss/process-gpt-completion(가지 `feat/instance-semantic-naming`)

## Context

PO 가 본 화면은 이랬다. 보드 카드와 업무 화면의 건 이름이 「영업활동 프로세스_5beb2108-…」처럼 uuid 로 보여 건끼리 구분되지 않았다. 원인을 코드 · git 기록 · 로컬 개발 DB 에서 확인했다.

1. **옛 엔진이 붙인 uuid 이름**
   - 2026-07-20 커밋 `c10c844` 전의 polling 은 첫 제출 때 이름을 `processDefinitionName + "_" + process_instance_id.split('.')[1]` 로 붙였다(`git show c10c844 -- polling_service/workitem_processor.py`).
   - 그보다 앞서는 단계 판정 프롬프트에 「instance_name_pattern 이 없으면 `processDefinitionId.key` 로 20자 이하」라는 규칙이 있어, 정의 key 를 자른 이름(「sales_activity_pro」 같은 꼴)이 생겼다.
2. **uuid 이름이 다시 지어지지 않음**
   - `c10c844` 에서 `generate_semantic_name`(「프로세스명 · 입력 요약」)이 들어왔다.
   - 그런데 다시 짓는 조건이 「지금 이름 == 정의 이름」뿐이었다. 그래서 이미 `<정의 이름>_<uuid>` 가 붙은 건은 끝날 때까지 그 이름이었다.
   - `_persist_process_data` 도 같은 조건(상태 NEW · 이름 빔 · 정의 이름과 같음)으로만 이름을 바꿨다.
3. **AI 를 못 쓸 때의 대체 이름이 굳음**
   - 모델 호출이 실패하면 `fallback_semantic_name` 이 「<정의 이름> · {"폼 키": "값…」처럼 입력 JSON 을 잘라 붙였다.
   - 이 이름은 정의 이름과 다르므로, 한 번 저장되면 다시 지어지지 않았다.
4. **단계 판정 프롬프트의 이름 규칙은 죽은 글**
   - 단계 판정 결과에서 실제로 쓰는 값은 `completedActivities` 뿐이고, `instanceName` 은 handle_workitem 이 따로 정한 값으로 채워졌다.
   - 그래서 프롬프트의 「Instance Name」 규칙과 이름 형식(`instance_name_pattern`) 입력은 아무 효과가 없었다. 정의에 이름 형식이 있어도 무시됐다.

로컬 개발 DB(지운 건 제외, 2026-12-25)에서 센 값은 다음과 같다.

| | 건 수 |
|---|---|
| 모든 건 | 684 |
| 기계적인 이름(빔 · 정의 이름 · 정의 id · 인스턴스 id · 그 uuid · 이 건의 uuid 를 품음) | 33 |
| AI 대체 이름(「<정의 이름 앞 24자> · {…」) | 156 |
| 고칠 대상 합 | 189 |
| 이름 형식(instanceNamePattern)을 쓰는 정의 | 0 |

- uuid 이름 가운데 일부는 07-20 뒤에 시작된 건이다(07-26 까지). 옛 이미지가 로컬에 오래 돌았기 때문이다.
- 07-21 전에 시작한 건은 8건뿐이다.
- 하위 건 이름은 `f"{mi_reason}:{execution_scope}"` 이다. 까닭이 비면 「:0」만 남는다.

## Goals / Non-Goals

**Goals:**
- 건 이름을 정하는 곳을 이름 짓기 한 단계(`semantic_naming`)로 모은다. 단계 판정 프롬프트는 이름을 정하지 않는다.
- 이름이 비었거나 기계적인 값이면 다음 단계 제출(사람 · 에이전트) 때 그 제출 값으로 다시 짓는다. 뜻 있는 이름은 모델을 부르지 않고 그대로 둔다.
- 기계적인 값인지는 이 건에 대해 엔진이 아는 값과의 비교로만 가린다. 뜻을 정규식 · 규칙으로 판단하지 않는다.
- 이름 언어(ko · en)를 건과 함께 남겨 Lite 영문판도 같은 단계를 쓴다.
- 정의의 이름 형식이 있으면 그 형식을 이름 짓기 단계에 넘긴다.
- AI 가 못 지었을 때 대체 이름을 저장하지 않는다.
- `/generate-name` 이 AI 가 지은 이름인지 알려 준다.

**Non-Goals:**
- 운영 DB 의 기존 건 이름을 다시 쓰는 일. 아래 「기존 건 되채우기 계획」에 계획만 둔다.
- 사람이 건 이름을 고치는 화면.
- 채팅 이름(`kind: chat`) 짓기는 바꾸지 않는다.

## Decisions

### 한눈에

| # | 결정 | 버린 길 |
|---|---|---|
| D1 | 이름은 handle_workitem 의 이름 짓기 단계 `resolve_instance_name` 하나가 정한다. 단계 판정 프롬프트에서 이름 규칙 · key 대체 · 이름 형식 입력을 지운다 | 단계 판정 프롬프트가 이름도 내게 두기 · 시작 때 한 번만 짓기 |
| D2 | 기계적인 이름 = 이 건에 대해 아는 값과 같음(`needs_instance_name`) | uuid 모양을 정규식으로 찾기 · 모델에게 「뜻 있는 이름인가」 묻기 |
| D3 | AI 가 못 지으면 자리 표시(정의 이름)를 그대로 두고 다음 제출에서 다시 짓는다 | 대체 이름 저장(지금까지) |
| D4 | 이름 언어 = 시작 요청의 `name_language` → 건 변수 `__name_language` | Lite 가 따로 지어 덮어쓰기 · 회사 설정 언어 · 새 열 |
| D5 | 이름 형식은 이름 짓기 프롬프트에 넘기고, 형식이 부를 값(id 등)도 함께 준다 | 형식 문법을 코드로 해석해 채우기 |
| D6 | `/generate-name` 답에 `generated` 를 더한다(`name` 은 그대로) | 실패면 오류 코드 · 빈 이름 |

### D1 이름 짓기 한 단계

- `polling_service/semantic_naming.py` 의 `resolve_instance_name` 이 한 곳에서 정한다.
  1. 지금 이름이 뜻 있는 이름이면 그대로 돌려준다. 모델은 부르지 않는다.
  2. 기계적인 이름이면 `generate_instance_name` 으로 이번 제출 값에서 이름을 짓는다.
  3. 짓지 못하면 지금 이름(없으면 정의 이름)을 그대로 돌려준다.
- `workitem_processor.handle_workitem` 은 단계 제출마다(사람 · 에이전트 단계, 서비스 단계는 빼고) 이 함수를 부른다. 서비스 단계는 `handle_service_workitem` 이 곧바로 DONE 으로 저장하므로 이름을 짓지 않는다. 그 건의 이름은 다음 단계에서 짓는다.
  - 예전에도 같은 자리에서 `fetch_process_instance` 로 지금 이름을 읽었으므로 읽기가 늘지 않는다.
  - 모델은 이름이 기계적인 동안에만 불린다.
- `_persist_process_data` 는 다음 둘이 모두 맞을 때만 이름을 바꾼다. 그래서 뜻 있는 이름은 덮어쓰지 않는다.
  - 새 이름이 지금 이름과 다르다.
  - 상태가 NEW 이거나 지금 이름이 기계적이다(`needs_instance_name`).
- 이름 짓기는 단계를 판정하는 모델과 같은 모델(`get_model` · `create_llm` 공통 제한 시간)을 쓴다. 모델이 멈추면 단계 판정도 같이 멈춘다. 그래서 이름 짓기에만 짧은 제한 시간을 따로 두지 않았다. 모델이 없을 때 이름 짓기는 예외를 받아 곧 None 을 돌려준다.
- 단계 판정 프롬프트에서 지운 것: 「- instance_name_pattern」 입력, 규칙 「2) Instance Name … fallback to processDefinitionId.key」, 체인 입력 `instance_name_pattern`. 다중 인스턴스 계획기(`chain_input_next`)의 `instance_name_pattern` 은 하위 건 까닭을 짓는 데 쓰이므로 그대로 둔다.

**선택하지 않은 안:**
- 단계 판정 프롬프트가 이름도 내게 하기 — 그 출력의 `instanceName` 은 이미 병합되지 않았다(Context 4). 이름 규칙과 단계 판정이 한 프롬프트에 섞여 있어서 key 대체 같은 규칙이 끼어들었다.
- 시작(`create_process_instance`) 때 한 번 짓기 — 시작 요청은 polling 과 따로 돌고, 그 건을 구분할 입력은 첫 단계 제출에서 생긴다. 시작 때 지으면 정의 이름과 다를 것이 없다.

### D2 기계적인 이름은 아는 값과의 비교로만

- `mechanical_instance_names` 는 이 건에 대해 엔진이 아는 값의 집합이다.
  - 정의 이름 · 정의 id · 인스턴스 id
  - 인스턴스 id 의 마지막 `.` 뒤(uuid)
  - 「<정의 이름>_<uuid>」
  - 하위 건이면 「:<실행 범위>」
- `needs_instance_name` 이 참이 되는 경우는 셋이다.
  - 이름이 비었다.
  - 이름이 위 집합에 있다.
  - 정의에 이름 형식이 없는데 이름이 이 건 자신의 uuid 를 품었다. 정의 이름이 그 뒤에 바뀐 옛 「<옛 정의 이름>_<uuid>」를 위한 것이다.
- 다른 건의 uuid 나 사람이 쓴 이름은 집합에 없으므로 그대로 남는다.

**선택하지 않은 안:**
- uuid 모양을 정규식으로 찾기 — 뜻을 규칙으로 판단하는 일이다. 사람이 이름에 쓴 주문 번호 · 다른 건의 id 까지 걸린다.
- 모델에게 「이 이름이 뜻 있나」 묻기 — 단계마다 모델을 부르고, 같은 이름의 판정이 흔들린다.

### D3 못 지으면 저장하지 않는다

- `generate_instance_name` 은 모델이 없거나, 답이 비었거나, 입력이 비어 있으면 None 을 돌려준다. 입력이 비면 모델을 부르지도 않는다.
- 그때 `resolve_instance_name` 은 자리 표시 이름을 돌려준다. 그 이름은 여전히 기계적이므로 다음 제출 때 다시 짓는다.
- `generate_semantic_name` 의 옛 대체(`fallback_semantic_name`)는 다른 호출자를 위해 남긴다. `/generate-name`, 그리고 채팅 이름이 그 호출자다.

**선택하지 않은 안:** 대체 이름을 저장하기(지금까지). 로컬에서 156건이 「<정의 이름> · {"case_id": …」로 굳었다. 정의 이름과 다르므로 예전 조건으로는 다시 지어지지 않는다.

### D4 이름 언어는 건과 함께 남긴다

- 시작 요청 둘 다 `name_language` 를 `create_process_instance` 에 넘긴다. 하나는 시작과 첫 제출을 함께 하는 `submit_workitem`(`/complete`), 다른 하나는 시작만 하는 `initiate_workitem`(`/initiate`)이다.
- `create_process_instance` 는 그 값을 건 변수(`variables_data`)에 `{"key":"__name_language","name":"이름 언어","value":"en"}` 으로 남긴다. 시작 이벤트를 남기는 `__start_event_id` 와 같은 자리다.
- polling 은 `name_language_of(variables_data)` 로 읽는다. 값이 `en` 이거나 `en-` 으로 시작하면 영어, 그 밖은 한국어다.
  - 변수 매핑이 한 번 저장되면 `variables_data` 가 `[{key, value}]` 목록에서 `{key: value}` 사전으로 바뀐다(`mapper_runtime.merge_variables_data`). 그래서 두 꼴을 모두 읽는다.
- 하위 건(callActivity · 다중 인스턴스)을 만들 때는 `inherit_name_language` 로 부모 건의 이름 언어를 물려준다. 부모에 남긴 값이 있을 때만이다.
  - 다중 인스턴스 계획기가 붙이는 하위 건의 까닭(「<까닭>:<범위>」)은 지금도 한국어로 쓰라고 정해져 있다. 그래서 영어 건의 하위 건 이름은 까닭이 있으면 한국어로 남는다. 계획기에 이름 언어를 넘기는 일은 이 change 범위 밖이며, 다음에 할 일로 둔다.
- 두 꼴을 읽는 일은 `mapper_runtime.read_variables_data` 도 한다. 그런데 `semantic_naming` 은 루트(`semantic_naming.py` → `polling_service.semantic_naming`)에서도 불러 쓰는 모듈이다. 그래서 polling 경로에서만 풀리는 `mapper_runtime` 을 불러오지 않고, 이름 언어 한 칸만 직접 읽는다.
- 프롬프트 두 판:
  - 한국어 판은 「한국어로 씁니다」, 영어 판은 「Write it in English」. 최대 길이는 ko 50 · en 70.
  - 두 판 모두 「<프로세스 이름> · <입력 요약>」 꼴로 쓰고, 같은 프로세스의 다른 건과 구분되게 지으라고 한다.
  - 이름은 여러 사람이 보는 목록 · 알림에 나온다. 그래서 두 판 모두 연락처(전화 · 이메일 · 주소)와 민감한 개인 정보(건강 · 급여 · 주민등록번호 · 계좌번호)를 넣지 말라고 한다.

**선택하지 않은 안:**
- Lite 가 `/generate-name` 으로 영어 이름을 지어 polling 뒤에 덮어쓰기 — polling 과 앞뒤가 다투고, 덮어써도 되는지 판단하는 규칙이 Lite 에 다시 생긴다. 예전 Lite 의 한글 정규식이 그런 규칙이었다.
- 회사 설정의 언어 — 한 회사 안에서도 사람마다 화면 언어가 다르다(영문판 · 한국어판).
- `bpm_proc_inst` 에 새 열 — 스키마를 바꿔야 하고 운영 SQL 이 필요하다. 변수 목록에는 이미 같은 쓰임(`__start_event_id`)이 있다.

### D5 이름 형식은 이름 짓기 단계로

- 정의에 이름 형식(`instanceNamePattern`)이 있으면 프롬프트에 그 형식을 넣는다. 기본 꼴 대신 형식을 그대로 따르라고 쓴다.
- 형식이 부를 수 있는 값도 함께 준다.
  - `instance.instanceId`: 엔진의 인스턴스 id 그대로(「<정의 id>.<uuid>」)
  - `definition.id` · `definition.name`
  - 역할 이름. 담당자 endpoint(이메일)는 넘기지 않는다. 연락처를 빼는 규칙이 형식보다 앞서므로, 형식이 연락처를 부르면 그 자리는 역할 이름으로 채우라고 프롬프트에 쓴다.
- 형식으로 지은 이름은 160자까지 둔다. 기본 꼴의 50 · 70자로 자르면 인스턴스 id 를 넣는 형식이 깨지기 때문이다.
- 정의 모델(`ProcessDefinition`)에 `instanceNamePattern` 칸을 더했다. 그래서 `_persist_process_data` 의 다시 확인도 형식을 읽는다. 전에는 이 칸이 모델에 없어 늘 빈 값이었다.
- 형식이 없으면 이 값들을 주지 않는다. key · uuid 대체가 다시 생기지 않게 하려는 것이다.
- 형식이 id 를 넣게 한 정의는 그 이름을 기계적인 값으로 보지 않는다(D2). 형식 칸의 「null」 · 빈 값은 형식이 없는 것이다. 짓는 쪽과 저장하는 쪽이 같은 `name_pattern_of` 로 읽는다(검증 3회차 B4-1).
- 형식이 있으면 입력이 비어도 이름 짓기 단계를 부른다. 형식과 값만으로 지을 수 있기 때문이다.
- `/generate-name` 은 `context`(형식이 부를 값)를 함께 받는다.
- 알려 둘 것: 휴대폰 알림의 건 이름 정리(`fcm_service/recipients.py readable_instance_name`)는 끝의 `_<uuid>` 를 뗀다. 형식의 `instance.instanceId` 는 인스턴스 id 전체(`<정의 id>.<uuid>`)다. 그래서 형식 「QT-<%=instance.instanceId%>」로 지은 「QT-quote.<uuid>」는 알림에서 「QT-quote」로 보인다. 이 change 는 그 정리를 바꾸지 않는다. 지금 형식을 쓰는 정의가 없기 때문이다.

**선택하지 않은 안:** 형식 문법(`<%=…%>`)을 코드로 해석해 채우기. 예전에도 형식은 모델 프롬프트로만 넘겼고, 이 저장소에 그 문법을 채우는 코드는 없다. 지금 형식을 쓰는 정의가 로컬에 0건이라 새 해석기를 둘 근거가 약하다.

### D6 `/generate-name` 의 `generated`

- `kind: instance` 이면 `language` · `pattern` 을 받아 `generate_instance_name` 을 부른다.
- 답은 `{"name": <지은 이름 또는 옛 대체 이름>, "generated": <모델이 지었나>}` 이다.
- 채팅 이름은 대체 이름과 다를 때 `generated: true` 다.
- LLM 키가 없어 모델을 만들지 못해도 오류(500)가 아니라 대체 이름과 `generated: false` 로 답한다. 모델을 만드는 일도 이름 짓기의 실패로 본다(검증 4회차 B4-1).
- `name` 은 그대로이므로 예전 호출자(vue3 등)는 바뀌지 않는다. Lite 지도 엔진은 `generated: true` 일 때만 이름을 넣는다.

- 접근과 사용 한도는 기존 `/generate-name` · `/complete` 와 같은 배치 규칙을 따른다. 이 change 는 입력 칸(`language` · `pattern` · `context`)과 답의 칸(`generated`)만 더했다.

**선택하지 않은 안:** 못 지으면 오류 코드나 빈 이름을 주기 — 예전 호출자가 깨진다.

## 그림

### 구조

```mermaid
classDiagram
  class SemanticNaming["polling_service/semantic_naming.py"] {
    <<module>>
    +needs_instance_name(current_name, process_name, definition_id, instance_id, execution_scope, pattern) bool
    +mechanical_instance_names(...) set
    +resolve_instance_name(model, current_name, ..., source, language, pattern) str
    +generate_instance_name(model, source, process_name, language, pattern, context) str|None
    +name_language_of(variables_data) str
    +name_language_variable(language) dict|None
    +generate_semantic_name(model, kind, source, process_name, language, pattern) str
    +fallback_semantic_name(kind, source, process_name) str
  }
  class WorkitemProcessor["polling_service/workitem_processor.py"] {
    <<module>>
    +handle_workitem(workitem)
    -_persist_process_data(process_instance, process_result, ...)
  }
  class ProcessEngine["process_engine.py"] {
    <<module>>
    +submit_workitem(input)
    +create_process_instance(..., name_language)
    +handle_generate_name(request)
  }
  class ProcInst["bpm_proc_inst"] {
    <<table>>
    proc_inst_id text
    proc_inst_name text
    variables_data jsonb
  }
  WorkitemProcessor --> SemanticNaming : resolve · needs · name_language_of
  ProcessEngine --> SemanticNaming : generate_instance_name · name_language_variable
  ProcessEngine --> ProcInst : 만들 때 이름 = 정의 이름 · __name_language
  WorkitemProcessor --> ProcInst : 기계적인 이름일 때만 바꿈
```

### 흐름

```mermaid
sequenceDiagram
  participant L as Lite · vue3
  participant E as completion /complete
  participant P as polling handle_workitem
  participant N as semantic_naming
  participant M as 모델
  participant D as bpm_proc_inst
  L->>E: 시작 + 첫 제출(name_language: en)
  E->>D: 이름 = 정의 이름, 변수 __name_language = en
  P->>D: 지금 이름 · 변수 읽기
  P->>N: resolve_instance_name(지금 이름, 제출 값, en, 형식)
  alt 뜻 있는 이름
    N-->>P: 그대로(모델 안 부름)
  else 기계적인 이름
    N->>M: 이름 짓기 프롬프트(en · 형식)
    alt 지음
      M-->>N: {"name": "Leave request · Yoon, Dec 29"}
      N-->>P: 새 이름
      P->>D: 이름 바꿈(지금 이름이 기계적일 때만)
    else 실패 · 빈 답
      N-->>P: 자리 표시 그대로(다음 제출에서 다시)
    end
  end
  L->>E: POST /generate-name(지도 건)
  E-->>L: {name, generated}
```

### 배포

배포 변화 없음. 같은 completion 이미지가 바뀔 뿐이며 새 서비스 · 환경 설정 · SQL 은 없다.

## 여러 사용자 · 여러 대일 때

- 상태는 모두 `bpm_proc_inst` 에 있다. 이름 언어는 건 변수에 있으므로, 시작 요청을 받은 파드와 단계를 처리하는 polling 파드가 달라도 같은 언어를 읽는다.
- polling 작업자가 여러 대면 할 일 하나는 한 작업자가 맡는다(기존 할 일 잡기 규칙).
  - 같은 건의 병렬 두 단계가 거의 동시에 제출되면, 두 작업자가 각자 기계적인 이름을 보고 둘 다 이름을 지을 수 있다. 이때 나중 저장이 남는다.
  - 둘 다 뜻 있는 이름이라 구분이 깨지지 않으므로 그대로 둔다.
- 모델 호출은 이름이 기계적인 동안의 제출에만 있다. 뜻 있는 이름이 붙으면 건마다 문자열 비교뿐이다.

## 기존 건 되채우기 계획(실행하지 않음)

운영 DB 에는 쓰지 않았고 운영 SQL 도 돌리지 않았다. 아래 숫자는 로컬 개발 DB 에서만 센 것이다. 실행은 PO 승인 뒤 따로 한다.

### 1. 대상 수 세기(읽기만)

```sql
with t as (
  select i.tenant_id, i.proc_inst_id, i.proc_inst_name n, i.proc_def_id, d.name dn, i.execution_scope sc,
         nullif(reverse(split_part(reverse(i.proc_inst_id), '.', 1)), i.proc_inst_id) as sfx,   -- 마지막 '.' 뒤(uuid)
         coalesce(nullif(d.definition->>'instanceNamePattern', ''), 'null') <> 'null' as has_pattern
  from bpm_proc_inst i
  left join proc_def d on d.id = i.proc_def_id and d.tenant_id = i.tenant_id
  where not coalesce(i.is_deleted, false)
)
select tenant_id,
  count(*) filter (where coalesce(trim(n), '') = '' or n in (dn, proc_def_id, proc_inst_id, sfx)
                      or (sc is not null and n = ':' || sc)                                   -- 까닭 없는 하위 건
                      or (sfx is not null and position(sfx in coalesce(n, '')) > 0 and not has_pattern)) as mechanical,
  count(*) filter (where dn is not null and n like rtrim(left(dn, 24)) || ' · {%') as ai_fallback_candidate,
  count(*) as total
from t group by 1 order by 3 desc;
```

로컬 결과(2026-12-25 15:20): 모든 건 700(시험이 만들고 지우는 건 때문에 684~700 사이로 바뀜), 기계적 33(까닭 없는 하위 건 0), 대체 이름 후보 156, 합 189. 회사별로는 개발 회사가 188(32 + 156), 다른 시험 회사가 1 이다.

### 2. 바꾸기(이름 짓기 단계를 다시 부르는 한 번짜리 도구 · 아직 만들지 않음)

- SQL 로 이름을 직접 쓰지 않는다. 이름은 이 change 의 이름 짓기 단계가 짓는다.
- 도구는 회사마다, 50건씩 묶어 다음을 한다.
  1. 위 쿼리의 후보를 읽는다.
  2. 후보를 건마다 다시 확인한다.
     - 기계적 이름은 `needs_instance_name` 이 참인지 본다.
     - 대체 이름은 그 건의 첫 DONE 할 일 출력으로 `fallback_semantic_name` 을 다시 셈해 정확히 같을 때만 대상으로 삼는다. `like` 는 후보를 줄이는 데만 쓴다.
  3. 같은 첫 출력과 건 변수의 이름 언어로 이름을 짓는다.
     - 기계적 이름은 `resolve_instance_name` 을 부른다.
     - 대체 이름은 기계적인 값이 아니어서 `resolve_instance_name` 이 그대로 돌려준다. 그래서 2 에서 확인한 대체 이름은 `generate_instance_name` 을 곧바로 부른다.
     - 지은 이름이 없으면(모델 실패 · 입력 없음) 그 건은 건너뛴다.
  4. 백업 테이블 `bpm_proc_inst_name_backfill(proc_inst_id, tenant_id, old_name, new_name, at)` 에 먼저 넣는다.
  5. 다음 문장으로 바꾼다. 그 사이 사람이나 다음 단계가 바꾼 이름은 건드리지 않는다.
     ```sql
     update bpm_proc_inst set proc_inst_name = :new_name
      where proc_inst_id = :id and tenant_id = :tenant and proc_inst_name = :old_name;
     ```
- 모델 호출은 묶음마다 쉬어 가며 속도를 제한한다. 첫 회차는 `--dry-run` 으로 「건 · 옛 이름 → 새 이름」 목록만 낸다.

### 3. 되돌리기

```sql
update bpm_proc_inst i set proc_inst_name = b.old_name
  from bpm_proc_inst_name_backfill b
 where b.proc_inst_id = i.proc_inst_id and b.tenant_id = i.tenant_id
   and i.proc_inst_name = b.new_name;          -- 되채운 뒤 다시 바뀐 이름은 그대로
```

되채우고 30일 동안 아무 일이 없으면 백업 테이블을 지운다.

### 4. 아는 값으로는 못 찾는 것

07-20 전 프롬프트의 「`processDefinitionId.key` 20자 이하」 대체로 생긴 이름(「sales_activity_pro」 같은 꼴)은 정의 id 를 자른 것이다. 아는 값과 같지 않아서 이 계획에 잡히지 않는다. 이런 건까지 대상에 넣으려면 「그 배포 전에 시작한 건」처럼 날짜로 범위를 정해야 한다. 이 범위는 PO 가 정할 일이다.

## Risks / Trade-offs

- [대체 이름 대신 정의 이름이 남음] 모델을 오래 못 쓰면 건 이름이 정의 이름 그대로 남는다. → 화면(Lite)은 그동안 「<프로세스> · <시작 시각>」으로 구분해 보이고, 다음 제출 때 다시 짓는다.
- [이름이 늦게 생김] 이름은 첫 단계 제출 뒤에 생긴다. → 그 전에는 Lite 가 시작 시각으로 구분해 보인다.
- [병렬 단계의 이름 두 번 짓기] 위 「여러 대일 때」에 적은 대로, 나중 이름이 남는다. 둘 다 뜻 있는 이름이다.
- [병렬 단계의 덮어쓰기] 작업자 B 가 옛 행(자리 표시 이름)을 읽고, 그 사이 작업자 A 가 새 이름을 저장한 경우다. B 의 이름 짓기가 실패하면 `upsert_process_instance` 가 행을 통째로 쓰면서 자리 표시 이름이 A 의 이름을 덮는다. 이렇게 돌아간 이름은 기계적인 값이다. → 다음 제출에서 다시 지어지므로 스스로 회복된다. 이름 칸만 조건부로 저장하는 일은 행 전체를 쓰는 저장 함수를 바꾸는 일이라 이 change 에서 하지 않았다.
- [채팅 이름 대체의 낱말 목록] 채팅 이름(`kind: chat`)의 대체 이름은 「만들어 줘」 같은 어미를 낱말 목록으로 자른다. 이것은 이 change 범위 밖(Non-Goals)이며, 다음에 할 일로 남긴다.
- [Lite 가 먼저 배포되면] 예전 completion 은 `name_language` 를 모르고 버린다. 그래서 영문판 건 이름이 한국어로 지어진다. 지도 건은 `generated` 가 없으므로 자리 표시 이름이 남는다. → completion 을 먼저 배포한다.

## 결과

- 새로 지어지는 이름은 「<프로세스> · <입력 요약>」이며 그 건의 언어로 지어진다. 옛 uuid 이름은 다음 단계 제출에서 고쳐지고, 대체 이름은 더 저장되지 않는다.
- 시험: `tests/test_instance_naming.py` 31건, `polling_service/tests/test_workitem_processor_unit.py` 의 이름 시험 13건. 전체 `tests` 340 · `polling_service/tests` 362 통과(4회차 수정 뒤).
- `README.md` 「건 이름」 절에 `name_language` · `/generate-name` 의 칸을 적었다.
- 지켜볼 것: 운영에서 「이름 == 정의 이름」인 진행 중 건의 수. 모델 실패가 이어지면 이 수가 늘어난다.
