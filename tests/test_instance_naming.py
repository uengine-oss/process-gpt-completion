"""건(인스턴스) 이름 짓기 한 단계 — 언제 짓는가 · 무엇으로 짓는가 · 못 지으면 무엇을 남기는가.

change instance-semantic-naming: 옛 엔진이 「<정의 이름>_<uuid>」로 이름을 붙였고, 그 뒤의 코드는 이름이 정의 이름과 같을 때만
다시 지어 uuid 이름이 그대로 남았다. AI 를 못 쓸 때의 대체 이름(「<정의 이름> · {"폼 키": …」)도 저장돼 굳었다.
기계적인 이름인지는 뜻을 규칙으로 따지지 않고, 이 건에 대해 우리가 아는 값(정의 이름 · 정의 id · 인스턴스 id · 그 uuid)과
같은지로만 본다.
"""
import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import process_engine
from semantic_naming import (
    NAME_LANGUAGE_KEY,
    generate_instance_name,
    inherit_name_language,
    generate_semantic_name,
    mechanical_instance_names,
    name_language_of,
    name_language_variable,
    needs_instance_name,
    normalize_name_language,
    resolve_instance_name,
)

UUID = "5beb2108-6ee5-4d73-a0c9-1f501f3bd42f"
INST = f"sales_activity_process.{UUID}"
DEF_ID = "sales_activity_process"
DEF_NAME = "영업활동 프로세스"


class RecordingModel:
    def __init__(self, answer='{"name":"영업활동 프로세스 · 가나정밀 MES 도입"}'):
        self.answer = answer
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)

        class R:
            content = self.answer

        return R()


class FailingModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, _prompt):
        self.calls += 1
        raise RuntimeError("model unavailable")


def _needs(name, **kw):
    args = {"process_name": DEF_NAME, "definition_id": DEF_ID, "instance_id": INST}
    args.update(kw)
    return needs_instance_name(name, **args)


# ---------- 언제 짓는가 ----------

@pytest.mark.parametrize("name", [None, "", "   "])
def test_empty_name_needs_a_name(name):
    assert _needs(name) is True


def test_names_we_put_in_mechanically_need_a_name():
    assert _needs(DEF_NAME) is True                      # create_process_instance 의 처음 이름
    assert _needs(DEF_ID) is True
    assert _needs(INST) is True
    assert _needs(UUID) is True
    assert _needs(f"{DEF_NAME}_{UUID}") is True          # 07-20 전 polling 의 「<정의 이름>_<uuid>」


def test_legacy_uuid_name_after_the_definition_was_renamed_still_needs_a_name():
    # 정의 이름이 바뀌어도 이름 안에 이 건 자신의 uuid 가 있으면 우리가 붙인 이름이다
    assert _needs(f"영업활동_프로세스_{UUID}") is True


def test_a_meaningful_name_is_kept():
    assert _needs("영업활동 프로세스 · 가나정밀 MES 도입") is False
    assert _needs("Sales activity · Gana Precision MES") is False
    # 다른 건의 uuid 는 이 건과 상관없다
    assert _needs("영업활동 프로세스 · 견적 3f2a", instance_id=f"{DEF_ID}.00000000-0000-4000-8000-000000000000") is False


def test_a_pattern_that_puts_the_id_in_the_name_is_the_authors_choice():
    assert _needs(f"uEngine_{UUID}", pattern="uEngine_<%=instance.instanceId%>") is False
    # 패턴이 있어도 정의 이름 그대로(자리 표시)는 여전히 짓는다
    assert _needs(DEF_NAME, pattern="uEngine_<%=instance.instanceId%>") is True


def test_a_null_name_pattern_is_no_pattern_everywhere():
    from semantic_naming import name_pattern_of
    assert name_pattern_of("null") == "" and name_pattern_of(" NULL ") == "" and name_pattern_of(None) == ""
    assert _needs(f"영업활동_옛이름_{UUID}", pattern="null") is True


def test_a_child_instance_without_a_reason_needs_a_name():
    assert _needs(":0", execution_scope="0") is True
    assert _needs("가나정밀:0", execution_scope="0") is False


def test_mechanical_names_are_only_known_values():
    assert mechanical_instance_names(process_name=DEF_NAME, definition_id=DEF_ID, instance_id=INST) == {
        DEF_NAME, DEF_ID, INST, UUID, f"{DEF_NAME}_{UUID}",
    }
    # id 모양이 아닌 인스턴스 id 에는 uuid 부분이 없다
    assert mechanical_instance_names(process_name="견적", instance_id="new") == {"견적", "new"}


# ---------- 무엇으로 짓는가 ----------

def test_korean_prompt_combines_process_name_and_this_cases_input():
    model = RecordingModel()
    name = asyncio.run(generate_instance_name(model, source={"company": "가나정밀", "topic": "MES 도입"}, process_name=DEF_NAME))
    assert name == "영업활동 프로세스 · 가나정밀 MES 도입"
    (prompt,) = model.prompts
    assert f'프로세스명 "{DEF_NAME}"' in prompt
    assert "한국어로 씁니다" in prompt
    assert "가나정밀" in prompt
    # 이름 형식이 없으면 id 를 보여 주지 않는다 — key · uuid 폴백이 다시 생기지 않게
    assert "instance.instanceId" not in prompt
    assert "processDefinitionId.key" not in prompt


def test_english_prompt_for_the_english_edition():
    model = RecordingModel('{"name":"Sales activity · Gana Precision MES rollout"}')
    name = asyncio.run(generate_instance_name(
        model, source={"company": "Gana Precision"}, process_name="Sales activity", language="en-US"))
    assert name == "Sales activity · Gana Precision MES rollout"
    (prompt,) = model.prompts
    assert "Write it in English" in prompt
    assert "한국어로 씁니다" not in prompt


def test_a_name_pattern_is_given_to_the_naming_step_with_the_values_it_may_ask_for():
    model = RecordingModel(f'{{"name":"uEngine_{UUID}"}}')
    name = asyncio.run(generate_instance_name(
        model, source={"company": "가나정밀"}, process_name=DEF_NAME,
        pattern="uEngine_<%=instance.instanceId%>", context={"instance.instanceId": UUID}))
    assert name == f"uEngine_{UUID}"
    (prompt,) = model.prompts
    assert "uEngine_<%=instance.instanceId%>" in prompt
    assert UUID in prompt
    # 연락처를 빼는 규칙이 형식보다 앞선다
    assert "연락처를 빼는 규칙이 형식보다 앞섭니다" in prompt


def test_a_pattern_name_with_the_real_instance_id_is_not_cut_and_kept_afterwards():
    # 실제 꼴의 인스턴스 id(<정의 id>.<uuid>) — 형식 이름이 60자를 넘어도 잘리지 않고, 다음 단계에서 다시 짓지 않는다
    pattern = "uEngine_<%=instance.instanceId%>"
    full = f"uEngine_{INST}"
    assert len(full) > 60
    model = RecordingModel(f'{{"name":"{full}"}}')
    name = asyncio.run(resolve_instance_name(
        model, current_name=DEF_NAME, process_name=DEF_NAME, definition_id=DEF_ID, instance_id=INST,
        source={"company": "가나정밀"}, pattern=pattern))
    assert name == full
    assert f'"instance.instanceId": "{INST}"' in model.prompts[0]
    again = RecordingModel()
    assert asyncio.run(resolve_instance_name(
        again, current_name=full, process_name=DEF_NAME, definition_id=DEF_ID, instance_id=INST,
        source={"company": "가나정밀"}, pattern=pattern)) == full
    assert again.prompts == []


def test_a_pattern_names_the_case_even_without_input():
    model = RecordingModel(f'{{"name":"uEngine_{INST}"}}')
    assert asyncio.run(generate_instance_name(
        model, source={}, process_name=DEF_NAME, pattern="uEngine_<%=instance.instanceId%>",
        context={"instance.instanceId": INST})) == f"uEngine_{INST}"
    assert len(model.prompts) == 1


def test_naming_without_ai_returns_nothing_instead_of_a_mechanical_name():
    assert asyncio.run(generate_instance_name(FailingModel(), source={"company": "가나정밀"}, process_name=DEF_NAME)) is None
    model = RecordingModel()
    assert asyncio.run(generate_instance_name(model, source={}, process_name=DEF_NAME)) is None
    assert model.prompts == []  # 입력이 비면 부르지도 않는다


def test_generate_semantic_name_keeps_its_old_fallback_for_existing_callers():
    name = asyncio.run(generate_semantic_name(FailingModel(), kind="instance", source={"item": "노트북"}, process_name="구매 승인"))
    assert name.startswith("구매 승인 · ")


# ---------- 한 단계가 정하는 이름 ----------

def test_resolve_keeps_a_meaningful_name_without_calling_the_model():
    model = RecordingModel()
    name = asyncio.run(resolve_instance_name(
        model, current_name="영업활동 프로세스 · 한빛제조 MES 도입", process_name=DEF_NAME,
        definition_id=DEF_ID, instance_id=INST, source={"company": "가나정밀"}))
    assert name == "영업활동 프로세스 · 한빛제조 MES 도입"
    assert model.prompts == []


def test_resolve_names_a_legacy_uuid_instance():
    model = RecordingModel()
    name = asyncio.run(resolve_instance_name(
        model, current_name=f"{DEF_NAME}_{UUID}", process_name=DEF_NAME,
        definition_id=DEF_ID, instance_id=INST, source={"company": "가나정밀", "topic": "MES 도입"}))
    assert name == "영업활동 프로세스 · 가나정밀 MES 도입"


def test_resolve_without_ai_keeps_the_placeholder_to_try_again_next_step():
    model = FailingModel()
    name = asyncio.run(resolve_instance_name(
        model, current_name=DEF_NAME, process_name=DEF_NAME, definition_id=DEF_ID, instance_id=INST,
        source={"company": "가나정밀"}))
    assert name == DEF_NAME and model.calls == 1
    assert asyncio.run(resolve_instance_name(
        FailingModel(), current_name="", process_name=DEF_NAME, instance_id=INST, source={"a": 1})) == DEF_NAME


def test_resolve_passes_the_language_and_the_pattern():
    model = RecordingModel('{"name":"Leave request · Yoon, Dec 29"}')
    asyncio.run(resolve_instance_name(
        model, current_name="Leave request", process_name="Leave request", definition_id="leave", instance_id=f"leave.{UUID}",
        source={"from": "2026-12-29"}, language="en", pattern="null"))
    (prompt,) = model.prompts
    assert "Write it in English" in prompt
    assert "defines a name pattern" not in prompt  # 'null' 은 형식이 없는 것


# ---------- 이름 언어 ----------

def test_name_language_is_kept_with_the_instance():
    assert normalize_name_language("EN") == "en"
    assert normalize_name_language("ko-KR") == "ko"
    assert normalize_name_language(None) == "ko"
    assert name_language_variable(None) is None
    assert name_language_variable("en") == {"key": NAME_LANGUAGE_KEY, "name": "이름 언어", "value": "en"}
    assert name_language_of([{"key": "__start_event_id", "value": "s"}, {"key": NAME_LANGUAGE_KEY, "value": "en"}]) == "en"
    assert name_language_of([]) == "ko"
    assert name_language_of(None) == "ko"


def test_name_language_is_read_after_the_variables_were_mapped_into_a_dict():
    # 변수 매핑이 한 번 저장되면 variables_data 는 {key: value} 사전이 된다(mapper_runtime.merge_variables_data)
    assert name_language_of({"__start_event_id": "s", NAME_LANGUAGE_KEY: "en", "amount": 3}) == "en"
    assert name_language_of({"amount": 3}) == "ko"
    assert name_language_of([{"name": NAME_LANGUAGE_KEY, "value": "en"}]) == "en"


def test_a_child_instance_inherits_the_parents_name_language():
    parent = [{"key": "__start_event_id", "value": "s"}, {"key": NAME_LANGUAGE_KEY, "value": "en"}]
    assert inherit_name_language([], parent) == [{"key": NAME_LANGUAGE_KEY, "name": "이름 언어", "value": "en"}]
    assert inherit_name_language([{"key": "x", "value": 1}], {NAME_LANGUAGE_KEY: "en"})[-1]["value"] == "en"
    # 부모에 남긴 언어가 없으면 아무것도 더하지 않는다 · 자식에 이미 있으면 그대로
    assert inherit_name_language([{"key": "x", "value": 1}], [{"key": "y", "value": 2}]) == [{"key": "x", "value": 1}]
    own = [{"key": NAME_LANGUAGE_KEY, "value": "ko"}]
    assert inherit_name_language(own, parent) == own


def test_the_prompt_keeps_contact_details_and_sensitive_facts_out_of_the_name():
    model = RecordingModel()
    asyncio.run(generate_instance_name(model, source={"company": "가나정밀"}, process_name=DEF_NAME))
    asyncio.run(generate_instance_name(model, source={"company": "Gana"}, process_name="Sales", language="en"))
    assert "연락처" in model.prompts[0] and "주민등록번호" in model.prompts[0]
    assert "contact details" in model.prompts[1] and "salary" in model.prompts[1]


def test_initiate_also_records_the_name_language(monkeypatch):
    made = []

    class Activity:
        id, role, name, description, instruction, duration, tool = "a1", "requester", "신청", "", "", None, None

    class Def:
        def find_initial_activity(self):
            return Activity()

        def find_prev_activities(self, *_a):
            return []

    monkeypatch.setattr(process_engine, "fetch_process_definition_by_version", lambda *a, **k: {"roles": []})
    monkeypatch.setattr(process_engine, "require_process_definition", lambda _id, j: j)
    monkeypatch.setattr(process_engine, "load_process_definition", lambda _j: Def())
    monkeypatch.setattr(process_engine, "upsert_workitem", lambda *a, **k: None)

    async def fake_create(*a, **k):
        made.append(k.get("name_language"))

    monkeypatch.setattr(process_engine, "create_process_instance", fake_create)
    asyncio.run(process_engine.initiate_workitem({"process_definition_id": "leave", "email": "yoon@example.com", "name_language": "en"}))
    assert made == ["en"]


def test_create_process_instance_records_the_name_language(monkeypatch):
    rows = []
    monkeypatch.setattr(process_engine, "insert_process_instance", lambda data, *a, **k: rows.append(data))

    class Def:
        processDefinitionName = "Leave request"
        processDefinitionId = "leave"
        roles = []

    asyncio.run(process_engine.create_process_instance(Def(), f"leave.{UUID}", False, [], name_language="en"))
    asyncio.run(process_engine.create_process_instance(Def(), f"leave.{UUID}", False, [], start_event_id="start_2"))
    assert rows[0]["proc_inst_name"] == "Leave request"  # 처음 이름은 자리 표시 — polling 의 이름 짓기가 바꾼다
    assert rows[0]["variables_data"] == [{"key": NAME_LANGUAGE_KEY, "name": "이름 언어", "value": "en"}]
    assert rows[1]["variables_data"] == [{"key": "__start_event_id", "name": "시작 이벤트", "value": "start_2"}]


# ---------- POST /generate-name (Lite 지도 엔진 · vue3 가 부른다) ----------

def _client(monkeypatch, model):
    monkeypatch.setattr(process_engine, "get_model", lambda: model)
    app = FastAPI()
    process_engine.add_routes_to_app(app)
    return TestClient(app)


def test_generate_name_endpoint_says_whether_ai_named_it(monkeypatch):
    model = RecordingModel('{"name":"Quote request · Gana Precision"}')
    res = _client(monkeypatch, model).post("/generate-name", json={
        "kind": "instance", "source": {"subject": "Quote for 40 molds"}, "process_name": "Quote request", "language": "en"})
    assert res.json() == {"name": "Quote request · Gana Precision", "generated": True}
    assert "Write it in English" in model.prompts[0]


def test_generate_name_endpoint_passes_the_values_a_name_pattern_asks_for(monkeypatch):
    model = RecordingModel(f'{{"name":"QT-{UUID}"}}')
    res = _client(monkeypatch, model).post("/generate-name", json={
        "kind": "instance", "source": {"subject": "견적"}, "process_name": "견적 요청",
        "pattern": "QT-<%=instance.instanceId%>", "context": {"instance.instanceId": UUID}})
    assert res.json() == {"name": f"QT-{UUID}", "generated": True}
    assert "QT-<%=instance.instanceId%>" in model.prompts[0] and UUID in model.prompts[0]


def test_generate_name_endpoint_without_an_llm_key_answers_the_fallback_not_an_error(monkeypatch):
    # 키가 없으면 get_model 이 RuntimeError 를 낸다(llm_factory) — 그래도 500 이 아니라 대체 이름과 generated false
    def no_key():
        raise RuntimeError("Missing API key.")
    monkeypatch.setattr(process_engine, "get_model", no_key)
    app = FastAPI()
    process_engine.add_routes_to_app(app)
    client = TestClient(app)
    res = client.post("/generate-name", json={"kind": "instance", "source": {"subject": "금형 40벌 견적"}, "process_name": "견적 요청"})
    assert res.status_code == 200
    assert res.json()["generated"] is False and res.json()["name"].startswith("견적 요청 · ")
    chat = client.post("/generate-name", json={"kind": "chat", "source": "금형 견적 문의", "process_name": ""})
    assert chat.status_code == 200 and chat.json()["generated"] is False


def test_generate_name_endpoint_without_ai_returns_the_old_fallback_marked_not_generated(monkeypatch):
    res = _client(monkeypatch, FailingModel()).post("/generate-name", json={
        "kind": "instance", "source": {"subject": "금형 40벌 견적"}, "process_name": "견적 요청"})
    body = res.json()
    assert body["generated"] is False
    assert body["name"].startswith("견적 요청 · ")
