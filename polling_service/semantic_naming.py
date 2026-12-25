import json
import re
from typing import Any, Iterable, Optional


def _compact_text(value: Any, limit: int = 5000) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            text = str(value or "")
    return re.sub(r"\s+", " ", text).strip()[:limit]


def sanitize_generated_name(value: Any, *, max_length: int = 50) -> str:
    text = _compact_text(value, max_length * 3)
    text = re.sub(r"^[\s\"'`#*-]+|[\s\"'`.,;:!?]+$", "", text)
    return text[:max_length].strip()


def fallback_semantic_name(kind: str, source: Any, process_name: str = "") -> str:
    summary = _compact_text(source, 32)
    if not summary:
        summary = "새 요청" if kind == "chat" else "실행"
    if kind == "instance":
        base = sanitize_generated_name(process_name, max_length=24) or "프로세스"
        return sanitize_generated_name(f"{base} · {summary}", max_length=50)
    summary = re.sub(
        r"\s*(?:만들어|생성해|작성해|분석해|정리해|알려|도와)?\s*(?:줘|주세요|주십시오)[.!?]*$",
        "",
        summary,
    ).strip()
    summary = re.sub(r"(?:을|를|은|는)$", "", summary).strip()
    return sanitize_generated_name(summary, max_length=50) or "새 대화"


def _response_content(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            str(item.get("text") or "") if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content or "")


async def _ask_for_name(model: Any, prompt: str, *, max_length: int) -> Optional[str]:
    """Ask the model for {"name": ...}; None when it is unavailable or answers nothing usable."""
    try:
        response = await model.ainvoke(prompt)
        raw = _response_content(response).strip()
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        match = re.search(r"\{[\s\S]*\}", fenced)
        payload = json.loads(match.group(0) if match else fenced)
        return sanitize_generated_name(payload.get("name"), max_length=max_length) or None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 건(인스턴스) 이름 — 이름을 짓는 곳은 이 한 단계다.
#
# 이름이 비었거나 「우리가 기계적으로 만든 값」(정의 이름 그대로 · 정의 id · 인스턴스 id · 그 uuid 를 붙인 옛 이름)일 때만
# AI 에게 짓게 하고, 한 번 뜻 있는 이름이 붙으면 그대로 둔다. 기계적인지는 이름의 뜻을 규칙 · 정규식으로 따지지 않고,
# 이 건에 대해 우리가 아는 값과 같은지로만 본다.
# ---------------------------------------------------------------------------

NAME_LANGUAGES = ("ko", "en")
# 건을 만들 때 이름 언어를 남겨 두는 자리(bpm_proc_inst.variables_data — 시작 이벤트 `__start_event_id` 와 같은 방식)
NAME_LANGUAGE_KEY = "__name_language"


def normalize_name_language(value: Any) -> str:
    """'en' · 'en-US' · 'EN' → 'en', 그 밖에는 'ko'(기본)."""
    text = str(value or "").strip().lower().replace("_", "-")
    return "en" if text == "en" or text.startswith("en-") else "ko"


def name_language_of(variables_data: Any) -> str:
    """건의 variables_data 에 남긴 이름 언어. 없으면 'ko'.

    variables_data 는 처음에 [{key, name, value}] 목록이고, 변수 매핑이 한 번 저장되면 {key: value} 사전이 된다
    (mapper_runtime.merge_variables_data) — 두 꼴을 모두 읽는다.
    """
    if isinstance(variables_data, dict):
        value = variables_data.get(NAME_LANGUAGE_KEY)
        return normalize_name_language(value) if value is not None else "ko"
    if isinstance(variables_data, list):
        for item in variables_data:
            if isinstance(item, dict) and (item.get("key") or item.get("name")) == NAME_LANGUAGE_KEY:
                return normalize_name_language(item.get("value"))
    return "ko"


def _has_name_language(variables_data: Any) -> bool:
    if isinstance(variables_data, dict):
        return variables_data.get(NAME_LANGUAGE_KEY) is not None
    if isinstance(variables_data, list):
        return any(isinstance(i, dict) and (i.get("key") or i.get("name")) == NAME_LANGUAGE_KEY for i in variables_data)
    return False


def inherit_name_language(child_variables: list, parent_variables: Any) -> list:
    """하위 건(callActivity · 다중 인스턴스)이 부모 건의 이름 언어를 물려받는다 — 부모에 남긴 값이 있고 자식에 없을 때만.
    child_variables 는 [{key, value}] 목록 꼴(하위 건을 만들 때의 꼴)."""
    child = list(child_variables or [])
    if _has_name_language(parent_variables) and not _has_name_language(child):
        child.append(name_language_variable(name_language_of(parent_variables)))
    return child


def name_language_variable(language: Any) -> Optional[dict]:
    """create_process_instance 가 variables_data 에 넣을 한 줄. 언어를 주지 않았으면 None(아무것도 남기지 않음)."""
    if not str(language or "").strip():
        return None
    return {"key": NAME_LANGUAGE_KEY, "name": "이름 언어", "value": normalize_name_language(language)}


def instance_id_suffix(instance_id: Any) -> str:
    """엔진이 만든 인스턴스 id(`<정의 id>.<uuid>`)의 uuid 부분(마지막 점 뒤). 그 모양이 아니면 ''."""
    text = str(instance_id or "").strip()
    return text.rsplit(".", 1)[1] if "." in text else ""


def mechanical_instance_names(
    *,
    process_name: Any = "",
    definition_id: Any = "",
    instance_id: Any = "",
    execution_scope: Any = None,
    extra: Iterable[Any] = (),
) -> set:
    """이 건에 대해 우리가(엔진 · 옛 코드) 기계적으로 만들어 넣는 이름 값들."""
    process_name = str(process_name or "").strip()
    suffix = instance_id_suffix(instance_id)
    values = {
        process_name,                                   # process_engine.create_process_instance 가 넣는 처음 이름
        str(definition_id or "").strip(),
        str(instance_id or "").strip(),
        suffix,
        f"{process_name}_{suffix}" if process_name and suffix else "",  # 07-20 전 polling 코드의 이름
    }
    if execution_scope not in (None, ""):
        values.add(f":{execution_scope}")               # 서브프로세스 자식 — 사유 없이 만든 「:<순번>」
    values.update(str(v or "").strip() for v in extra)
    return {v for v in values if v}


def name_pattern_of(pattern: Any) -> str:
    """정의의 이름 형식(instanceNamePattern). 빈 값 · 「null」(정의 JSON 이 형식 없음을 그렇게 남긴다)은 형식 없음 ''."""
    text = str(pattern or "").strip()
    return "" if text.lower() == "null" else text


def needs_instance_name(
    current_name: Any,
    *,
    process_name: Any = "",
    definition_id: Any = "",
    instance_id: Any = "",
    execution_scope: Any = None,
    pattern: Any = "",
    extra: Iterable[Any] = (),
) -> bool:
    """이 건에 이름을 (다시) 지어야 하는가 — 비었거나 기계적으로 만든 값일 때만 True."""
    name = str(current_name or "").strip()
    if not name:
        return True
    if name in mechanical_instance_names(
        process_name=process_name,
        definition_id=definition_id,
        instance_id=instance_id,
        execution_scope=execution_scope,
        extra=extra,
    ):
        return True
    # 이 건 자신의 uuid 가 이름에 그대로 들어 있다(옛 「<정의 이름>_<uuid>」 · 정의 이름이 바뀐 뒤의 같은 꼴).
    # 단 정의가 이름 형식(instanceNamePattern)으로 id 를 넣으라고 정했다면 그것은 정의 작성자의 선택이라 두는 것이다.
    suffix = instance_id_suffix(instance_id)
    if suffix and suffix in name and not name_pattern_of(pattern):
        return True
    return False


def _instance_prompt(*, process_name: str, source_text: str, language: str, pattern: str, context: dict) -> str:
    # 건의 id · 정의 id 같은 값은 이름 형식이 그 자리를 달라고 할 때만 보여 준다(형식이 없으면 id 를 이름에 넣을 까닭이 없다).
    values = {k: v for k, v in (context or {}).items() if v not in (None, "", [], {})} if pattern else {}
    context_text = json.dumps(values, ensure_ascii=False, default=str) if values else ""
    if language == "en":
        values_block = f"Values of this case:\n{context_text}\n\n" if context_text else ""
        pattern_rule = (
            f'- The process defines a name pattern: "{pattern}". Follow it exactly instead of the shape above; fill each <%= ... %> slot from the values below '
            "(instance.instanceId, definition.id, definition.name, the roles' names) or from the input, and add nothing the pattern does not ask for. "
            "Leaving out contact details comes first: a slot that asks for an e-mail address, a phone number or an address is filled with the role's name instead.\n"
            if pattern else ""
        )
        return f"""You name one case (process instance) in a work list so people can tell it apart from the other cases of the same process.
Combine the process name "{process_name}" with what this case is about, as "<process name> · <summary of the input>".
{pattern_rule}- Read the first input below and take what is specific to this case: the company, person, item, quantity or date it is for.
- Write it in English. The summary is a noun phrase of 2 to 6 words; the whole name stays within about 60 characters (shorten a long process name if needed).
- No greeting, explanation, quotes, numbering or final period.
- Do not make up anything the input does not say. Never use an id, a uuid or a field key (unless the name pattern asks for it), nor a generic phrase such as "new request" or "user request".
- The name is shown in shared work lists: leave out contact details (phone numbers, e-mail or street addresses) and sensitive personal facts (health, salary, national ID or account numbers).
- Answer with exactly one JSON object: {{"name":"..."}}

{values_block}First input:
{source_text}
"""
    values_block = f"이 건의 값:\n{context_text}\n\n" if context_text else ""
    pattern_rule = (
        f'- 이 프로세스는 이름 형식을 정해 두었습니다: "{pattern}". 위 형식 대신 그 형식을 그대로 따르고, <%= ... %> 자리는 아래 값'
        "(instance.instanceId · definition.id · definition.name · 역할 이름)이나 입력에서 채웁니다. 형식에 없는 말은 덧붙이지 않습니다. "
        "연락처를 빼는 규칙이 형식보다 앞섭니다 — 이메일 · 전화번호 · 주소를 달라는 자리는 그 역할의 이름으로 채웁니다.\n"
        if pattern else ""
    )
    return f"""당신은 업무 목록에서 한 건(프로세스 인스턴스)의 이름을 짓는 도우미입니다. 같은 프로세스의 다른 건들과 이름만 보고 구분할 수 있어야 합니다.
프로세스명 "{process_name}"과 이 건의 핵심 대상을 조합해 "프로세스명 · 입력 요약" 형식으로 작성하세요.
{pattern_rule}- 아래 '첫 입력'을 직접 읽고, 이 건만의 대상(회사 · 사람 · 품목 · 수량 · 날짜)을 요약에 넣습니다.
- 한국어로 씁니다. 한국어 기준 30자 안팎, 요약은 2~6개 단어의 구체적인 명사구로 작성합니다(프로세스명이 길면 줄여도 됩니다).
- 인사말, 설명, 따옴표, 번호, 마침표를 넣지 않습니다.
- 입력에 없는 사실을 만들지 않습니다. id · uuid · 필드 키(이름 형식이 달라고 한 것은 빼고)나 '새 요청', '사용자 요청', '목적 미상' 같은 일반 문구는 쓰지 않습니다.
- 이름은 여러 사람이 보는 업무 목록에 보입니다. 연락처(전화번호 · 이메일 · 주소)와 민감한 개인 정보(건강 · 급여 · 주민등록번호 · 계좌번호)는 넣지 않습니다.
- 예: 프로세스 "구매 요청", 입력 {{"item":"노트북","quantity":10}} → {{"name":"구매 요청 · 노트북 10대"}}
- 반드시 {{"name":"이름"}} JSON 하나만 반환합니다.

{values_block}첫 입력:
{source_text}
"""


async def generate_instance_name(
    model: Any,
    *,
    source: Any,
    process_name: str = "",
    language: Any = "ko",
    pattern: Any = "",
    context: Optional[dict] = None,
) -> Optional[str]:
    """AI 가 지은 건 이름. AI 를 쓸 수 없거나 입력이 비었으면 None — 부르는 쪽은 지금 이름(자리 표시)을 그대로 두고
    다음 단계에서 다시 짓는다(기계적인 대체 이름을 저장해 굳히지 않는다)."""
    source_text = "" if source in (None, "", {}, []) else _compact_text(source)
    pattern_text = name_pattern_of(pattern)
    if not source_text and not pattern_text:
        return None
    lang = normalize_name_language(language)
    prompt = _instance_prompt(
        process_name=sanitize_generated_name(process_name, max_length=80),
        source_text=source_text or "(입력 없음)",
        language=lang,
        pattern=pattern_text,
        context=context or {},
    )
    # 이름 형식이 있으면 형식이 정한 길이를 따른다(인스턴스 id 를 넣는 형식은 60자를 넘는다 — 잘리면 형식이 깨진다)
    max_length = 160 if pattern_text else (70 if lang == "en" else 50)
    return await _ask_for_name(model, prompt, max_length=max_length)


async def resolve_instance_name(
    model: Any,
    *,
    current_name: Any,
    process_name: str,
    definition_id: Any = "",
    instance_id: Any = "",
    source: Any = None,
    language: Any = "ko",
    pattern: Any = "",
    execution_scope: Any = None,
    context: Optional[dict] = None,
) -> str:
    """이 단계가 끝난 뒤 건에 남을 이름.

    - 지금 이름이 뜻 있는 이름이면 그대로(AI 를 부르지 않음).
    - 비었거나 기계적인 값이면 AI 로 짓고, AI 를 못 쓰면 지금 이름(없으면 정의 이름)을 그대로 — 다음 단계에서 다시 짓는다.
    """
    current = str(current_name or "").strip()
    pattern_text = name_pattern_of(pattern)
    if not needs_instance_name(
        current,
        process_name=process_name,
        definition_id=definition_id,
        instance_id=instance_id,
        execution_scope=execution_scope,
        pattern=pattern_text,
    ):
        return current
    generated = await generate_instance_name(
        model,
        source=source,
        process_name=process_name,
        language=language,
        pattern=pattern_text,
        # instance.instanceId 는 엔진의 인스턴스 id 그대로(<정의 id>.<uuid>)
        context={"instance.instanceId": instance_id, "definition.id": definition_id, "definition.name": process_name, **(context or {})},
    )
    return generated or current or str(process_name or "").strip()


async def generate_semantic_name(
    model: Any,
    *,
    kind: str,
    source: Any,
    process_name: str = "",
    language: Any = "ko",
    pattern: Any = "",
) -> str:
    """Generate a short name, with a deterministic fallback when AI is unavailable."""
    fallback = fallback_semantic_name(kind, source, process_name)
    source_text = _compact_text(source)
    if not source_text:
        return fallback

    if kind == "instance":
        generated = await generate_instance_name(
            model, source=source, process_name=process_name, language=language, pattern=pattern
        )
        return generated or fallback

    rule = "사용자의 첫 요청에서 업무 목적과 핵심 대상을 직접 추출해 제목으로 요약하세요."
    prompt = f"""당신은 업무 목록의 짧은 제목을 만드는 도우미입니다.
{rule}
- 입력 문장은 아래 '첫 메시지'에 있으며, 반드시 그 내용을 직접 읽고 분석합니다.
- 한국어 기준 30자 이내, 2~6개 단어의 구체적인 명사구로 작성합니다.
- 인사말, 설명, 따옴표, 번호, 마침표를 넣지 않습니다.
- 입력에 없는 사실을 만들지 않습니다.
- '목적 미상', '대상 미상', '새 요청', '사용자 요청' 같은 일반 문구는 금지합니다.
- 요청형 어미(해줘, 만들어줘, 알려줘)는 제목에서 제거하거나 업무 명사로 바꿉니다.
- 예: '휴가 신청 프로세스를 만들어줘' → {{"name":"휴가 신청 프로세스 설계"}}
- 예: '이면도로 불법주차 문제를 해결하기 위한 민원 처리 프로세스를 만들어줘' → {{"name":"이면도로 불법주차 민원 처리"}}
- 반드시 {{"name":"제목"}} JSON 하나만 반환합니다.

첫 메시지:
{source_text}
"""
    return (await _ask_for_name(model, prompt, max_length=50)) or fallback
