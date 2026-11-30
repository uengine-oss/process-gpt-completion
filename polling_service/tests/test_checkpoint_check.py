"""에이전트 단계 끝의 체크포인트 판단(checkpoint_check).

지키려는 것:
- 판단하지 못한 항목(모델 오류 · 빠뜨린 항목 · 빈 결과)은 못 채운 것이다 — 말없이 지나가지 않는다.
- 결과 모양은 Lite 와 같다: {met, unmet, notes}.
- 에이전트가 낸 결과만 판단한다. 사람이 낸 것은 화면의 「모두 체크」 규칙 그대로.
- 초안을 받을 사람은 할 일의 사람 → 레인(역할)의 사람 → 시작한 사람 순서.
"""

from __future__ import annotations

import json

import httpx
import pytest

import checkpoint_check as cc


class _Reply:
    def __init__(self, content):
        self.content = content


class _FakeModel:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return _Reply(self.reply)


def _human_payload(model):
    (_, human) = model.calls[0][1]
    return json.loads(human)


# ---------------------------------------------------------------- 목록 · 누가 낸 결과인가

def test_checkpoint_items_drops_empty_and_duplicates_keeps_order():
    assert cc.checkpoint_items(["견적서 첨부", " ", "견적서 첨부", "금액 확인", 3, None]) == ["견적서 첨부", "금액 확인"]
    assert cc.checkpoint_items('["a", "b"]') == ["a", "b"]
    assert cc.checkpoint_items(None) == []
    assert cc.checkpoint_items("") == []


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"agent_mode": "COMPLETE", "draft_status": "COMPLETED"}, True),
        ({"agent_mode": "complete", "draft_status": "completed"}, True),
        ({"agent_mode": "DRAFT", "draft_status": "COMPLETED"}, False),  # 사람이 초안을 보고 낸 것
        ({"agent_mode": "COMPLETE", "draft_status": "CANCELLED"}, False),  # 사람이 대신 낸 것
        ({"agent_mode": None, "draft_status": None}, False),  # 사람의 단계
    ],
)
def test_is_agent_result_only_for_sdk_complete_saves(row, expected):
    assert cc.is_agent_result(row) is expected


# ---------------------------------------------------------------- 판정

def test_verdict_counts_missing_and_non_true_as_unmet():
    items = ["a", "b", "c"]
    results = [{"i": 0, "ok": True, "note": "a 가 있다"}, {"i": 1, "ok": "true", "note": "글자 true"}]
    v = cc.verdict(items, results)
    assert v["met"] == ["a"]
    assert v["unmet"] == ["b", "c"]
    assert v["notes"] == {"a": "a 가 있다", "b": "글자 true", "c": cc.NOTE_UNJUDGED}


@pytest.mark.asyncio
async def test_judge_all_met():
    model = _FakeModel(json.dumps({"results": [{"i": 0, "ok": True, "note": "금액 1,200만 원이 적혀 있다"}]}))
    check = await cc.judge_checkpoints(model, ["견적 금액이 있다"], {"quote_form": {"amount": "12000000"}}, activity_name="견적")
    assert check == {"met": ["견적 금액이 있다"], "unmet": [], "notes": {"견적 금액이 있다": "금액 1,200만 원이 적혀 있다"}}
    payload = _human_payload(model)
    assert payload["activity"] == "견적"
    assert payload["checkpoints"] == [{"i": 0, "c": "견적 금액이 있다"}]
    assert "12000000" in payload["output"]
    assert model.calls[0][0][0] == "system"


@pytest.mark.asyncio
async def test_judge_partial_answer_leaves_rest_unmet():
    model = _FakeModel(json.dumps({"results": [{"i": 1, "ok": True, "note": "있다"}]}))
    check = await cc.judge_checkpoints(model, ["a", "b"], {"x": "y"})
    assert check["met"] == ["b"]
    assert check["unmet"] == ["a"]
    assert check["notes"]["a"] == cc.NOTE_UNJUDGED


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_FakeModel(error=RuntimeError("proxy down")), _FakeModel("이건 JSON 이 아니다")])
async def test_judge_failure_means_every_item_unmet(model):
    check = await cc.judge_checkpoints(model, ["a", "b"], {"x": "y"})
    assert check["met"] == []
    assert check["unmet"] == ["a", "b"]
    assert set(check["notes"].values()) == {cc.NOTE_UNJUDGED}


@pytest.mark.asyncio
async def test_judge_uses_given_parser():
    class _Parser:
        def parse(self, text):
            return {"results": [{"i": 0, "ok": True, "note": f"parsed:{text}"}]}

    model = _FakeModel("```json\n{}\n```")
    check = await cc.judge_checkpoints(model, ["a"], {"x": "y"}, parser=_Parser())
    assert check["met"] == ["a"]
    assert check["notes"]["a"].startswith("parsed:")


@pytest.mark.asyncio
async def test_judge_empty_result_skips_model_and_is_unmet():
    model = _FakeModel("{}")
    check = await cc.judge_checkpoints(model, ["a"], {"form": {"field": ""}})
    assert model.calls == []
    assert check == {"met": [], "unmet": ["a"], "notes": {"a": cc.NOTE_EMPTY}}


@pytest.mark.asyncio
async def test_judge_without_checkpoints_is_none():
    model = _FakeModel("{}")
    assert await cc.judge_checkpoints(model, [], {"x": "y"}) is None
    assert model.calls == []


# ---------------------------------------------------------------- 만든 파일

def test_file_refs_by_record_key_only():
    out = {
        "form": {"report": {"file_id": "files/r.docx", "file_name": "보고서.docx", "url": "https://x/sign"}},
        "pdfFiles": [{"file_id": "files/r.docx", "name": "dup"}, {"fileName": "주소만.pdf", "url": "https://y"}],
    }
    assert cc.file_refs(out) == [{"file_id": "files/r.docx", "name": "보고서.docx"}]


@pytest.mark.asyncio
async def test_judge_reads_made_file_text_from_memento(monkeypatch):
    seen = {}

    async def fake_read(files, tenant_id, *, base_url, timeout=cc.MEMENTO_TIMEOUT_SEC):
        seen.update(files=files, tenant_id=tenant_id, base_url=base_url)
        return {"files/r.docx": "1. 개요 2. 일정 3. 비용"}

    monkeypatch.setattr(cc, "read_file_texts", fake_read)
    model = _FakeModel(json.dumps({"results": [{"i": 0, "ok": True, "note": "비용 장이 있다"}]}))
    out = {"form": {"report": {"file_id": "files/r.docx", "file_name": "보고서.docx"}}, "other": {"file_id": "files/x.hwp", "name": "x.hwp"}}
    check = await cc.judge_checkpoints(model, ["비용 장이 있다"], out, tenant_id="t1", memento_url="http://memento:8005")
    assert check["met"] == ["비용 장이 있다"]
    assert seen["tenant_id"] == "t1" and seen["base_url"] == "http://memento:8005"
    text = _human_payload(model)["output"]
    assert "[만든 파일 보고서.docx]\n1. 개요 2. 일정 3. 비용" in text
    assert "[만든 파일 x.hwp] (본문을 읽지 못했어요)" in text


@pytest.mark.asyncio
async def test_read_file_texts_asks_memento_by_file_id(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"files/a.md": {"full_text": "  본문  ", "chunk_count": 1}, "files/b.pdf": {"full_text": ""}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    texts = await cc.read_file_texts(
        [{"file_id": "files/a.md", "name": "a.md"}, {"file_id": "files/b.pdf", "name": "b.pdf"}], "t1", base_url="http://memento:8005/"
    )
    assert texts == {"files/a.md": "본문"}
    (req,) = requests
    assert req.url.path == "/documents/full-text"
    assert req.url.params.get_list("file_ids") == ["files/a.md", "files/b.pdf"]
    assert req.url.params.get("tenant_id") == "t1"


@pytest.mark.asyncio
async def test_read_file_texts_failure_is_empty(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    assert await cc.read_file_texts([{"file_id": "f", "name": "f"}], "t1", base_url="http://m") == {}
    assert await cc.read_file_texts([{"file_id": "f", "name": "f"}], "t1", base_url=None) == {}


# ---------------------------------------------------------------- 초안을 받을 사람 · 초안 모양

KINDS = {"agent-1": "agent", "kim": "user", "lee": "user", "park": "user"}


def _person(workitem, role="영업", instance_bindings=None, starter=None):
    return cc.review_person(
        workitem,
        role=role,
        instance_role_bindings=instance_bindings,
        kind_of=lambda uid: KINDS.get(uid, "unknown"),
        starter=lambda: starter,
    )


def test_review_person_prefers_a_person_already_on_the_item():
    assert _person({"user_id": "agent-1,kim"}) == ("kim", "assignee")


def test_review_person_then_the_lane_of_the_role():
    item = {"user_id": "agent-1", "assignees": [{"name": "법무", "endpoint": "park"}, {"name": "영업", "endpoint": ["agent-1", "lee"]}]}
    assert _person(item) == ("lee", "role")
    assert _person({"user_id": "agent-1"}, instance_bindings=[{"name": "영업", "endpoint": "agent-1,park"}]) == ("park", "role")


def test_review_person_then_the_starter_then_nobody():
    assert _person({"user_id": "agent-1"}, starter="kim") == ("kim", "starter")
    assert _person({"user_id": "agent-1"}) == (None, "none")


def test_draft_payload_keeps_agent_result_and_adds_check():
    check = {"met": [], "unmet": ["a"], "notes": {"a": "없다"}}
    assert cc.draft_payload({"form": {"x": 1}}, check) == {"form": {"x": 1}, "checkpointCheck": check}
    assert cc.draft_payload("보고서 본문", check) == {"result": "보고서 본문", "checkpointCheck": check}
    assert cc.draft_payload(None, check) == {"checkpointCheck": check}


def test_handed_note_names_the_unmet_items():
    note = cc.handed_note({"met": ["a"], "unmet": ["b", "c"], "notes": {}})
    assert note.startswith("체크포인트 3개 가운데 2개를 채우지 못해")
    assert note.endswith("— b · c")
