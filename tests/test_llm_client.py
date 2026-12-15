"""用假的 Anthropic client 驗證 complete_many 的分流，不打網路。"""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

from llm import client as llm_client
from llm.client import PartialFailure, complete_many
from llm.config import Settings


def _message(text: str, model: str) -> NS:
    return NS(
        stop_reason="end_turn",
        stop_details=None,
        model=model,
        content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
        usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=7, cache_creation_input_tokens=0),
    )


class FakeClient:
    def __init__(self):
        self.created_requests = []
        self.direct_calls = []
        self.messages = NS(create=self._create, batches=NS(create=self._batch_create, retrieve=self._retrieve, results=self._results))

    def _create(self, **params):
        self.direct_calls.append(params)
        return _message(f"direct:{params['messages'][0]['content']}", params["model"])

    def _batch_create(self, requests):
        self.created_requests.extend(requests)
        return NS(id="batch_1", request_counts=NS(processing=len(requests)))

    def _retrieve(self, batch_id):
        return NS(processing_status="ended")

    def _results(self, batch_id):
        for request in reversed(self.created_requests):  # 結果順序不定
            custom_id, params = request["custom_id"], request["params"]
            if custom_id == "bad":
                error = NS(error=NS(type="invalid_request_error", message="boom"))
                yield NS(custom_id=custom_id, result=NS(type="errored", error=error))
            else:
                message = _message(f"batch:{params['messages'][0]['content']}", params["model"])
                yield NS(custom_id=custom_id, result=NS(type="succeeded", message=message))


@pytest.fixture
def fake(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: fake)
    return fake


ITEMS = {"p1": ("背景", "q1"), "p2": ("背景", "q2")}


def test_sonnet_goes_through_batch_with_1h_cache(fake):
    results = complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0)
    assert not fake.direct_calls
    assert [r["custom_id"] for r in fake.created_requests] == ["p1", "p2"]
    assert all(r["params"]["system"][0]["cache_control"]["ttl"] == "1h" for r in fake.created_requests)
    assert results["p1"].text == "batch:q1"
    assert results["p2"].text == "batch:q2"
    assert results["p1"].cache_read_tokens == 7


def test_haiku_goes_direct_by_default(fake):
    results = complete_many(ITEMS, settings=Settings())
    assert not fake.created_requests
    assert len(fake.direct_calls) == 2
    assert results["p2"].text == "direct:q2"
    assert fake.direct_calls[0]["system"][0]["cache_control"]["ttl"] == "5m"


def test_haiku_batch_switch(fake):
    complete_many(ITEMS, settings=Settings(anthropic_batch_haiku=True), poll_interval=0)
    assert len(fake.created_requests) == 2
    assert not fake.direct_calls


def test_batch_failures_keep_partial_results(fake):
    items = {**ITEMS, "bad": ("背景", "q3")}
    with pytest.raises(PartialFailure) as exc_info:
        complete_many(items, model="claude-opus-5-5", settings=Settings(), poll_interval=0)
    assert set(exc_info.value.results) == {"p1", "p2"}
    assert "invalid_request_error" in exc_info.value.failures["bad"]


def _api_error(message: str):
    import anthropic

    return anthropic.BadRequestError(message, response=NS(request=None, status_code=400, headers={}), body=None)


def test_switches_to_fallback_key_when_credit_runs_out(monkeypatch):
    class Broke(FakeClient):
        def _create(self, **params):
            raise _api_error("Your credit balance is too low to access the Anthropic API.")

    clients = {0: Broke(), 1: FakeClient()}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FALLBACK", "k2")
    monkeypatch.setattr(llm_client, "_key_index", 0)
    monkeypatch.setattr(llm_client, "_anthropic_client_for", lambda index: clients[index])
    out = complete_many(ITEMS, settings=Settings(anthropic_model="claude-haiku-5-5"))
    assert set(out) == {"p1", "p2"} and llm_client._key_index == 1
    assert len(clients[1].direct_calls) == 2


def test_other_errors_do_not_switch_keys(monkeypatch):
    class Bad(FakeClient):
        def _create(self, **params):
            raise _api_error("invalid schema")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FALLBACK", "k2")
    monkeypatch.setattr(llm_client, "_key_index", 0)
    monkeypatch.setattr(llm_client, "_anthropic_client_for", lambda index: Bad())
    with pytest.raises(PartialFailure):
        complete_many(ITEMS, settings=Settings(anthropic_model="claude-haiku-5-5"))
    assert llm_client._key_index == 0


# ---- batch 續取（batch_state） ----

class Interrupted(RuntimeError):
    pass


class InterruptingClient(FakeClient):
    """第一次輪詢時模擬程序中斷（例如 Ctrl+C、斷線）；批次已經送出並計費。"""

    def __init__(self):
        super().__init__()
        self.interrupt_next = True
        self.retrieved = []

    def _retrieve(self, batch_id):
        self.retrieved.append(batch_id)
        if self.interrupt_next:
            self.interrupt_next = False
            raise Interrupted("模擬中斷")
        return super()._retrieve(batch_id)


@pytest.fixture
def interrupting(monkeypatch):
    fake = InterruptingClient()
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: fake)
    return fake


def test_batch_resumes_from_state_without_resubmitting(interrupting, tmp_path):
    state = tmp_path / "run" / "batch.json"
    with pytest.raises(Interrupted):
        complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert len(interrupting.created_requests) == 2  # 第一次已送出
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["batches"][0]["id"] == "batch_1" and saved["batches"][0]["keys"] == ["p1", "p2"]
    assert saved["batches"][0]["created_at"]

    results = complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert len(interrupting.created_requests) == 2  # 沒有重送
    assert results["p1"].text == "batch:q1" and results["p2"].text == "batch:q2"


def test_batch_state_ignored_when_requests_changed(interrupting, tmp_path):
    state = tmp_path / "batch.json"
    with pytest.raises(Interrupted):
        complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    changed = {"p1": ("背景", "q1"), "p2": ("背景", "改過的題目")}
    complete_many(changed, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert len(interrupting.created_requests) == 4  # 內容不同，不能拿舊批次的結果


def test_expired_batch_is_resubmitted(interrupting, tmp_path):
    state = tmp_path / "batch.json"
    with pytest.raises(Interrupted):
        complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    saved = json.loads(state.read_text(encoding="utf-8"))
    saved["batches"][0]["created_at"] = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    state.write_text(json.dumps(saved), encoding="utf-8")
    complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert len(interrupting.created_requests) == 4


def test_corrupt_state_file_falls_back_to_resubmit(fake, tmp_path):
    state = tmp_path / "batch.json"
    state.write_text("{半截的 json", encoding="utf-8")
    complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert len(fake.created_requests) == 2


def test_direct_calls_never_touch_batch_state(fake, tmp_path):
    state = tmp_path / "batch.json"
    complete_many(ITEMS, settings=Settings(), batch_state=state)  # Haiku 預設直接呼叫
    assert not state.exists() and not fake.created_requests


def test_batch_state_written_atomically_after_submit(fake, tmp_path):
    state = tmp_path / "x" / "batch.json"
    complete_many(ITEMS, model="claude-sonnet-5-5", settings=Settings(), poll_interval=0, batch_state=state)
    assert state.exists() and not list(state.parent.glob("*.tmp"))
