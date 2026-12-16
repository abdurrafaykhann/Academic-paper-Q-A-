import json
import os

import pytest

from paperqa import evalset, llm


@pytest.fixture
def keys(monkeypatch):
    for name in llm.KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")


def gemini_ok(payload):
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
    return 200, {}, json.dumps(body)


def groq_ok(payload):
    return 200, {}, json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]})


def scripted(*responses):
    calls = []

    def post(url, headers, body):
        calls.append((url, headers))
        return responses[len(calls) - 1]

    return post, calls


def make_chain(post, *models):
    return llm.FreeChain(models, post=post, sleep=lambda _: None)


def test_daily_limit_fails_over_to_the_next_provider(keys):
    post, calls = scripted((429, {}, '{"quotaId": "RequestsPerDay"}'), groq_ok({"a": 1}))
    chain = make_chain(post, "gemini:g", "groq:q")
    reply = chain.complete("hi")
    assert (reply.data, reply.model) == ({"a": 1}, "groq:q")
    assert chain.live == ["groq:q"]
    assert all("test-" not in url for url, _ in calls)  # keys never go in URLs


def test_per_minute_limit_is_retried_on_the_same_provider(keys):
    post, calls = scripted((429, {"Retry-After": "2"}, "per minute"), gemini_ok({"a": 1}))
    assert make_chain(post, "gemini:g").complete("hi").model == "gemini:g"
    assert len(calls) == 2


def test_exhausted_chain_raises(keys):
    post, _ = scripted((404, {}, "gone"))
    with pytest.raises(llm.QuotaExhausted):
        make_chain(post, "gemini:g").complete("hi")


def test_env_file_loads_only_key_variables(monkeypatch, tmp_path):
    for name in (*llm.KEY_NAMES, "OTHER_SECRET"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / ".env"
    path.write_text('export GROQ_API_KEY="abc"\nOTHER_SECRET=x\n', encoding="utf-8")
    llm.load_env_file(path)
    assert os.environ.pop("GROQ_API_KEY") == "abc"
    assert "OTHER_SECRET" not in os.environ


def test_batched_reply_is_matched_by_id():
    batch = [evalset.Request("t", "p", 2), evalset.Request("t", "p", 2)]
    data = {"items": [{"id": 2, "questions": ["b?"]}, {"id": "1", "questions": ["a?", 3]}]}
    assert evalset.split_reply(data, batch) == [["a?"], ["b?"]]
    assert evalset.split_reply({"items": data["items"][:1]}, batch) is None
    assert evalset.split_reply([], batch) is None


def test_quota_exhaustion_keeps_partial_work(tmp_path):
    from paperqa.chunking import Chunk

    class OneBatch(evalset.OfflineBackend):
        batch_size = 1
        calls = 0

        def generate(self, batch):
            self.calls += 1
            if self.calls > 1:
                raise llm.QuotaExhausted("done for today")
            return super().generate(batch)

    text = "retrieval encoder decoder attention contrastive benchmark"
    sampled = [
        (split, Chunk(f"{split}::section200::0", split, "Method", 1, 0, 6, text))
        for split in ("train", "test")
    ]
    titles = {"train": "A", "test": "B"}
    questions, _, pending = evalset.generate_questions(
        sampled, titles, OneBatch(), tmp_path / "raw.jsonl", seed=1
    )
    assert {q["split"] for q in questions} == {"test"}  # evaluation splits go first
    assert pending == {"train": 1}
