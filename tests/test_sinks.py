import json
from dataclasses import replace

import httpx
import pytest

from redaction_gateway.protocol import Clip, DoneOut, UtteranceOut
from redaction_gateway.sinks import (
    FileSink,
    LLMSink,
    WebhookSink,
    done_json,
    utterance_json,
)


def utterance(text="Hi <pii:name></pii:name>.", clip=Clip(0, 1000), audio=b"mp3"):
    return UtteranceOut("u1", text, 0, 1000, 2, "en", clip, audio)


def test_utterance_json_has_exactly_the_whitelisted_fields():
    assert utterance_json(utterance()) == {
        "type": "utterance",
        "utterance": {
            "utterance_uuid": "u1", "text": "Hi <pii:name></pii:name>.", "start_ms": 0,
            "duration_ms": 1000, "speaker": 2, "language": "en",
        },
        "redacted_audio": {"start_ms": 0, "duration_ms": 1000},
    }  # fmt: skip
    assert utterance_json(utterance(clip=None, audio=None))["redacted_audio"] is None


def test_audio_bytes_never_enter_the_json():
    assert "mp3" not in json.dumps(utterance_json(utterance())) and "audio" not in utterance_json(utterance())["utterance"]


def test_done_json():
    assert done_json(DoneOut(5600, Clip(5000, 600), b"x")) == {
        "type": "done", "duration_ms": 5600, "trailing_redacted_audio": {"start_ms": 5000, "duration_ms": 600},
    }  # fmt: skip
    assert done_json(DoneOut(1, None, None))["trailing_redacted_audio"] is None


def webhook(handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return WebhookSink("http://hook.test/x", "", client, 5.0, backoff_s=0.001, **kw)


async def test_webhook_retries_5xx_and_429_then_succeeds():
    codes = iter([503, 429, 200])
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["sequence"])
        return httpx.Response(next(codes))

    await webhook(handler, retries=2).handle("c", utterance())
    assert calls == [0, 0, 0]  # the same payload each time, same sequence number


async def test_webhook_gives_up_after_the_last_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500)

    with pytest.raises(httpx.HTTPStatusError):
        await webhook(handler, retries=2).handle("c", utterance())
    assert len(calls) == 3


async def test_webhook_does_not_retry_a_4xx_that_will_never_succeed():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        await webhook(handler, retries=2).handle("c", utterance())
    assert len(calls) == 1


async def test_webhook_retries_network_errors():
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("refused")
        return httpx.Response(200)

    await webhook(handler, retries=2).handle("c", utterance())
    assert len(attempts) == 3


async def test_sequence_numbers_let_a_receiver_spot_a_missing_utterance():
    seen, fail_next = [], [False, True, False]

    def handler(request):
        body = json.loads(request.content)
        if body["event"] == "utterance" and fail_next.pop(0):
            return httpx.Response(404)
        seen.append(body)
        return httpx.Response(200)

    sink = webhook(handler, retries=0)
    for _ in range(3):
        try:
            await sink.handle("c", utterance())
        except httpx.HTTPStatusError:
            pass
    await sink.finish("c", "completed", 99)
    assert [b["sequence"] for b in seen if b["event"] == "utterance"] == [0, 2]  # 1 never arrived
    assert seen[-1]["event"] == "call.completed" and seen[-1]["utterances"] == 3


async def test_file_sink_appends_transcript_lines_and_audio(tmp_path):
    sink = FileSink(str(tmp_path))
    first = utterance(audio=b"aa")
    second = utterance(text="Bye.", audio=b"bb")
    await sink.handle("call-1", first)
    await sink.handle("call-1", second)
    await sink.handle("call-1", DoneOut(2000, Clip(2000, 100), b"cc"))

    folder = tmp_path / "call-1"
    lines = (folder / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [utterance_json(first), utterance_json(second)]
    assert (folder / "redacted.mp3").read_bytes() == b"aabbcc"

    silent = utterance(text="No audio.", clip=None, audio=None)
    await sink.handle("call-1", silent)
    await sink.handle("call-1", DoneOut(3000, None, None))
    lines = (folder / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[-1]) == utterance_json(silent)
    assert (folder / "redacted.mp3").read_bytes() == b"aabbcc"

    await sink.handle("call-2", utterance(audio=b"zz"))
    other = tmp_path / "call-2"
    assert (other / "redacted.mp3").read_bytes() == b"zz"
    assert len((other / "transcript.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert (folder / "redacted.mp3").read_bytes() == b"aabbcc"


def llm_sink(handler, tmp_path, api_key="secret"):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMSink("http://llm.test/v1", api_key, "test-model", str(tmp_path), client, 5.0)


def recording_llm_handler(requests):
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "A short summary."}}]})

    return handler


@pytest.mark.parametrize("status", ["blocked", "aborted"])
async def test_llm_sink_makes_no_request_for_uncompleted_calls(tmp_path, status):
    requests = []
    sink = llm_sink(recording_llm_handler(requests), tmp_path)
    await sink.handle("call-1", utterance())
    await sink.finish("call-1", status, 1000)
    assert requests == []
    assert not (tmp_path / "call-1" / "llm_summary.txt").exists()


async def test_llm_sink_makes_no_request_without_utterances(tmp_path):
    requests = []
    sink = llm_sink(recording_llm_handler(requests), tmp_path)
    await sink.finish("call-1", "completed", 1000)
    assert requests == []
    assert not (tmp_path / "call-1" / "llm_summary.txt").exists()


@pytest.mark.parametrize("api_key,expected", [("secret", "Bearer secret"), ("", None)])
async def test_llm_sink_posts_completed_call_and_writes_summary(tmp_path, api_key, expected):
    requests = []
    sink = llm_sink(recording_llm_handler(requests), tmp_path, api_key=api_key)
    await sink.handle("call-1", replace(utterance(text="Hello."), speaker=1))
    await sink.handle("call-1", utterance(text="Hi there."))
    await sink.finish("call-1", "completed", 2000)

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://llm.test/v1/chat/completions"
    assert request.headers.get("authorization") == expected
    body = json.loads(request.content)
    assert body["messages"][-1] == {"role": "user", "content": "Speaker 1: Hello.\nSpeaker 2: Hi there."}
    summary = tmp_path / "call-1" / "llm_summary.txt"
    assert summary.read_text(encoding="utf-8") == "A short summary."
