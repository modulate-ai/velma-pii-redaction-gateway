"""Plant known sensitive values, run them through the gateway, fail if any come out.

``gateway-leaktest`` streams the fixture clips (VoicePII-Bench-EN, one sensitive
value per clip) through a real gateway and then searches every place the value
could end up:

* everything the caller received,
* every file the file sink and the LLM hand-off wrote,
* every webhook body and every LLM request,
* the audit database,
* the gateway's log output,
* optionally the redacted audio itself, re-transcribed by Velma (``--check-audio``).

Exit code 0: no leaks. Exit code 1: at least one leak, or no redaction at all.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .client import CALLER_LOGGER, CallResult, positive_float, stream_file
from .harness import Stack
from .leak import Leak, find_leak, transcribe
from .mock_velma import SCENARIOS, fixtures_dir, load_manifest
from .protocol import tag_counts


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def _read_tree(root: Path) -> str:
    parts = []
    if root.exists():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                parts.append(path.read_bytes().decode("latin-1"))
    return "\n".join(parts)


async def run(args: argparse.Namespace) -> int:
    directory = Path(args.fixtures) if args.fixtures else fixtures_dir()
    clips = load_manifest(directory)
    if args.clips:
        clips = [c for c in clips if c["script_id"] in args.clips]
    if not clips:
        print("No clips selected.", file=sys.stderr)
        return 2

    live_key = None
    if args.velma == "live":
        live_key = os.environ.get("VELMA_API_KEY", "")
        if not live_key:
            print("--velma live needs VELMA_API_KEY in the environment.", file=sys.stderr)
            return 2
    elif args.check_audio:
        print("--check-audio needs --velma live (the mock returns silence).", file=sys.stderr)
        return 2

    capture = _LogCapture()
    # Only the test caller's own connection is left out. Uvicorn, the mock servers and the gateway are all scanned.
    capture.addFilter(lambda record: not record.name.startswith("caller"))
    capture.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
    # uvicorn's loggers do not propagate to the root logger, so the handler goes on them too.
    capture_loggers = [logging.getLogger(name) for name in ("", "uvicorn", "uvicorn.access")]
    previous_level = capture_loggers[0].level

    results: dict[str, CallResult] = {}
    stt: dict[str, str] = {}
    leaks: list[Leak] = []
    started = time.monotonic()
    try:
        # log_level=debug: the gateway server runs with the options main() uses, at the most verbose level.
        async with Stack(
            args.scenario, live_api_key=live_key, done_timeout_s=60.0 if live_key else 2.0, log_level="debug"
        ) as stack:
            # Attach after the stack is up: building uvicorn's config resets its handlers.
            for logger in capture_loggers:
                logger.addHandler(capture)
            capture_loggers[0].setLevel(logging.DEBUG)
            semaphore = asyncio.Semaphore(min(args.concurrency, stack.settings.velma_max_streams))

            async def one(clip: dict) -> None:
                async with semaphore:
                    results[clip["script_id"]] = await stream_file(
                        stack.ws_url,
                        stack.token,
                        directory / clip["file"],
                        duration_s=clip["duration_sec"],
                        speed=args.speed,
                    )

            await asyncio.gather(*(one(c) for c in clips))

            # A browser cannot set headers, so it puts the token in the URL. That request line must not be logged either.
            async with connect(f"{stack.ws_url}?token={stack.token}", logger=CALLER_LOGGER) as browser:
                await browser.send("")
                try:
                    async for _ in browser:
                        pass
                except ConnectionClosed:
                    pass

            if args.check_audio:
                async with httpx.AsyncClient() as http:
                    for clip in clips:
                        audio = results[clip["script_id"]].audio
                        stt[clip["script_id"]] = await transcribe(live_key, audio, http) if audio else ""

            surfaces = {
                "wire (what the caller received)": "\n".join(r.wire_text for r in results.values()),
                "files (transcripts, LLM summaries)": _read_tree(Path(stack.settings.out_dir)),
                "webhook bodies": "\n".join(w["body"] for w in stack.capture.state.webhooks),
                "LLM requests": json.dumps(stack.capture.state.llm),
                "audit database": stack.store.dump(),
                "gateway logs": "\n".join(capture.lines),
            }
            secrets = {
                "Velma API key": stack.settings.velma_api_key,
                "gateway token": stack.settings.gateway_token,
                "LLM API key": stack.settings.llm_api_key,
                "webhook secret": stack.settings.webhook_secret,
            }
            lag = stack.store.lag_stats()
            webhook_count = len(stack.capture.state.webhooks)
            llm_count = len(stack.capture.state.llm)
    finally:
        for logger in capture_loggers:
            logger.removeHandler(capture)
        capture_loggers[0].setLevel(previous_level)

    # Credentials must not appear anywhere either, not only the planted values.
    for secret_name, secret in secrets.items():
        if not secret:
            continue
        for surface, text in surfaces.items():
            if secret in text:
                leaks.append(Leak("-", surface, f"the {secret_name}"))

    rows = []
    for clip in clips:
        sid = clip["script_id"]
        result = results[sid]
        leaked_here: list[Leak] = []
        for name, text in surfaces.items():
            how = find_leak(text, clip["text"], clip["value"])
            if how:
                leaked_here.append(Leak(sid, name, how))
        if args.check_audio:
            how = find_leak(stt[sid], clip["text"], clip["value"])
            if how:
                leaked_here.append(Leak(sid, "redacted audio (re-transcribed)", how))
        tags = tag_counts(result.wire_text)
        redacted = bool(tags)
        if not redacted:
            leaked_here.append(Leak(sid, "wire (what the caller received)", "no redaction tag came back, so nothing was removed"))
        if result.blocked_reason:
            leaked_here.append(Leak(sid, "call", f"call was blocked ({result.blocked_reason}), nothing to check"))
        leaks += leaked_here
        rows.append((sid, clip["entity_class"], clip["value"], sum(tags.values()), "LEAK" if leaked_here else "ok"))

    print(f"Gateway leak test, Velma {args.velma}" + (f" (scenario {args.scenario!r})" if args.velma == "mock" else ""))
    if args.velma == "mock":
        print("Mock Velma returns scripted redactions and silent audio. This run tests the gateway, not Velma.")
    audio_s = sum(c["duration_sec"] for c in clips)
    print(f"{len(clips)} clips, {audio_s:.0f}s of audio, speed x{args.speed:g}, {time.monotonic() - started:.0f}s wall time")
    print(f"Searched: {', '.join(surfaces)}" + (", redacted audio (re-transcribed)" if args.check_audio else ""))
    print(f"Also searched for: {', '.join(name for name, secret in secrets.items() if secret)}")
    print("Also probed: a browser-style connection with the token in the URL, and every log line at debug")
    print(f"Received by the sinks: {webhook_count} webhook calls, {llm_count} LLM requests\n")
    print(f"{'clip':<9}{'entity class':<30}{'planted value':<28}{'tags':>5}  result")
    for sid, entity, value, tags, verdict in rows:
        print(f"{sid:<9}{entity[:28]:<30}{value[:26]:<28}{tags:>5}  {verdict}")
    for leak in leaks:
        print(f"  LEAK {leak.clip}: found in {leak.surface}: {leak.how}")
    if lag.get("utterances") and args.speed == 1:
        print(
            f"\nLag after the end of speech, {lag['utterances']} utterances: p50 {lag['p50_ms']} ms, "
            f"p95 {lag['p95_ms']} ms, max {lag['max_ms']} ms"
        )
    print(f"\n{'FAIL' if leaks else 'PASS'}: {len(leaks)} leak(s)")

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(
                {
                    "velma": args.velma,
                    "scenario": args.scenario if args.velma == "mock" else None,
                    "speed": args.speed,
                    "checked_audio": args.check_audio,
                    "clips": [
                        {"script_id": r[0], "entity_class": r[1], "tags": r[3], "result": r[4]} for r in rows
                    ],
                    "leaks": [leak.__dict__ for leak in leaks],
                    "lag": lag if args.speed == 1 else None,
                },
                indent=2,
            )
            + "\n"
        )
    return 1 if leaks else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--velma", choices=("mock", "live"), default="mock")
    parser.add_argument("--scenario", choices=SCENARIOS, default="redact", help="mock scenario (default redact)")
    parser.add_argument("--clips", nargs="*", help="script ids to run, default all fixtures")
    parser.add_argument("--speed", type=positive_float, default=8.0, help="playback speed; use 1 for real-time lag figures")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--check-audio", action="store_true", help="re-transcribe the redacted audio with Velma (live only)")
    parser.add_argument("--report", help="write a JSON report here")
    parser.add_argument("--fixtures", help="fixtures directory (default: ./fixtures next to the package)")
    args = parser.parse_args()
    from .__main__ import load_dotenv

    load_dotenv(Path(".env"))
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
