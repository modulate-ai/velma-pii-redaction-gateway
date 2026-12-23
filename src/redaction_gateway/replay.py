"""Stream one audio file through the gateway and show what comes out.

``gateway-replay PLN-01`` (a fixture clip id, or any audio file path) runs the real gateway
against a mock Velma (no key needed). ``--velma live`` uses the real API and spends credits.
``--url ws://host:port/ws --token ...`` talks to a gateway that is already running.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .client import CallResult, probe_duration, positive_float, stream_file
from .harness import Stack
from .mock_velma import SCENARIOS, fixtures_dir, load_manifest
from .protocol import tag_counts


def _describe(message: dict) -> str | None:
    kind = message.get("type")
    if kind == "utterance":
        u = message["utterance"]
        return f"  [{u['start_ms'] / 1000:5.1f}s] speaker {u['speaker']} ({u['language']}): {u['text']}"
    if kind == "blocked":
        return f"  BLOCKED ({message['reason']}): the gateway stopped all output for this call"
    return None


def resolve_audio(arg: str) -> Path | None:
    """A file path, or the id of a bundled fixture clip such as ``PLN-01``."""
    path = Path(arg)
    if path.is_file():
        return path
    try:
        manifest = load_manifest()
    except FileNotFoundError:
        return None
    for clip in manifest:
        if clip["script_id"] == arg:
            return fixtures_dir() / clip["file"]
    return None


def _duration(path: Path, given: float | None) -> float | None:
    if given:
        return given
    try:
        manifest = load_manifest()
    except FileNotFoundError:  # a custom FIXTURES_DIR without a manifest
        manifest = []
    for clip in manifest:
        if clip["file"].endswith(path.name):
            return clip["duration_sec"]
    return probe_duration(path)


async def run(args: argparse.Namespace) -> int:
    path = resolve_audio(args.audio)
    if path is None:
        print(f"No such file or fixture clip: {args.audio}", file=sys.stderr)
        return 2
    duration = _duration(path, args.duration)
    params = {k: v for k, v in (("audio_format", args.audio_format), ("sample_rate", args.sample_rate), ("num_channels", args.num_channels), ("language", args.language)) if v}
    if duration is None:
        print("Audio length unknown (no ffprobe, not a fixture): sending unpaced. Pass --duration to pace it.")

    def show(message: dict) -> None:
        line = _describe(message)
        if line:
            print(line)

    async def go(url: str, token: str) -> CallResult:
        return await stream_file(
            url, token, path, duration_s=duration, speed=args.speed, audio_params=params, on_message=show
        )

    if args.url:
        print(f"Replaying {path.name} to {args.url}")
        result = await go(args.url, args.token)
    else:
        live_key = None
        if args.velma == "live":
            live_key = os.environ.get("VELMA_API_KEY", "")
            if not live_key:
                print("--velma live needs VELMA_API_KEY in the environment.", file=sys.stderr)
                return 2
        else:
            print(f"Mock Velma, scenario {args.scenario!r}. It returns scripted redactions and silent audio, it does not analyse the audio.")
        print(f"Replaying {path.name} ({duration or 0:.1f}s) at x{args.speed:g}\n")
        async with Stack(args.scenario, live_api_key=live_key, keep_dir=Path(args.keep) if args.keep else None, done_timeout_s=60.0 if live_key else 2.0) as stack:
            result = await go(stack.ws_url, stack.token)
            lag = stack.store.lag_stats()
            if args.keep:
                print(f"\nGateway output kept in {stack.dir}")
            if lag.get("utterances") and args.speed == 1:
                print(f"Lag after end of speech: p50 {lag['p50_ms']} ms, max {lag['max_ms']} ms")

    tags = tag_counts(result.wire_text)
    print(f"\nResult: {len(result.utterances)} utterances, {sum(tags.values())} redactions {tags or ''}, "
          f"{len(result.audio)} bytes of redacted audio")
    if result.blocked_reason or not result.done:
        if result.audio:
            print(f"Call did not finish: {args.out} not written (the {len(result.audio)} bytes received are partial)")
        return 1
    if result.audio and args.out:
        Path(args.out).write_bytes(result.audio)
        print(f"Wrote {args.out}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("audio", help="a fixture clip id such as PLN-01, or an audio file")
    parser.add_argument("--velma", choices=("mock", "live"), default="mock")
    parser.add_argument("--scenario", choices=SCENARIOS, default="redact", help="mock scenario (default redact)")
    parser.add_argument("--speed", type=positive_float, default=4.0, help="playback speed (1 = real time)")
    parser.add_argument("--duration", type=float, help="audio length in seconds, used for pacing")
    parser.add_argument("--audio-format", help="raw formats such as mulaw need this plus --sample-rate and --num-channels")
    parser.add_argument("--sample-rate")
    parser.add_argument("--num-channels")
    parser.add_argument("--language")
    parser.add_argument("--out", default="redacted.mp3", help="where to write the redacted audio")
    parser.add_argument("--keep", help="keep the gateway's output files and audit database in this directory")
    parser.add_argument("--url", help="gateway WebSocket URL, to replay against a running gateway")
    parser.add_argument("--token", default=os.environ.get("GATEWAY_TOKEN", ""))
    args = parser.parse_args()
    from .__main__ import load_dotenv

    load_dotenv(Path(".env"))
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
