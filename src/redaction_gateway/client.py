"""A small caller for the gateway: streams a file, collects everything it gets back."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed


# The caller's own connection logs here, so a leak scan of the gateway's logs can tell the two sides apart.
CALLER_LOGGER = logging.getLogger("caller.websocket")


def positive_float(text: str) -> float:
    """Parse a finite playback multiplier."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return value


@dataclass
class CallResult:
    call_id: str = ""
    messages: list[dict] = field(default_factory=list)  # every JSON message, in order
    audio: bytes = b""  # the redacted MP3 clips, concatenated in order
    blocked_reason: str | None = None
    close_code: int | None = None
    done: bool = False

    @property
    def utterances(self) -> list[dict]:
        return [m["utterance"] for m in self.messages if m.get("type") == "utterance"]

    @property
    def wire_text(self) -> str:
        """Everything text-shaped the caller received, for leak scanning."""
        return "\n".join(json.dumps(m, sort_keys=True) for m in self.messages)


def probe_duration(path: Path) -> float | None:
    """Audio length in seconds via ffprobe, or None when ffprobe is not installed."""
    if not shutil.which("ffprobe"):
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


async def stream_file(
    ws_url: str,
    token: str,
    path: Path,
    *,
    duration_s: float | None = None,
    speed: float = 1.0,
    chunk_size: int = 4096,
    audio_params: dict[str, str] | None = None,
    on_message=None,
) -> CallResult:
    """Send ``path`` to the gateway, paced to ``duration_s / speed``, and collect the reply.

    With ``speed=1`` and a known duration the audio arrives in real time, like a live call.
    Without a duration the file is sent as fast as the socket allows.
    """
    data = path.read_bytes()
    chunks = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
    delay = (duration_s / speed / len(chunks)) if duration_s and chunks else 0.0
    # Lag is only meaningful when audio arrives in real time.
    realtime = bool(duration_s) and speed == 1.0
    query = urlencode({**(audio_params or {}), **({} if realtime else {"realtime": "false"})})
    headers = {"Authorization": f"Bearer {token}"}  # not in the URL, so it stays out of access logs
    result = CallResult()

    async with connect(f"{ws_url}?{query}" if query else ws_url, additional_headers=headers, logger=CALLER_LOGGER, max_size=8 << 20) as ws:

        async def send() -> None:
            try:
                for chunk in chunks:
                    await ws.send(chunk)
                    if delay:
                        await asyncio.sleep(delay)
                await ws.send("")
            except ConnectionClosed:
                pass

        sender = asyncio.create_task(send())
        try:
            async for frame in ws:
                if isinstance(frame, bytes):
                    result.audio += frame
                    continue
                message = json.loads(frame)
                result.messages.append(message)
                if on_message:
                    on_message(message)
                kind = message.get("type")
                if kind == "ready":
                    result.call_id = message["call_id"]
                elif kind == "blocked":
                    result.blocked_reason = message["reason"]
                elif kind == "done":
                    result.done = True
        except ConnectionClosed:
            pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        result.close_code = ws.close_code
    return result
