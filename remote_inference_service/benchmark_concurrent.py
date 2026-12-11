#!/usr/bin/env python3
"""Measure one-GPU protocol-v2 Opus streaming capacity with live-user-like audio streams.

Each virtual user opens one ``subtitle_stream`` WebSocket, streams real-time
40 ms 32 kbps Opus packets from a 16 kHz mono WAV file, and records incoming
``frame`` / ``final_row`` counts and time-to-first-subtitle / translation.

Run this on the inference host, for example::

    python benchmark_concurrent.py --url ws://127.0.0.1:18775 \
      --audio /tmp/normal-speech.wav --users 4 --duration 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_inference.opus_audio import FRAME_MS, FRAME_SAMPLES, RawOpusEncoder  # noqa: E402
from local_inference.remote_client import PROTOCOL_VERSION, REQUIRED_AUDIO_ENCODING, STREAM_SERVICE  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:18775")
    parser.add_argument("--audio", required=True, help="16 kHz mono signed 16-bit PCM WAV")
    parser.add_argument("--users", type=int, default=1)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--target-lang", default="zh")
    return parser.parse_args()


def load_opus_packets(path: str) -> list[bytes]:
    with wave.open(str(Path(path)), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2:
            raise ValueError("audio must be 16 kHz, mono, signed 16-bit PCM WAV")
        pcm = wav.readframes(wav.getnframes())
    if len(pcm) < FRAME_SAMPLES * 2:
        raise ValueError("audio is shorter than one 40 ms Opus frame")
    encoder = RawOpusEncoder(16000)
    try:
        packets = encoder.encode(pcm)
        packets.extend(encoder.finish())
    finally:
        encoder.close()
    return packets


@dataclass
class Measurements:
    first_source_ms: list[float] = field(default_factory=list)
    first_translation_ms: list[float] = field(default_factory=list)
    frames: int = 0
    finals: int = 0
    errors: list[str] = field(default_factory=list)


async def virtual_user(
    user_id: int,
    args: argparse.Namespace,
    packets: list[bytes],
    measurements: Measurements,
) -> None:
    try:
        async with connect(args.url, max_size=16 * 1024 * 1024) as ws:
            await ws.send(json.dumps({
                "type": "init",
                "protocol_version": PROTOCOL_VERSION,
                "service": STREAM_SERVICE,
                "audio_encoding": REQUIRED_AUDIO_ENCODING,
                "sample_rate": 16000,
                "frame_ms": FRAME_MS,
                "source_language": "auto",
                "translation": "one_way",
                "translation_target_lang": args.target_lang,
                "translation_enabled": True,
                "machine_translation": True,
            }))
            reply = json.loads(await ws.recv())
            if reply.get("type") != "init_ok":
                raise RuntimeError(f"init failed: {reply}")

            started = time.perf_counter()
            got_source = False
            got_translation = False

            async def receiver() -> None:
                nonlocal got_source, got_translation
                async for raw in ws:
                    if isinstance(raw, (bytes, bytearray)):
                        continue
                    msg = json.loads(raw)
                    msg_type = msg.get("type")
                    if msg_type == "frame":
                        measurements.frames += 1
                        elapsed = (time.perf_counter() - started) * 1000
                        for row in (msg.get("frame") or {}).get("local_segments") or []:
                            if not got_source and row.get("source"):
                                got_source = True
                                measurements.first_source_ms.append(elapsed)
                            if not got_translation and row.get("translation"):
                                got_translation = True
                                measurements.first_translation_ms.append(elapsed)
                    elif msg_type == "final_row":
                        measurements.finals += 1
                    elif msg_type == "error":
                        measurements.errors.append(f"user {user_id}: {msg}")
                    elif msg_type == "stopped":
                        return

            recv_task = asyncio.create_task(receiver())
            idx = 0
            deadline = started + args.duration
            while time.perf_counter() < deadline:
                await ws.send(packets[idx % len(packets)])
                idx += 1
                await asyncio.sleep(FRAME_MS / 1000.0)
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(recv_task, timeout=15.0)
    except Exception as exc:
        measurements.errors.append(f"user {user_id}: {exc}")


async def main() -> None:
    args = parse_args()
    packets = load_opus_packets(args.audio)
    measurements = Measurements()
    await asyncio.gather(
        *(virtual_user(i, args, packets, measurements) for i in range(args.users))
    )
    summary = {
        "users": args.users,
        "duration_s": args.duration,
        "frames": measurements.frames,
        "finals": measurements.finals,
        "first_source_ms_median": round(statistics.median(measurements.first_source_ms), 1)
        if measurements.first_source_ms else None,
        "first_translation_ms_median": round(statistics.median(measurements.first_translation_ms), 1)
        if measurements.first_translation_ms else None,
        "errors": measurements.errors[:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if measurements.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
