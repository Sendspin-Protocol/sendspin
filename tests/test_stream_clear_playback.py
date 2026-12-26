"""Stream clears from an aiosendspin server to the audio device of a player."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from aiosendspin.models.types import AudioCodec
from aiosendspin.server import AudioFormat
from aiosendspin.server.push_stream import PushStream
from player_loopback import (
    SAMPLE_RATE,
    RecordingOutputStream,
    connected_player,
    use_recording_output,
)

import sendspin.daemon.daemon as daemon_module
from sendspin.audio import AudioPlayer
from sendspin.serve.server import SendspinPlayerServer

_FORMAT = AudioFormat(SAMPLE_RATE, 16, 2)
_ORIGINAL = 1
_REPLACEMENT = 2
_SILENCE = 0


@pytest.fixture(autouse=True)
def _fake_audio_device(monkeypatch: pytest.MonkeyPatch) -> None:
    use_recording_output(monkeypatch)
    # The fake device asks for audio from a sleep loop, whose jitter reads as a sync error.
    # Keep the sync correction from dropping or repeating single frames for that, so the
    # output compares exactly.
    monkeypatch.setattr(AudioPlayer, "_CORRECTION_DEADBAND_US", 10**9)


def _audio(source: int, first_frame: int, frames: int) -> bytes:
    """Return audio whose frames each hold their source and their position in the stream."""
    position = np.arange(first_frame, first_frame + frames)
    audio = np.empty((frames, 2), dtype="<i2")
    audio[:, 0] = 1 + (position & 0x3FFF)
    audio[:, 1] = (source << 12) | (position >> 14)
    return audio.tobytes()


def _played(output: RecordingOutputStream) -> tuple[list[int], list[int]]:
    """Return the source and position of every frame played from the first to the last sound."""
    frames = np.frombuffer(bytes(output.written), dtype="<i2").reshape(-1, 2).astype(np.int64)
    sounding = np.flatnonzero(frames.any(axis=1))
    frames = frames[sounding[0] : sounding[-1] + 1]
    sources = frames[:, 1] >> 12
    positions = ((frames[:, 1] & 0xFFF) << 14) | (frames[:, 0] - 1)
    return sources.tolist(), np.where(sources == _SILENCE, -1, positions).tolist()


def _frame_at(timestamp_us: int, stream_start_us: int) -> int:
    return (timestamp_us - stream_start_us) * SAMPLE_RATE // 1_000_000


async def _start_stream(
    server: SendspinPlayerServer, codec: AudioCodec = AudioCodec.PCM
) -> tuple[PushStream, int, RecordingOutputStream]:
    """Buffer six seconds of original audio and return once the device plays it."""
    async with asyncio.timeout(10):
        while not server.connected_clients:
            await asyncio.sleep(0.01)
        [peer] = server.connected_clients
        while (player := peer.role("player@v1")) is None:
            await asyncio.sleep(0.01)
        assert player.set_preferred_format(_FORMAT, codec)
        stream = peer.group.start_stream()
        stream.prepare_audio(_audio(_ORIGINAL, 0, 6 * SAMPLE_RATE), _FORMAT)
        stream_start_us = await stream.commit_audio()
        while not RecordingOutputStream.opened or not any(RecordingOutputStream.opened[0].written):
            await asyncio.sleep(0.05)
    return stream, stream_start_us, RecordingOutputStream.opened[0]


def _buffered_chunk_starts(output: RecordingOutputStream) -> list[int]:
    """Return the server timestamps of the chunks the player holds for the device."""
    return [chunk.server_timestamp_us for chunk in list(output.player._queue.queue)]


async def _replace_from(stream: PushStream, cut_us: int, stream_start_us: int) -> None:
    """Cut the stream at a timestamp and commit three seconds of replacement audio from it."""
    assert await stream.clear_from(cut_us)
    cut_frame = _frame_at(cut_us, stream_start_us)
    stream.prepare_audio(_audio(_REPLACEMENT, cut_frame, 3 * SAMPLE_RATE), _FORMAT)
    assert await stream.commit_audio() == cut_us


async def _play_until(server: SendspinPlayerServer, timestamp_us: int) -> None:
    """Wait until the device has played the audio up to a server timestamp."""
    await asyncio.sleep((timestamp_us - server.clock.now_us()) / 1_000_000 + 0.3)


def _assert_switched_seamlessly(
    output: RecordingOutputStream, switch_frame: int, played_until_frame: int
) -> None:
    """Check that the original audio played up to a frame and the replacement from there on."""
    sources, positions = _played(output)
    first = positions[0]
    assert first < switch_frame < played_until_frame <= positions[-1]
    count = played_until_frame - first
    assert positions[:count] == list(range(first, played_until_frame))
    assert sources[:count] == [_ORIGINAL] * (switch_frame - first) + [_REPLACEMENT] * (
        played_until_frame - switch_frame
    )


@pytest.mark.parametrize("codec", [AudioCodec.PCM, AudioCodec.FLAC])
async def test_timestamped_clear_replaces_buffered_audio_without_a_gap(
    tmp_path: Path, codec: AudioCodec
) -> None:
    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server, codec)
        playback_started = output.player._playback_started_loop_time_us
        cut_us = next(
            start
            for start in _buffered_chunk_starts(output)
            if start >= server.clock.now_us() + 1_000_000
        )

        await _replace_from(stream, cut_us, stream_start_us)
        await _play_until(server, cut_us + 500_000)
        stream.stop()

    cut_frame = _frame_at(cut_us, stream_start_us)
    _assert_switched_seamlessly(output, cut_frame, cut_frame + SAMPLE_RATE // 2)
    assert output.player._playback_started_loop_time_us == playback_started != 0


async def test_timestamped_clear_beyond_the_buffered_audio_keeps_all_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A player that buffers about a second has the server hold the rest back.
    player_support = daemon_module.ClientHelloPlayerSupport
    monkeypatch.setattr(
        daemon_module,
        "ClientHelloPlayerSupport",
        lambda **kwargs: player_support(**{**kwargs, "buffer_capacity": 200_000}),
    )

    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server)
        buffered = _buffered_chunk_starts(output)
        cut_us = buffered[-1] + 40 * (buffered[-1] - buffered[-2])

        await _replace_from(stream, cut_us, stream_start_us)
        await _play_until(server, cut_us + 500_000)
        stream.stop()

    cut_frame = _frame_at(cut_us, stream_start_us)
    _assert_switched_seamlessly(output, cut_frame, cut_frame + SAMPLE_RATE // 2)


async def test_audio_the_device_already_took_plays_on_after_a_timestamped_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The device takes audio half a second before it plays, more than the lead of a cut.
    monkeypatch.setattr(RecordingOutputStream, "output_latency", 0.5)

    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server)
        # Hold the device until the replacement arrived, which is a matter of timing otherwise.
        output.hold()
        buffered = _buffered_chunk_starts(output)
        taken_until_us = buffered[0]
        cut_us = taken_until_us - 6 * (buffered[1] - buffered[0])

        await _replace_from(stream, cut_us, stream_start_us)
        async with asyncio.timeout(5):
            while not _buffered_chunk_starts(output):
                await asyncio.sleep(0.01)
        output.release()
        await _play_until(server, taken_until_us)
        stream.stop()

    taken_until_frame = _frame_at(taken_until_us, stream_start_us)
    assert taken_until_frame > _frame_at(cut_us, stream_start_us)
    _assert_switched_seamlessly(output, taken_until_frame, taken_until_frame + SAMPLE_RATE // 2)


async def test_plain_clear_drops_all_buffered_audio(tmp_path: Path) -> None:
    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server)
        cleared_at_frame = _frame_at(server.clock.now_us(), stream_start_us)

        stream.clear()
        stream.prepare_audio(_audio(_REPLACEMENT, 0, SAMPLE_RATE), _FORMAT)
        await _play_until(server, await stream.commit_audio() + 500_000)
        stream.stop()

    sources, positions = _played(output)
    original = sources.count(_ORIGINAL)
    silence = sources.count(_SILENCE)
    replacement = len(sources) - original - silence
    assert sources == [_ORIGINAL] * original + [_SILENCE] * silence + [_REPLACEMENT] * replacement
    assert silence > 0
    # The audio buffered beyond what the device already took is gone.
    assert positions[original - 1] < cleared_at_frame + SAMPLE_RATE // 4
    first_replacement = positions[-replacement]
    assert positions[-replacement:] == list(
        range(first_replacement, first_replacement + replacement)
    )
    assert replacement > SAMPLE_RATE // 4
