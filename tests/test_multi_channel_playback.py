"""5.1 and 7.1 streams from an aiosendspin server to the audio device of a player."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import sounddevice
from aiohttp.test_utils import TestServer
from aiosendspin.models.types import AudioCodec
from aiosendspin.noise import Identity, InMemoryClientPairingStore
from aiosendspin.server import AudioFormat

from sendspin.audio_connector import AudioStreamHandler
from sendspin.audio_devices import AudioDevice
from sendspin.daemon.daemon import DaemonArgs, SendspinDaemon
from sendspin.serve.server import SendspinPlayerServer
from sendspin.settings import ClientSettings

_SAMPLE_RATE = 48_000


class _RecordingOutputStream:
    """A PortAudio output stream that records what the player writes, in real time."""

    opened: ClassVar[list[_RecordingOutputStream]] = []

    def __init__(
        self, *, samplerate: int, channels: int, dtype: str, blocksize: int, callback, **_
    ) -> None:
        assert samplerate == _SAMPLE_RATE
        self.opened.append(self)
        self.written = bytearray()
        self.channels = channels
        self.sample_size = {"int16": 2, "int24": 3}[dtype]
        self.player = callback.__self__
        self.latency = blocksize / samplerate
        self._blocksize = blocksize
        self._callback = callback
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join()

    def close(self) -> None:
        return

    def _run(self) -> None:
        while not self._stopped.wait(self.latency):
            block = bytearray(self._blocksize * self.channels * self.sample_size)
            now = time.monotonic()
            self._callback(
                memoryview(block),
                self._blocksize,
                SimpleNamespace(currentTime=now, outputBufferDacTime=now + self.latency),
                sounddevice.CallbackFlags(),
            )
            self.written.extend(block)

    def played_frames(self) -> list[list[int]]:
        """Return the distinct frames written, without the silence before the start."""
        samples = np.frombuffer(bytes(self.written), dtype=np.uint8).reshape(-1, self.sample_size)
        padded = np.zeros((len(samples), 4), dtype=np.uint8)
        padded[:, -self.sample_size :] = samples
        frames = padded.view("<i4").reshape(-1, self.channels) >> (32 - 8 * self.sample_size)
        return np.unique(frames[frames.any(axis=1)], axis=0).tolist()


@asynccontextmanager
async def _connected_player(
    tmp_path: Path, max_channels: int
) -> AsyncIterator[SendspinPlayerServer]:
    """Connect the daemon's client and audio handler to a server over a loopback socket."""
    daemon = SendspinDaemon(
        DaemonArgs(
            audio_device=AudioDevice(
                index=0,
                name="Fake",
                output_channels=max_channels,
                sample_rate=_SAMPLE_RATE,
                is_default=True,
            ),
            identity=Identity.generate(),
            pairing_store=InMemoryClientPairingStore(),
            client_name="Player",
            settings=ClientSettings(_settings_file=tmp_path / "settings.json"),
            use_mpris=False,
        )
    )
    handler = AudioStreamHandler(daemon._args.audio_device)
    daemon._audio_handler = handler
    client = daemon._create_client()
    await client.set_unpaired_access(enabled=True)
    handler.attach_client(client)

    server = SendspinPlayerServer(
        loop=asyncio.get_running_loop(), identity=Identity.generate(), server_name="Server"
    )
    # Serve the app without start_server(), which would advertise the server over mDNS.
    async with TestServer(server._create_web_application()) as http_server:
        try:
            await client.connect(str(http_server.make_url(server.API_PATH)))
            yield server
        finally:
            await client.disconnect()
            await handler.shutdown()
            await server.close()


@pytest.fixture(autouse=True)
def _fake_audio_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_RecordingOutputStream, "opened", [])
    monkeypatch.setattr(sounddevice, "RawOutputStream", _RecordingOutputStream)
    monkeypatch.setattr(sounddevice, "check_output_settings", lambda **_: None)
    monkeypatch.setattr(sounddevice, "query_devices", lambda *_: {"hostapi": 0})
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda *_: {"name": "ALSA"})


def _channel_value(channel: int, bit_depth: int) -> int:
    """Return the sample value that marks a channel, using every byte of the sample."""
    return channel * (0x0102 if bit_depth == 16 else 0x010203)


async def _play(
    server: SendspinPlayerServer, codec: AudioCodec, bit_depth: int, channels: int
) -> _RecordingOutputStream:
    """Play a marked signal in this format and return the device stream it played on."""
    audio_format = AudioFormat(_SAMPLE_RATE, bit_depth, channels)
    frame = b"".join(
        _channel_value(channel, bit_depth).to_bytes(bit_depth // 8, "little")
        for channel in range(1, channels + 1)
    )
    already_opened = len(_RecordingOutputStream.opened)

    async with asyncio.timeout(10):
        while not server.connected_clients:
            await asyncio.sleep(0.01)
        [peer] = server.connected_clients
        while (player := peer.role("player@v1")) is None:
            await asyncio.sleep(0.01)
        assert player.set_preferred_format(audio_format, codec)
        stream = peer.group.start_stream()
        for _ in range(4):
            stream.prepare_audio(frame * (_SAMPLE_RATE // 2), audio_format)
            await stream.commit_audio()
        while not (opened := _RecordingOutputStream.opened[already_opened:]) or not any(
            opened[-1].written
        ):
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)
        stream.stop()
    [output] = opened
    assert (output.channels, output.sample_size * 8) == (channels, bit_depth)
    return output


@pytest.mark.parametrize(
    ("codec", "bit_depth", "channels", "host_api", "expected"),
    [
        (AudioCodec.PCM, 16, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 16, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.PCM, 24, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 24, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 16, 8, "ALSA", [1, 2, 5, 6, 3, 4, 7, 8]),
        (AudioCodec.PCM, 16, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
        (AudioCodec.FLAC, 16, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
    ],
)
async def test_every_channel_plays_on_its_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    codec: AudioCodec,
    bit_depth: int,
    channels: int,
    host_api: str,
    expected: list[int],
) -> None:
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda *_: {"name": host_api})

    async with _connected_player(tmp_path, channels) as server:
        output = await _play(server, codec, bit_depth, channels)

    assert output.played_frames() == [[_channel_value(n, bit_depth) for n in expected]]


async def test_only_six_channel_audio_is_reordered_when_the_format_changes(tmp_path: Path) -> None:
    async with _connected_player(tmp_path, 6) as server:
        outputs = [await _play(server, AudioCodec.PCM, 16, channels) for channels in (6, 2, 6)]

    assert len({id(output.player) for output in outputs}) == 1
    surround = [[_channel_value(n, 16) for n in (1, 2, 5, 6, 3, 4)]]
    stereo = [[_channel_value(n, 16) for n in (1, 2)]]
    assert [output.played_frames() for output in outputs] == [surround, stereo, surround]
