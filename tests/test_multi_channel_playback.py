"""5.1 and 7.1 streams from an aiosendspin server to the audio device of a player."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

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
_BIT_DEPTH = 16


class _RecordingOutputStream:
    """A PortAudio output stream that records what the player writes, in real time."""

    written: bytearray
    channels: int

    def __init__(self, *, samplerate: int, channels: int, blocksize: int, callback, **_) -> None:
        assert samplerate == _SAMPLE_RATE
        type(self).written = bytearray()
        type(self).channels = channels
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
            block = bytearray(self._blocksize * self.channels * _BIT_DEPTH // 8)
            now = time.monotonic()
            self._callback(
                memoryview(block),
                self._blocksize,
                SimpleNamespace(currentTime=now, outputBufferDacTime=now + self.latency),
                sounddevice.CallbackFlags(),
            )
            self.written.extend(block)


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


@pytest.mark.parametrize(
    ("codec", "channels", "host_api", "expected"),
    [
        (AudioCodec.PCM, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 8, "ALSA", [1, 2, 5, 6, 3, 4, 7, 8]),
        (AudioCodec.PCM, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
        (AudioCodec.FLAC, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
    ],
)
async def test_every_channel_plays_on_its_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    codec: AudioCodec,
    channels: int,
    host_api: str,
    expected: list[int],
) -> None:
    monkeypatch.setattr(sounddevice, "RawOutputStream", _RecordingOutputStream)
    monkeypatch.setattr(sounddevice, "check_output_settings", lambda **_: None)
    monkeypatch.setattr(sounddevice, "query_devices", lambda *_: {"hostapi": 0})
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda *_: {"name": host_api})
    _RecordingOutputStream.written = bytearray()
    audio_format = AudioFormat(_SAMPLE_RATE, _BIT_DEPTH, channels)
    # Channel n carries the value n * 1000 throughout.
    half_second = np.tile(np.arange(1, channels + 1, dtype="<i2") * 1_000, (24_000, 1)).tobytes()

    async with _connected_player(tmp_path, channels) as server, asyncio.timeout(10):
        while not server.connected_clients:
            await asyncio.sleep(0.01)
        [peer] = server.connected_clients
        while (player := peer.role("player@v1")) is None:
            await asyncio.sleep(0.01)
        assert player.set_preferred_format(audio_format, codec)
        stream = peer.group.start_stream()
        for _ in range(4):
            stream.prepare_audio(half_second, audio_format)
            await stream.commit_audio()
        while not any(_RecordingOutputStream.written):
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)
        written = bytes(_RecordingOutputStream.written)
        stream.stop()

    assert _RecordingOutputStream.channels == channels
    frames = np.frombuffer(written, dtype="<i2").reshape(-1, channels)
    # Before the scheduled start the player writes silence.
    played = frames[frames.any(axis=1)]
    assert np.unique(played, axis=0).tolist() == [[value * 1_000 for value in expected]]
