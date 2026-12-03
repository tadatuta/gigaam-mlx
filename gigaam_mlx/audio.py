"""Audio loading, silence chunking, and mel spectrogram computation (pure NumPy + ffmpeg)."""

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 320
HOP_LENGTH = 160
WIN_LENGTH = 320

_MEL_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    win_length: int = WIN_LENGTH,
    n_mels: int = N_MELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and cache periodic Hann window + HTK mel basis matching librosa/torchaudio."""
    key = (sr, n_fft, win_length, n_mels)
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached

    window = (
        0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float64) / win_length)
    ).astype(np.float32)

    m_min = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
    m_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mels = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / f_diff[:-1, None]
    upper = ramps[2:] / f_diff[1:, None]
    mel_basis = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)

    cached = (window, mel_basis)
    _MEL_CACHE[key] = cached
    return cached


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Load audio from any file (video, audio) via ffmpeg.

    Returns 16kHz mono float32 numpy array normalized to [-1, 1].
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg not found. Install it: brew install ffmpeg (macOS) "
            "or apt install ffmpeg (Linux)"
        )

    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0",
        "-i", path,
        "-vn", "-sn", "-dn",
        "-f", "s16le", "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(sr), "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed to load audio: {e.stderr[:200]}") from e

    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def compute_mel(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Compute log-mel spectrogram matching GigaAM's FeatureExtractor.

    Returns (T, 64) float32 array.
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if len(audio) < WIN_LENGTH:
        return np.zeros((0, N_MELS), dtype=np.float32)

    window, mel_basis = _get_mel_filterbank(sr=sr)
    frames = np.lib.stride_tricks.sliding_window_view(audio, WIN_LENGTH)[::HOP_LENGTH]
    spec = np.fft.rfft(frames * window, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = power @ mel_basis.T
    return np.log(np.clip(mel, 1e-9, 1e9)).astype(np.float32)


def split_audio(
    audio: np.ndarray, max_chunk_sec: float = 20.0, sr: int = SAMPLE_RATE
) -> list[dict]:
    """Split audio at silence points into chunks <= max_chunk_sec."""
    chunk_samples = int(max_chunk_sec * sr)
    min_silence = int(0.3 * sr)
    total = len(audio)
    chunks = []
    start = 0

    while start < total:
        end = min(start + chunk_samples, total)
        if end < total:
            search_start = max(start + chunk_samples // 2, start)
            window = np.abs(audio[search_start:end])
            if len(window) > min_silence:
                csum = np.empty(len(window) + 1, dtype=np.float64)
                csum[0] = 0.0
                np.cumsum(window, out=csum[1:])
                energy = csum[min_silence:] - csum[:-min_silence]
                best = int(np.argmin(energy))
                end = search_start + best + min_silence // 2

        chunks.append({
            "start_sample": start,
            "end_sample": end,
            "start_sec": start / sr,
            "end_sec": end / sr,
        })
        start = end

    return chunks


@contextmanager
def _open_audio_stream(path: str, sr: int = SAMPLE_RATE) -> Iterator[BinaryIO]:
    """Decode PCM incrementally; close/terminate ffmpeg on errors or early exit."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Install it: brew install ffmpeg (macOS)")
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "0",
        "-i", path, "-vn", "-sn", "-dn", "-f", "s16le", "-ac", "1",
        "-acodec", "pcm_s16le", "-ar", str(sr), "-",
    ]
    # stderr must not fill a pipe while stdout is being consumed.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        try:
            yield process.stdout
            if process.wait() != 0:
                errors.seek(0)
                message = errors.read(2000).decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg failed to load audio: {message}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def iter_audio_chunks(
    path: str, max_chunk_sec: float = 20.0, sr: int = SAMPLE_RATE
) -> Iterator[tuple[np.ndarray, dict]]:
    """Read at most one silence-split chunk plus a lookahead sample at a time."""
    if not np.isfinite(max_chunk_sec) or max_chunk_sec <= 0 or sr <= 0:
        raise ValueError("Chunk duration and sample rate must be positive")
    chunk_samples = int(max_chunk_sec * sr)
    if chunk_samples < 1:
        raise ValueError("Chunk duration must be at least one sample")
    with _open_audio_stream(path, sr) as stream:
        pending = bytearray()
        offset = 0
        eof = False
        capacity = (chunk_samples + 1) * 2
        while True:
            while not eof and len(pending) < capacity:
                data = stream.read(capacity - len(pending))
                if data:
                    pending.extend(data)
                else:
                    eof = True
            if not pending:
                break
            if len(pending) % 2:
                raise RuntimeError("ffmpeg returned an incomplete PCM sample")
            audio = np.frombuffer(pending, dtype="<i2").astype(np.float32) / 32768.0
            count = split_audio(audio, max_chunk_sec=max_chunk_sec, sr=sr)[0]["end_sample"]
            chunk = {
                "start_sample": offset,
                "end_sample": offset + count,
                "start_sec": offset / sr,
                "end_sec": (offset + count) / sr,
            }
            del pending[:count * 2]
            yield audio[:count], chunk
            offset += count


class _PCMFile:
    """Seekable disk-backed mono int16 audio; only requested slices become arrays."""

    def __init__(self, file: BinaryIO):
        self.file = file
        size = file.seek(0, 2)
        if size % 2:
            raise RuntimeError("ffmpeg returned an incomplete PCM sample")
        self.total_samples = size // 2

    def read(self, start: int, count: int) -> np.ndarray:
        self.file.seek(start * 2)
        data = self.file.read(count * 2)
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


@contextmanager
def _decoded_audio_file(path: str) -> Iterator[_PCMFile]:
    """Spool PCM to temporary disk storage for VAD's global segmentation pass."""
    with tempfile.TemporaryFile() as file:
        with _open_audio_stream(path) as stream:
            shutil.copyfileobj(stream, file, length=1024 * 1024)
        yield _PCMFile(file)
