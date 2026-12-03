"""File streaming regression tests; no downloaded model weights are required."""

import contextlib
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import mlx.core as mx
import numpy as np

from gigaam_mlx.audio import (
    SAMPLE_RATE, _decoded_audio_file, iter_audio_chunks, load_audio, split_audio,
)
from gigaam_mlx.vad import GigaAMVADMLX, iter_vad_audio_chunks, segment_audio_vad

cli = importlib.import_module("gigaam_mlx.transcribe")


class Tokenizer:
    def decode(self, tokens):
        return "слово"

    def id_to_str(self, token):
        return "слово"


class Model:
    def encode(self, mel, lengths=None, **kwargs):
        if lengths is None:
            return mel, mel.shape[1]
        return mel, lengths

    def decode_with_timestamps(self, encoded, length):
        return [1], [2]

    def decode_batch(self, encoded, lengths):
        return [([1], [2]) for _ in lengths]


class WindowVAD(GigaAMVADMLX):
    """Exercise real feature extraction/window batching with cheap fixed logits."""
    def __init__(self):
        # Avoid allocating model weights; the base reader only needs this grid.
        super(GigaAMVADMLX, self).__init__()
        self.window_sec = 10.0
        self.subsampling_factor = 4
        self.step_sec = 0.04

    def __call__(self, features, lengths=None):
        # Silence has log energy near -16; nonzero audio is classified as speech.
        return features[:, ::4, :].mean(axis=-1) + 12.0


class TestFileStreaming(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "audio.wav"

    def write_audio(self, samples):
        with wave.open(str(self.path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(SAMPLE_RATE)
            file.writeframes(np.asarray(samples, dtype="<i2").tobytes())

    def test_samples_and_silence_boundaries_match_full_load(self):
        for count in (0, 1, 319999, 320000, 320001, 710123):
            with self.subTest(samples=count):
                samples = np.random.default_rng(42).integers(-3000, 3000, count, dtype=np.int16)
                samples[200000:208000] = 0
                self.write_audio(samples)
                audio = load_audio(str(self.path))
                chunks = list(iter_audio_chunks(str(self.path)))
                self.assertEqual([meta for _, meta in chunks], split_audio(audio))
                actual = np.concatenate([a for a, _ in chunks]) if chunks else np.empty(0)
                np.testing.assert_array_equal(actual, audio)
                self.assertTrue(all(len(a) <= 320000 for a, _ in chunks))

    def test_validation_and_decoder_failure(self):
        for duration in (0, -1, float("nan"), float("inf"), 0.000001):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                list(iter_audio_chunks("missing", max_chunk_sec=duration))
        self.path.write_bytes(b"not audio")
        for iterator in (
            iter_audio_chunks(str(self.path)),
            iter_vad_audio_chunks(str(self.path), WindowVAD()),
        ):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
                list(iterator)

    def test_cli_does_not_publish_partial_transcript_on_decode_failure(self):
        self.write_audio(np.ones(100, dtype=np.int16))
        output = Path(self.tmp.name) / "failed-output"
        def failing_source(*args, **kwargs):
            yield np.ones(16000, dtype=np.float32), {
                "start_sample": 0, "end_sample": 16000,
                "start_sec": 0.0, "end_sec": 1.0,
            }
            raise RuntimeError("ffmpeg failed after PCM output")
        argv = ["gigaam-mlx", str(self.path), "--output-dir", str(output), "--batch-size", "1", "--format", "all", "--quiet"]
        with patch("sys.argv", argv), patch("gigaam_mlx.load_model", return_value=(Model(), Tokenizer())), patch("gigaam_mlx.transcribe.iter_audio_chunks", side_effect=failing_source):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
                cli.main()
        self.assertFalse(output.exists())

    def test_invalid_options_fail_before_loading_models(self):
        with patch("gigaam_mlx.load_model", side_effect=AssertionError("must not load")):
            for kwargs in ({"batch_size": 0}, {"vad_batch_size": 0}, {"max_chunk_sec": 0}, {"max_chunk_sec": float("nan")}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    cli.transcribe_file("unused", **kwargs)

    def test_short_pcm_reads_and_incomplete_sample(self):
        # Pipes may return less than requested, including odd byte counts.
        pcm = np.arange(99, dtype="<i2").tobytes()
        class Reader:
            def __init__(self, data):
                self.data = data
            def read(self, count):
                part, self.data = self.data[:min(count, 7)], self.data[min(count, 7):]
                return part
        for data, invalid in ((pcm, False), (pcm + b"x", True)):
            with patch("gigaam_mlx.audio._open_audio_stream", return_value=contextlib.nullcontext(Reader(data))):
                if invalid:
                    with self.assertRaisesRegex(RuntimeError, "incomplete PCM"):
                        list(iter_audio_chunks("unused", max_chunk_sec=0.001))
                else:
                    result = list(iter_audio_chunks("unused", max_chunk_sec=0.001))
                    np.testing.assert_array_equal(
                        np.concatenate([a for a, _ in result]),
                        np.arange(99, dtype=np.float32) / 32768.0,
                    )

    def test_decoder_terminated_when_closed_or_asr_fails(self):
        self.write_audio(np.ones(700000, dtype=np.int16) * 1000)
        processes = []
        popen = subprocess.Popen
        def track(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            return process
        with patch("gigaam_mlx.audio.subprocess.Popen", side_effect=track):
            stream = iter_audio_chunks(str(self.path))
            next(stream)
            stream.close()
            model = Model()
            with patch.object(model, "encode", side_effect=RuntimeError("ASR failed")):
                with self.assertRaisesRegex(RuntimeError, "ASR failed"):
                    cli.transcribe_file(str(self.path), model, Tokenizer(), batch_size=1, verbose=False)
        for process in processes:
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdout.closed)

    def test_decoding_is_lazy_and_read_sizes_are_bounded(self):
        reads = []
        class Reader:
            def read(self, count):
                reads.append(count)
                return np.ones(count // 2, dtype="<i2").tobytes()
        with patch("gigaam_mlx.audio._open_audio_stream", return_value=contextlib.nullcontext(Reader())):
            stream = iter_audio_chunks("unused")
            self.assertEqual(reads, [])
            for _ in range(50):
                next(stream)
            stream.close()
        self.assertLessEqual(max(reads), (320000 + 1) * 2)
        self.assertEqual(len(reads), 50)

    def test_single_and_batched_results_word_offsets_and_cli_outputs(self):
        samples = np.random.default_rng(8).integers(-3000, 3000, 16000 * 65, dtype=np.int16)
        samples[10 * 16000:11 * 16000] = 0
        self.write_audio(samples)
        reference = split_audio(load_audio(str(self.path)))
        results = []
        for size in (1, 4):
            results.append(cli.transcribe_file(
                str(self.path), Model(), Tokenizer(), batch_size=size,
                word_timestamps=True, verbose=False,
            ))
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(results[0]), len(reference))
        for segment, chunk in zip(results[0], reference):
            self.assertEqual(segment["start"], chunk["start_sec"])
            self.assertEqual(segment["end"], chunk["end_sec"])
            self.assertGreater(segment["words"][0]["start"], segment["start"])
            self.assertLessEqual(segment["words"][0]["end"], segment["end"])
        output = Path(self.tmp.name) / "output"
        argv = ["gigaam-mlx", str(self.path), "--output-dir", str(output), "--format", "all", "--word-timestamps", "--quiet"]
        with patch("sys.argv", argv), patch("gigaam_mlx.load_model", return_value=(Model(), Tokenizer())):
            cli.main()
        payload = json.loads((output / "audio.json").read_text())
        self.assertEqual(payload["segments"], results[0])
        self.assertEqual(len((output / "audio.srt").read_text().strip().split("\n\n")), len(reference))
        self.assertEqual((output / "audio.txt").read_text(), "\n".join(s["text"] for s in results[0]))

    def test_asr_starts_before_reading_more_than_one_batch(self):
        model = Model()
        produced = 0
        consumed = 0
        closed = False
        def source(*args, **kwargs):
            nonlocal produced, closed
            try:
                for i in range(19):
                    self.assertLess(produced - consumed, 4)
                    produced += 1
                    yield np.ones(16000, dtype=np.float32), {
                        "start_sample": i * 16000, "end_sample": (i + 1) * 16000,
                        "start_sec": float(i), "end_sec": float(i + 1),
                    }
            finally:
                closed = True
        original = model.encode
        def encode(mel, **kwargs):
            nonlocal consumed
            consumed += mel.shape[0]
            return original(mel, **kwargs)
        with patch("gigaam_mlx.transcribe.iter_audio_chunks", side_effect=source), patch.object(model, "encode", side_effect=encode):
            segments = cli.transcribe_file("unused", model, Tokenizer(), verbose=False)
        self.assertEqual(len(segments), 19)
        self.assertEqual(consumed, 19)
        self.assertTrue(closed)

    def test_empty_and_silent_files(self):
        for count in (0, 100, 500000):
            self.write_audio(np.zeros(count, dtype=np.int16))
            for vad in (False, WindowVAD()):
                self.assertEqual(cli.transcribe_file(
                    str(self.path), Model(), Tokenizer(), vad=vad, verbose=False,
                ), [])

    def test_vad_disk_windows_probabilities_and_boundaries_match_memory(self):
        model = WindowVAD()
        # Include speech across 10s windows, a pause and an incomplete final window.
        samples = np.random.default_rng(3).integers(-8000, 8000, 16000 * 65 + 123, dtype=np.int16)
        samples[16000 * 18:16000 * 20] = 0
        self.write_audio(samples)
        audio = load_audio(str(self.path))
        reference = segment_audio_vad(audio, model, vad_batch_size=2)
        self.assertGreater(len(reference), 1)
        with _decoded_audio_file(str(self.path)) as pcm:
            reads = []
            def read(start, count):
                reads.append((start, count))
                return pcm.read(start, count)
            actual = model._speech_probs_from_reader(read, pcm.total_samples, 2)
            np.testing.assert_array_equal(actual, model.speech_probs(audio, batch_size=2))
            self.assertLessEqual(max(count for _, count in reads), 20 * 16000 + 160)
            # The mel grid needs 160 samples of overlap across complete batches.
            self.assertEqual(reads[1][0], 20 * 16000)
            self.assertEqual(reads[0][1], 20 * 16000 + 160)
        self.assertTrue(pcm.file.closed)
        chunks = list(iter_vad_audio_chunks(str(self.path), model, vad_batch_size=2))
        self.assertEqual([chunk for _, chunk in chunks], reference)
        for waveform, chunk in chunks:
            np.testing.assert_array_equal(waveform, audio[chunk["start_sample"]:chunk["end_sample"]])
        results = [cli.transcribe_file(
            str(self.path), Model(), Tokenizer(), vad=model, vad_batch_size=2,
            batch_size=size, word_timestamps=True, verbose=False,
        ) for size in (1, 4)]
        self.assertEqual(results[0], results[1])
        self.assertEqual([s["start"] for s in results[0]], [s["start_sec"] for s in reference])

    def test_vad_temporary_file_closes_after_asr_failure(self):
        self.write_audio(np.random.default_rng(5).integers(-8000, 8000, 16000 * 35, dtype=np.int16))
        files = []
        original = _decoded_audio_file
        @contextlib.contextmanager
        def track(path):
            with original(path) as pcm:
                files.append(pcm.file)
                yield pcm
        model = Model()
        with patch("gigaam_mlx.vad._decoded_audio_file", side_effect=track), patch.object(model, "encode", side_effect=RuntimeError("ASR failed")):
            with self.assertRaisesRegex(RuntimeError, "ASR failed"):
                cli.transcribe_file(str(self.path), model, Tokenizer(), vad=WindowVAD(), batch_size=1, verbose=False)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].closed)


if __name__ == "__main__":
    unittest.main()
