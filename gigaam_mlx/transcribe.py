"""CLI and API for transcribing audio/video files with GigaAM MLX."""

import argparse
import json
import os
import time
from contextlib import closing
from typing import Optional, Sequence, Union
import warnings

import mlx.core as mx
import numpy as np

from .audio import SAMPLE_RATE, WIN_LENGTH, compute_mel, iter_audio_chunks
from .language import LanguageEmbedding, LanguageSpec
from .model import GigaAMMLX
from .timestamps import compute_frame_shift, frames_to_words
from .vad import GigaAMVADMLX, iter_vad_audio_chunks
from .zapformer import GigaAMMultilingualV2MLX, GigaAMv4MLX

MODEL_CHOICES = [
    "ctc",
    "rnnt",
    "v4_ctc",
    "v4_rnnt",
    "v3_ctc",
    "v3_rnnt",
    "v4_e2e_ctc",
    "v4_e2e_rnnt",
    "v3_e2e_ctc",
    "v3_e2e_rnnt",
    "multilingual",
    "multilingual_rnnt",
    "multilingual_v2",
    "multilingual_v2_rnnt",
    "v2_multilingual_rnnt",
]

MEL_BUCKET_FRAMES = 256
_MAX_CACHE_BYTES = 3 * 1024**3


def format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(
                f"{format_srt_time(seg['start'])} --> "
                f"{format_srt_time(seg['end'])}\n"
            )
            f.write(f"{seg['text'].strip()}\n\n")


def write_json(segments: list[dict], path: str) -> None:
    payload = {
        "text": " ".join(s["text"].strip() for s in segments if s["text"].strip()),
        "segments": segments,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _resolve_vad_instance(
    vad: Union[bool, GigaAMVADMLX],
    vad_model: Optional[str],
    repo_id: Optional[str],
) -> Optional[GigaAMVADMLX]:
    if isinstance(vad, GigaAMVADMLX):
        return vad
    if not vad and vad_model is None:
        return None
    from . import load_vad_model

    # Keep VAD in float32 regardless of ASR compute dtype to avoid threshold drift.
    if vad_model is not None:
        return load_vad_model(repo_id=vad_model)
    if (
        repo_id is not None
        and os.path.isdir(repo_id)
        and os.path.exists(os.path.join(repo_id, "weights_vad.safetensors"))
    ):
        return load_vad_model(repo_id=repo_id)
    return load_vad_model(repo_id=None)


def _build_segment(
    chunk: dict,
    tokens: Sequence[int],
    frames: Sequence[int],
    seq_len: int,
    tokenizer,
    word_timestamps: bool,
) -> Optional[dict]:
    text = tokenizer.decode(list(tokens))
    if not text.strip():
        return None
    seg: dict = {
        "start": chunk["start_sec"],
        "end": chunk["end_sec"],
        "text": text,
    }
    if word_timestamps:
        chunk_samples = chunk["end_sample"] - chunk["start_sample"]
        frame_shift = compute_frame_shift(chunk_samples, seq_len)
        raw_words = frames_to_words(tokenizer, tokens, frames, frame_shift)
        seg_start = chunk["start_sec"]
        seg_end = chunk["end_sec"]
        words = []
        for w in raw_words:
            w_start = max(seg_start, min(round(w["start"] + seg_start, 3), seg_end))
            w_end = max(w_start, min(round(w["end"] + seg_start, 3), seg_end))
            words.append({"text": w["text"], "start": w_start, "end": w_end})
        seg["words"] = words
    return seg


def _transcribe_batch(
    prepared: list[tuple[dict, np.ndarray]],
    model,
    tokenizer,
    word_timestamps: bool,
    encode_kwargs: dict,
) -> list[dict]:
    """Infer a bounded batch and return segments in recording order."""
    prepared = sorted(prepared, key=lambda item: item[1].shape[0], reverse=True)
    if len(prepared) == 1:
        _, mel = prepared[0]
        encoded, seq_len = model.encode(mx.array(mel[np.newaxis]), **encode_kwargs)
        mx.eval(encoded)
        seq_lens = [int(seq_len)]
        decoded = [model.decode_with_timestamps(encoded, seq_lens[0])]
    else:
        mel_lens = [m.shape[0] for _, m in prepared]
        max_t = max(mel_lens)
        pad_t = ((max_t + MEL_BUCKET_FRAMES - 1) // MEL_BUCKET_FRAMES) * MEL_BUCKET_FRAMES
        n_mels = prepared[0][1].shape[1]
        batch_np = np.zeros((len(prepared), pad_t, n_mels), dtype=np.float32)
        for j, (_, mel) in enumerate(prepared):
            batch_np[j, : mel.shape[0], :] = mel
        encoded, out_lens = model.encode(
            mx.array(batch_np),
            lengths=mx.array(mel_lens, dtype=mx.int32),
            **encode_kwargs,
        )
        mx.eval(encoded, out_lens)
        seq_lens = [int(v) for v in out_lens.tolist()]
        decoded = model.decode_batch(encoded, seq_lens)

    segments = []
    for (chunk, _), (tokens, frames), seq_len in zip(prepared, decoded, seq_lens):
        seg = _build_segment(chunk, tokens, frames, seq_len, tokenizer, word_timestamps)
        if seg is not None:
            segments.append(seg)
    segments.sort(key=lambda seg: seg["start"])
    return segments


def transcribe_file(
    audio_path: str,
    model: Optional[Union[GigaAMMLX, GigaAMv4MLX, GigaAMMultilingualV2MLX]] = None,
    tokenizer=None,
    model_type: str = "ctc",
    repo_id: Optional[str] = None,
    dtype: Optional[Union[str, mx.Dtype]] = None,
    verbose: bool = True,
    batch_size: int = 4,
    word_timestamps: bool = False,
    vad: Union[bool, GigaAMVADMLX] = False,
    vad_model: Optional[str] = None,
    vad_batch_size: int = 32,
    max_chunk_sec: float = 20.0,
    language: Optional[LanguageSpec] = None,
) -> list[dict]:
    """
    Transcribe a file without loading its entire waveform into RAM.

    Audio/mel buffering is bounded by chunk duration and batch sizes. VAD uses
    temporary disk storage for PCM to preserve global segmentation; its frame
    probabilities and the returned transcript still scale with recording length.

    Args:
        audio_path: Path to audio/video file
        model: Pre-loaded model (loads from HF if None)
        tokenizer: Pre-loaded tokenizer
        model_type: Model variant or alias ("ctc", "rnnt", "multilingual", ...)
        repo_id: HuggingFace repo ID or local path (auto-selected if None)
        dtype: Optional runtime compute dtype ("float32" or "float16")
        verbose: Print progress
        batch_size: Chunks processed per encoder/decoder batch (>= 1)
        word_timestamps: Include word-level timestamps in each segment dict
        vad: Use Conformer VAD segmentation (bool or preloaded GigaAMVADMLX)
        vad_model: Optional path or HF repo ID for VAD weights
        vad_batch_size: Number of 10s windows per VAD batch
        max_chunk_sec: Max chunk duration when using silence split_audio
        language: Optional language tag/mixture for Multilingual-v2 ("auto", "ru", "en", ...)

    Returns:
        List of segments with 'start', 'end', 'text' (and optional 'words') keys
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if vad_batch_size < 1:
        raise ValueError(f"vad_batch_size must be >= 1, got {vad_batch_size}")
    if not np.isfinite(max_chunk_sec) or max_chunk_sec * SAMPLE_RATE < 1:
        raise ValueError("max_chunk_sec must be finite and at least one sample")

    if language is not None:
        if model is None:
            from . import _resolve_model_spec

            _, resolved_version, _ = _resolve_model_spec(model_type)
            if resolved_version == "multilingual_v2" or repo_id is not None:
                LanguageEmbedding(default_tag=language)
        elif getattr(model, "language_embedding", None) is not None:
            LanguageEmbedding(default_tag=language)

    def log(msg):
        if verbose:
            print(msg, flush=True)

    # Resolve VAD before loading ASR weights so missing VAD fails fast.
    vad_inst = _resolve_vad_instance(vad, vad_model, repo_id)

    preloaded_model = model is not None
    if model is None or tokenizer is None:
        from . import load_model
        model, tokenizer = load_model(
            model_type=model_type, repo_id=repo_id, dtype=dtype, language=language
        )

    has_lang = getattr(model, "language_embedding", None) is not None
    if language is not None and not has_lang and preloaded_model:
        warnings.warn(
            f"language='{language}' is only supported for multilingual_v2 models; ignoring.",
            stacklevel=2,
        )
    if has_lang and language is not None:
        # Validate language tag fail-fast before loading audio (also covers custom loaded model).
        LanguageEmbedding(default_tag=language)
        model.encode_language(language, 1)  # type: ignore[union-attr]
    encode_kwargs = {"language": language} if (has_lang and language is not None) else {}

    if vad_inst is not None:
        log(f"Decoding audio to temporary disk storage for VAD: {os.path.basename(audio_path)}")
        chunks = iter_vad_audio_chunks(audio_path, vad_inst, vad_batch_size=vad_batch_size)
    else:
        log(f"Streaming audio: {os.path.basename(audio_path)} (chunks <= {max_chunk_sec:g}s)")
        chunks = iter_audio_chunks(audio_path, max_chunk_sec=max_chunk_sec)

    t0 = time.time()
    segments: list[dict] = []
    prepared: list[tuple[dict, np.ndarray]] = []
    processed = 0

    def finish_batch() -> None:
        nonlocal processed
        batch_segments = _transcribe_batch(
            prepared, model, tokenizer, word_timestamps, encode_kwargs
        )
        processed += len(prepared)
        prepared.clear()
        segments.extend(batch_segments)
        for seg in batch_segments:
            log(
                f"  [{format_srt_time(seg['start'])} -> "
                f"{format_srt_time(seg['end'])}] {seg['text']}"
            )
        if mx.get_cache_memory() > _MAX_CACHE_BYTES:
            mx.clear_cache()

    with closing(chunks):
        for i, (chunk_audio, chunk) in enumerate(chunks, 1):
            if len(chunk_audio) >= WIN_LENGTH and float(np.max(np.abs(chunk_audio))) >= 1e-4:
                mel = compute_mel(chunk_audio)
                if mel.shape[0] > 0:
                    prepared.append((chunk, mel))
                del mel
            del chunk_audio
            if len(prepared) == batch_size:
                finish_batch()
            if i % max(batch_size * 4, 16) == 0:
                log(f"  ... {processed} chunks transcribed, {chunk['end_sec']:.1f}s scanned")
        if prepared:
            finish_batch()

    elapsed = time.time() - t0
    log(f"Transcribed in {elapsed:.1f}s ({len(segments)} segments)")
    return segments


def _expected_outputs(
    output_dir: str, base_name: str, fmt: str, word_timestamps: bool = False
) -> list[str]:
    paths = []
    if fmt in ("srt", "both", "all"):
        paths.append(os.path.join(output_dir, f"{base_name}.srt"))
    if fmt in ("txt", "both", "all"):
        paths.append(os.path.join(output_dir, f"{base_name}.txt"))
    if fmt in ("json", "all") or word_timestamps:
        paths.append(os.path.join(output_dir, f"{base_name}.json"))
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio/video with GigaAM MLX"
    )
    parser.add_argument("input", nargs="+", help="Path(s) to audio or video file(s)")
    parser.add_argument(
        "--model-type",
        default="ctc",
        choices=MODEL_CHOICES,
        help="Model variant (default: ctc -> GigaAM-v4 e2e CTC)",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--model", default=None, help="HF repo ID or local model path")
    parser.add_argument(
        "--format",
        choices=["srt", "txt", "both", "json", "all"],
        default="both",
        help="Output file format (default: both -> .srt and .txt; .json is also written with --word-timestamps)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16"],
        default=None,
        help="Runtime compute dtype (default: float32)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Chunks processed per batch (default: 4)",
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Use MLX Conformer VAD for speech segmentation",
    )
    parser.add_argument(
        "--vad-model",
        default=None,
        help="Path or HF repo ID for VAD weights",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language tag or mixture for Multilingual-v2 (e.g. auto, ru, ru-en, '{\"ru\":0.7,\"en\":0.3}')",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Include word-level timestamps and write .json output",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose output transcript already exists",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")

    if args.language is not None:
        try:
            LanguageEmbedding(default_tag=args.language)
        except ValueError as exc:
            parser.error(f"invalid --language: {exc}")

    jobs = []
    for raw_path in args.input:
        input_path = os.path.abspath(raw_path)
        if not os.path.exists(input_path):
            print(f"Error: {input_path} not found")
            continue
        output_dir = args.output_dir or os.path.dirname(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        if args.skip_existing:
            expected = _expected_outputs(
                output_dir, base_name, args.format, word_timestamps=args.word_timestamps
            )
            if expected and all(os.path.exists(p) for p in expected):
                if not args.quiet:
                    print(f"Skipping (exists): {os.path.basename(input_path)}")
                continue
        jobs.append((input_path, output_dir, base_name))

    if not jobs:
        if not args.quiet:
            print("Nothing to transcribe.")
        return

    vad_inst = _resolve_vad_instance(args.vad, args.vad_model, args.model)

    from . import load_model
    model, tokenizer = load_model(
        model_type=args.model_type, repo_id=args.model, dtype=args.dtype, language=args.language
    )
    effective_language = args.language if getattr(model, "language_embedding", None) is not None else None

    total_jobs = len(jobs)
    for idx, (input_path, output_dir, base_name) in enumerate(jobs, 1):
        if total_jobs > 1 and not args.quiet:
            print(f"=== [{idx}/{total_jobs}] {os.path.basename(input_path)} ===", flush=True)

        segments = transcribe_file(
            input_path,
            model=model,
            tokenizer=tokenizer,
            model_type=args.model_type,
            repo_id=args.model,
            dtype=args.dtype,
            verbose=not args.quiet,
            batch_size=args.batch_size,
            word_timestamps=args.word_timestamps,
            vad=vad_inst if vad_inst is not None else False,
            vad_model=None if vad_inst is not None else args.vad_model,
            language=effective_language,
        )

        if not segments:
            if not args.quiet:
                print(f"No speech detected: {os.path.basename(input_path)}")
            continue

        os.makedirs(output_dir, exist_ok=True)
        if args.format in ("srt", "both", "all"):
            srt_path = os.path.join(output_dir, f"{base_name}.srt")
            write_srt(segments, srt_path)
            if not args.quiet:
                print(f"Saved: {srt_path}")

        if args.format in ("txt", "both", "all"):
            txt_path = os.path.join(output_dir, f"{base_name}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(s["text"].strip() for s in segments))
            if not args.quiet:
                print(f"Saved: {txt_path}")

        if args.format in ("json", "all") or args.word_timestamps:
            json_path = os.path.join(output_dir, f"{base_name}.json")
            write_json(segments, json_path)
            if not args.quiet:
                print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
