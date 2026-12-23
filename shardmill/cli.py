# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Command-line interface for shardmill."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .adapters import export_axolotl_dataset
from .curation import CurationConfig, curate_corpus
from .decontam import DecontamConfig, decontaminate_documents
from .dedup import DedupConfig, deduplicate_documents
from .flux_shards import ShardReader, write_flux_shards
from .packing import pack_sequences, simple_tokenize
from .readers import iter_documents
from .streaming import StreamingConfig, stream_file_to_shards
from .tokenizer import load_tokenizer
from .training import compute_grad_accum, simulate_training_loop

_PACK_STRATEGIES = (
    "best_fit_decreasing",
    "bfd",
    "optimized_best_fit_decreasing",
    "obfd",
    "first_fit_decreasing",
    "ffd",
    "greedy_fit",
    "greedy",
    "best_fit_online",
    "bf",
    "worst_fit",
    "wf",
    "spfhp",
)


def _load_texts(path: Path) -> list[str]:
    return [rec.text for rec in iter_documents(path)]


def _tokenize_texts(texts: list[str], tokenizer_spec: str | None) -> list[list[int]]:
    if not tokenizer_spec or tokenizer_spec == "simple":
        return [simple_tokenize(t) for t in texts]
    tok = load_tokenizer(tokenizer_spec)
    return [tok.encode(t, add_eos=True) for t in texts]


def _cmd_curate(args: argparse.Namespace) -> int:
    texts = _load_texts(Path(args.input))
    langs = [x.strip() for x in args.lang.split(",") if x.strip()] if args.lang else None
    if args.preset != "default" or langs is not None:
        cfg = CurationConfig.from_preset(
            args.preset,
            allowed_languages=langs,
            scrub_hygiene=args.scrub_hygiene,
        )
    else:
        cfg = CurationConfig(min_chars=args.min_chars, scrub_hygiene=args.scrub_hygiene)
    report = curate_corpus(texts, config=cfg)
    if args.output:
        out = Path(args.output)
        out.write_text(
            "\n".join(
                json.dumps({"doc_id": r.doc_id, "tier": r.tier, "text": r.text})
                for r in report.records
                if r.kept
            )
            + ("\n" if report.kept else ""),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "total": report.total,
                "kept": report.kept,
                "dropped": report.dropped,
                "high_signal": report.high_signal,
                "standard": report.standard,
                "keep_rate": round(report.keep_rate, 4),
                "drop_reasons": report.drop_reasons,
                "redactions": report.redactions,
            },
            indent=2,
        )
    )
    return 0


def _cmd_dedup(args: argparse.Namespace) -> int:
    texts = _load_texts(Path(args.input))
    cfg = DedupConfig(
        ngram_size=args.ngram_size,
        num_perm=args.num_perm,
        jaccard_threshold=args.threshold,
    )
    report = deduplicate_documents(texts, config=cfg)
    if args.output:
        Path(args.output).write_text(
            "\n".join(json.dumps({"text": texts[i]}) for i in report.kept_indices)
            + ("\n" if report.kept_indices else ""),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "total": report.total,
                "kept": report.kept,
                "exact_duplicates": report.exact_duplicates,
                "near_duplicates": report.near_duplicates,
                "duplicate_rate": round(report.duplicate_rate, 4),
            },
            indent=2,
        )
    )
    return 0


def _cmd_decontam(args: argparse.Namespace) -> int:
    train_texts = _load_texts(Path(args.input))
    eval_texts = _load_texts(Path(args.eval_input))
    report = decontaminate_documents(
        train_texts,
        eval_texts,
        DecontamConfig(ngram_size=args.ngram_size),
    )
    if args.output:
        Path(args.output).write_text(
            "\n".join(json.dumps({"text": train_texts[i]}) for i in report.clean_indices)
            + ("\n" if report.clean_indices else ""),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "total": report.total,
                "clean": report.clean,
                "contaminated": report.contaminated,
                "contamination_rate": round(report.contamination_rate, 4),
            },
            indent=2,
        )
    )
    return 0


def _cmd_tokenize(args: argparse.Namespace) -> int:
    tok = load_tokenizer(args.tokenizer)
    ids = tok.encode(args.text, add_eos=args.add_eos)
    print(json.dumps({"ids": ids, "vocab_size": tok.vocab_size}))
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    texts = _load_texts(Path(args.input))
    seqs = _tokenize_texts(texts, args.tokenizer)
    res = pack_sequences(
        seqs,
        seq_len=args.seq_len,
        strategy=args.strategy,
        boundary_mode=args.boundary_mode,
        workers=args.workers,
    )
    assert res.stats is not None
    print(json.dumps(res.stats.__dict__, indent=2))
    return 0


def _cmd_write_shards(args: argparse.Namespace) -> int:
    texts = _load_texts(Path(args.input))
    seqs = _tokenize_texts(texts, args.tokenizer)
    res = pack_sequences(
        seqs,
        seq_len=args.seq_len,
        strategy=args.strategy,
        workers=args.workers,
    )
    key = args.hmac_key.encode("utf-8") if args.hmac_key else None
    manifest = write_flux_shards(
        res.blocks,
        args.output_dir,
        blocks_per_shard=args.blocks_per_shard,
        compress=not args.no_compress,
        hmac_key=key,
    )
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    key = args.hmac_key.encode("utf-8") if args.hmac_key else None
    cfg = StreamingConfig(
        seq_len=args.seq_len,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        workers=args.workers,
        blocks_per_shard=args.blocks_per_shard,
        compress=not args.no_compress,
        hmac_key=key,
        use_bpe=args.tokenizer != "simple",
        tokenizer_spec=None if args.tokenizer in ("simple", "builtin-bpe") else args.tokenizer,
        resume=not args.no_resume,
    )
    rep = stream_file_to_shards(args.input, args.output_dir, cfg)
    print(
        json.dumps(
            {
                "records_processed": rep.records_processed,
                "kept_after_curation": rep.kept_after_curation,
                "dropped_by_curation": rep.dropped_by_curation,
                "exact_duplicates": rep.exact_duplicates,
                "near_duplicates": rep.near_duplicates,
                "unique_docs_packed": rep.unique_docs_packed,
                "shards_written": rep.shards_written,
                "blocks_written": rep.blocks_written,
                "total_real_tokens": rep.total_real_tokens,
                "resumed_from_record": rep.resumed_from_record,
            },
            indent=2,
        )
    )
    return 0


def _cmd_inspect_shards(args: argparse.Namespace) -> int:
    key = args.hmac_key.encode("utf-8") if args.hmac_key else None
    reader = ShardReader(args.shard_dir, hmac_key=key)
    ok, total_blocks = reader.verify_all()
    out = reader.manifest.to_dict()
    out["verified"] = ok
    out["verified_blocks"] = total_blocks
    print(json.dumps(out, indent=2))
    return 0


def _cmd_export_axolotl(args: argparse.Namespace) -> int:
    key = args.hmac_key.encode("utf-8") if args.hmac_key else None
    info = export_axolotl_dataset(args.shard_dir, args.output, fmt=args.format, hmac_key=key)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_train_plan(args: argparse.Namespace) -> int:
    plan = compute_grad_accum(
        target_tokens_per_step=args.target_tokens,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        world_size=args.world_size,
    )
    print(json.dumps(plan.__dict__, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    n = args.docs
    docs = [
        f"Document {i}: Deterministic data curation and zero-waste sequence packing "
        f"keeps GPU utilization high while isolating cross-document attention boundaries "
        f"across shard index {i % 37} and topic {i % 19}."
        for i in range(n)
    ]
    t0 = time.perf_counter()
    c_rep = curate_corpus(docs)
    t1 = time.perf_counter()
    d_rep = deduplicate_documents(c_rep.kept_texts())
    t2 = time.perf_counter()
    kept_docs = [c_rep.kept_texts()[i] for i in d_rep.kept_indices]
    seqs = [simple_tokenize(t) for t in kept_docs]
    p_res = pack_sequences(seqs, seq_len=args.seq_len, strategy=args.strategy)
    t3 = time.perf_counter()
    assert p_res.stats is not None
    tel = simulate_training_loop(p_res.blocks, naive_blocks_equiv=p_res.stats.naive_blocks)
    t4 = time.perf_counter()
    print(
        json.dumps(
            {
                "docs": n,
                "curate_ms": round((t1 - t0) * 1000, 2),
                "dedup_ms": round((t2 - t1) * 1000, 2),
                "pack_ms": round((t3 - t2) * 1000, 2),
                "train_sim_ms": round((t4 - t3) * 1000, 2),
                "utilization_pct": p_res.stats.utilization_pct,
                "naive_utilization_pct": p_res.stats.naive_utilization_pct,
                "padding_reduction_pct": p_res.stats.padding_reduction_pct,
                "wasted_flop_reduction_pct": round(tel.wasted_flop_reduction_pct, 4),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shardmill",
        description="Deterministic AI data curation, deduplication, zero-waste packing, FLUX 2.1 shards, and training-loop efficiency.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cur = sub.add_parser("curate", help="Curate documents through quality scoring + SCRAWL gate.")
    p_cur.add_argument("input", help="Input file or directory (.jsonl/.txt/.gz/.warc/.parquet).")
    p_cur.add_argument("-o", "--output", help="Optional output .jsonl file for kept docs.")
    p_cur.add_argument("--min-chars", type=int, default=32)
    p_cur.add_argument("--preset", choices=("default", "gopher", "c4", "strict"), default="default")
    p_cur.add_argument("--lang", default=None, help="Comma-separated allowed ISO 639-1 language codes.")
    p_cur.add_argument("--scrub-hygiene", action="store_true")
    p_cur.set_defaults(func=_cmd_curate)

    p_ded = sub.add_parser("dedup", help="Exact SHA-256 + MinHash LSH deduplication.")
    p_ded.add_argument("input", help="Input file or directory.")
    p_ded.add_argument("-o", "--output", help="Optional output .jsonl file.")
    p_ded.add_argument("--ngram-size", type=int, default=3)
    p_ded.add_argument("--num-perm", type=int, default=64)
    p_ded.add_argument("--threshold", type=float, default=0.80)
    p_ded.set_defaults(func=_cmd_dedup)

    p_dec = sub.add_parser("decontam", help="Decontaminate training data against an evaluation set.")
    p_dec.add_argument("input", help="Training input file or directory.")
    p_dec.add_argument("--eval-input", required=True, help="Evaluation benchmark file or directory.")
    p_dec.add_argument("-o", "--output", help="Optional output .jsonl file for clean docs.")
    p_dec.add_argument("--ngram-size", type=int, default=13)
    p_dec.set_defaults(func=_cmd_decontam)

    p_tok = sub.add_parser("tokenize", help="Encode text using built-in or Hugging Face BPE tokenizer.")
    p_tok.add_argument("text", help="Input text to tokenize.")
    p_tok.add_argument("--tokenizer", default="builtin-bpe")
    p_tok.add_argument("--add-eos", action="store_true")
    p_tok.set_defaults(func=_cmd_tokenize)

    p_pack = sub.add_parser("pack", help="Zero-waste sequence packing with boundary metadata.")
    p_pack.add_argument("input", help="Input file or directory.")
    p_pack.add_argument("--seq-len", type=int, default=2048)
    p_pack.add_argument("--strategy", choices=_PACK_STRATEGIES, default="best_fit_decreasing")
    p_pack.add_argument("--tokenizer", default="simple", help="'simple', 'builtin-bpe', or tokenizer.json path.")
    p_pack.add_argument("--workers", type=int, default=1)
    p_pack.add_argument("--boundary-mode", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    p_ws = sub.add_parser("write-shards", help="Pack input and write verified FLUX 2.1.0 binary shards.")
    p_ws.add_argument("input", help="Input file or directory.")
    p_ws.add_argument("output_dir", help="Destination shard directory.")
    p_ws.add_argument("--seq-len", type=int, default=2048)
    p_ws.add_argument("--strategy", choices=_PACK_STRATEGIES, default="best_fit_decreasing")
    p_ws.add_argument("--tokenizer", default="simple")
    p_ws.add_argument("--workers", type=int, default=1)
    p_ws.add_argument("--blocks-per-shard", type=int, default=64)
    p_ws.add_argument("--no-compress", action="store_true")
    p_ws.add_argument("--hmac-key", default=None)
    p_ws.set_defaults(func=_cmd_write_shards)

    p_st = sub.add_parser("stream", help="Bounded-memory parallel streaming pipeline into FLUX shards.")
    p_st.add_argument("input", help="Input file or directory.")
    p_st.add_argument("output_dir", help="Destination shard directory.")
    p_st.add_argument("--seq-len", type=int, default=2048)
    p_st.add_argument("--strategy", choices=_PACK_STRATEGIES, default="obfd")
    p_st.add_argument("--tokenizer", default="builtin-bpe")
    p_st.add_argument("--chunk-size", type=int, default=1024)
    p_st.add_argument("--workers", type=int, default=1)
    p_st.add_argument("--blocks-per-shard", type=int, default=64)
    p_st.add_argument("--no-compress", action="store_true")
    p_st.add_argument("--no-resume", action="store_true")
    p_st.add_argument("--hmac-key", default=None)
    p_st.set_defaults(func=_cmd_stream)

    p_ins = sub.add_parser("inspect-shards", help="Verify SHA-256, CRC-32, and HMAC of FLUX shards.")
    p_ins.add_argument("shard_dir", help="Shard directory containing manifest.json.")
    p_ins.add_argument("--hmac-key", default=None)
    p_ins.set_defaults(func=_cmd_inspect_shards)

    p_axo = sub.add_parser("export-axolotl", help="Export FLUX shards for Axolotl pretokenized training.")
    p_axo.add_argument("shard_dir", help="Shard directory containing manifest.json.")
    p_axo.add_argument("output", help="Output .jsonl or .parquet path.")
    p_axo.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    p_axo.add_argument("--hmac-key", default=None)
    p_axo.set_defaults(func=_cmd_export_axolotl)

    p_tp = sub.add_parser("train-plan", help="Compute adaptive gradient accumulation plan.")
    p_tp.add_argument("--target-tokens", type=int, required=True)
    p_tp.add_argument("--seq-len", type=int, default=2048)
    p_tp.add_argument("--micro-batch-size", type=int, default=1)
    p_tp.add_argument("--world-size", type=int, default=1)
    p_tp.set_defaults(func=_cmd_train_plan)

    p_b = sub.add_parser("bench", help="Run built-in end-to-end throughput & utilization benchmark.")
    p_b.add_argument("--docs", type=int, default=500)
    p_b.add_argument("--seq-len", type=int, default=512)
    p_b.add_argument("--strategy", choices=_PACK_STRATEGIES, default="obfd")
    p_b.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
