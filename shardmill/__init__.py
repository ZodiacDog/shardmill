# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""shardmill: deterministic data curation, deduplication, zero-waste packing, FLUX 2.1 shards, and training-loop efficiency."""

from . import policy
from .curation import (
    CurationConfig,
    CurationRecord,
    CurationReport,
    DocumentMetrics,
    curate_corpus,
    curate_document,
    score_document,
    scrub_hygiene_text,
    trim_boilerplate_lines,
)
from .dedup import (
    DedupConfig,
    DedupReport,
    deduplicate_documents,
    exact_hash,
    exact_jaccard,
    minhash_signature,
    normalize_text,
    signature_jaccard,
    word_shingles,
)
from .flux_shards import (
    SHARD_DICTIONARY,
    ShardEntry,
    ShardIntegrityError,
    ShardManifest,
    ShardReader,
    write_flux_shards,
)
from .packing import (
    PackedBlock,
    PackingResult,
    PackingStats,
    build_block_diagonal_mask,
    pack_sequences,
    simple_tokenize,
)
from .training import (
    BatchPlan,
    CurriculumSampler,
    ShardStream,
    StabilityConfig,
    StabilityWatchdog,
    StepDecision,
    TokenBudgetBatcher,
    TrainingTelemetry,
    compute_grad_accum,
    simulate_training_loop,
)

__version__ = "0.1.0"
__all__ = [
    "SHARD_DICTIONARY",
    "BatchPlan",
    "CurationConfig",
    "CurationRecord",
    "CurationReport",
    "CurriculumSampler",
    "DedupConfig",
    "DedupReport",
    "DocumentMetrics",
    "PackedBlock",
    "PackingResult",
    "PackingStats",
    "ShardEntry",
    "ShardIntegrityError",
    "ShardManifest",
    "ShardReader",
    "ShardStream",
    "StabilityConfig",
    "StabilityWatchdog",
    "StepDecision",
    "TokenBudgetBatcher",
    "TrainingTelemetry",
    "__version__",
    "build_block_diagonal_mask",
    "compute_grad_accum",
    "curate_corpus",
    "curate_document",
    "deduplicate_documents",
    "exact_hash",
    "exact_jaccard",
    "minhash_signature",
    "normalize_text",
    "pack_sequences",
    "policy",
    "score_document",
    "scrub_hygiene_text",
    "signature_jaccard",
    "simple_tokenize",
    "simulate_training_loop",
    "trim_boilerplate_lines",
    "word_shingles",
    "write_flux_shards",
]
