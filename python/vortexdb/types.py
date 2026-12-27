"""Pythonic enums and immutable dataclasses mirroring the VortexDB C11 ABI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Optional, Sequence

SNAPSHOT_LATEST: int = (1 << 64) - 1


class Metric(IntEnum):
    L2 = 0
    COSINE = 1
    DOT_PRODUCT = 2


class VectorPrecision(IntEnum):
    FP32 = 0
    FP16 = 1


class EvictionPolicy(IntEnum):
    LRU = 0
    TWO_Q = 1


class CompactionStrategy(IntEnum):
    LEVELLED = 0
    SIZE_TIERED = 1


class IsolationLevel(IntEnum):
    READ_COMMITTED = 0
    SNAPSHOT = 1
    SERIALIZABLE = 2


class ConcurrencyMode(IntEnum):
    OPTIMISTIC = 0
    PESSIMISTIC = 1


class Aggregation(IntEnum):
    SUM = 0
    AVG = 1
    MIN = 2
    MAX = 3
    COUNT = 4
    RATE = 5


class RateMode(IntEnum):
    LINEAR_SLOPE = 0
    COUNTER_RESET_AWARE = 1


class FillPolicy(IntEnum):
    SKIP = 0
    ZERO = 1
    NAN = 2
    CARRY_FORWARD = 3


class ValueEncoding(IntEnum):
    FLOAT64_LE = 0
    FLOAT32_LE = 1
    ASCII_DECIMAL = 2


class HybridStrategy(IntEnum):
    AUTO = 0
    PRE_FILTER_EXACT = 1
    FILTERED_HNSW = 2
    POST_FILTER_HNSW = 3
    FILTERED_IVF_PQ = 4
    TS_DRIVEN_JOIN = 5


class HybridScoreMode(IntEnum):
    VECTOR_ONLY = 0
    TEMPORAL_DECAY = 1
    METRIC_WEIGHT = 2
    RRF = 3


@dataclass(frozen=True)
class DatabaseOptions:
    """High-level configuration for opening a ``VortexDB`` instance.

    Any field left as ``None`` inherits the canonical engine default populated by
    ``vortex_options_default()``.
    """

    data_dir: Optional[str] = None
    in_memory: bool = True
    create_if_missing: Optional[bool] = None
    error_if_exists: Optional[bool] = None
    flush_on_close: Optional[bool] = None
    save_vectors_on_close: Optional[bool] = None
    enable_wal: Optional[bool] = None
    sync_wal_on_commit: Optional[bool] = None
    enable_background_compaction: Optional[bool] = None

    memtable_bytes: Optional[int] = None
    block_cache_bytes: Optional[int] = None
    block_cache_shards: Optional[int] = None
    block_cache_policy: Optional[EvictionPolicy] = None
    compaction_strategy: Optional[CompactionStrategy] = None
    l0_compaction_trigger: Optional[int] = None
    compaction_rate_limit_bps: Optional[int] = None

    default_isolation: Optional[IsolationLevel] = None
    default_concurrency: Optional[ConcurrencyMode] = None
    lock_timeout_ms: Optional[int] = None
    enable_deadlock_detection: Optional[bool] = None

    enable_vector_index: bool = False
    vector_dimensions: int = 0
    vector_metric: Metric = Metric.L2
    vector_precision: VectorPrecision = VectorPrecision.FP32
    hnsw_max_m: Optional[int] = None
    hnsw_ef_construction: Optional[int] = None
    hnsw_default_ef_search: Optional[int] = None
    hnsw_seed: Optional[int] = None


@dataclass(frozen=True)
class ScanOptions:
    snapshot_sequence: int = SNAPSHOT_LATEST
    offset: int = 0
    limit: int = 0
    start_inclusive: bool = True
    end_inclusive: bool = True
    fill_cache: bool = True
    include_tombstones: bool = False
    verify_checksums: bool = True


@dataclass(frozen=True)
class ScanEntry:
    series_id: int
    timestamp: int
    sequence: int
    value: bytes
    is_tombstone: bool

    def as_float64(self) -> float:
        """Decode an 8-byte little-endian IEEE-754 float64 payload."""
        import struct

        if len(self.value) != 8:
            raise ValueError(f"Expected 8-byte float64 payload, got {len(self.value)} bytes")
        return struct.unpack("<d", self.value)[0]


@dataclass(frozen=True)
class RollupOptions:
    window_size: int = 1000
    slide_interval: int = 0
    alignment_offset: int = 0
    rate_unit_ns: float = 1_000_000_000.0
    rate_mode: RateMode = RateMode.LINEAR_SLOPE
    fill_policy: FillPolicy = FillPolicy.SKIP
    value_encoding: ValueEncoding = ValueEncoding.FLOAT64_LE
    snapshot_sequence: int = SNAPSHOT_LATEST
    max_buckets: int = 0
    align_to_range_start: bool = False
    require_full_window: bool = False
    start_inclusive: bool = True
    end_inclusive: bool = True


@dataclass(frozen=True)
class RollupBucket:
    series_id: int
    window_start: int
    window_end: int
    count: int
    sum: float
    avg: float
    min: float
    max: float
    rate: float
    first_timestamp: int
    last_timestamp: int
    first_value: float
    last_value: float
    has_rate: bool
    is_filled: bool


@dataclass(frozen=True)
class TransactionOptions:
    isolation: IsolationLevel = IsolationLevel.SNAPSHOT
    concurrency: ConcurrencyMode = ConcurrencyMode.OPTIMISTIC
    read_only: bool = False
    sync_wal: Optional[bool] = None
    lock_timeout_ms: int = 5000


@dataclass(frozen=True)
class HybridQuery:
    query_vector: Sequence[float]
    top_k: int = 10
    metric: Optional[Metric] = None
    max_distance: Optional[float] = None
    start_ts: Optional[int] = None
    end_ts: Optional[int] = None
    start_inclusive: bool = True
    end_inclusive: bool = True
    series_ids: Optional[Sequence[int]] = None
    required_tag_mask: int = 0
    excluded_tag_mask: int = 0
    enable_metric_filter: bool = False
    attach_metric_value: bool = False
    min_metric_value: Optional[float] = None
    max_metric_value: Optional[float] = None
    metric_encoding: ValueEncoding = ValueEncoding.FLOAT64_LE
    strategy: HybridStrategy = HybridStrategy.AUTO
    score_mode: HybridScoreMode = HybridScoreMode.VECTOR_ONLY
    ef_search: int = 0
    ef_upper: int = 0
    temporal_weight: float = 0.0
    decay_half_life: float = 0.0
    metric_weight: float = 0.0
    rrf_k: float = 60.0
    prefer_higher_metric: bool = True
    allow_exact_fallback: bool = True
    snapshot_sequence: int = SNAPSHOT_LATEST

    def validated_max_distance(self) -> float:
        return math.inf if self.max_distance is None else float(self.max_distance)


@dataclass(frozen=True)
class HybridHit:
    vector_id: int
    series_id: int
    timestamp: int
    tag_bits: int
    vector_distance: float
    hybrid_score: float
    metric_value: Optional[float]
    rollup_value: Optional[float]


@dataclass(frozen=True)
class HybridResult:
    hits: tuple[HybridHit, ...]
    strategy_used: HybridStrategy
    latency_us: float


@dataclass(frozen=True)
class DatabaseStats:
    is_open: bool
    in_memory: bool
    vector_index_enabled: bool
    published_sequence: int
    active_memtable_entries: int
    active_memtable_bytes: int
    lsm_total_sstables: int
    lsm_total_bytes: int
    vector_count: int
    vector_dimensions: int
    block_cache_hits: int
    block_cache_misses: int
    block_cache_usage_bytes: int
    compactions_completed: int
    point_queries: int
    range_scans: int
    rollup_queries: int
    hybrid_queries: int
    txns_committed: int
    txns_rolled_back: int
    txns_aborted: int
    active_transactions: int
    active_snapshots: int
