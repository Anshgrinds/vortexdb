"""Example 02: Hybrid temporal-window + metric-filtered HNSW vector search."""

from __future__ import annotations

from vortexdb import HybridQuery, HybridScoreMode, HybridStrategy, Metric, VortexDB

TAG_ANOMALY = 1 << 0
TAG_CAMERA_FRONT = 1 << 1


def main() -> None:
    with VortexDB.open_in_memory(vector_dimensions=4, vector_metric=Metric.COSINE) as db:
        # Pair scalar telemetry metrics with 4-D visual/audio embeddings
        samples = [
            (1, 1000, 32.0, TAG_CAMERA_FRONT, [1.0, 0.0, 0.0, 0.0]),
            (2, 2000, 78.5, TAG_CAMERA_FRONT | TAG_ANOMALY, [0.96, 0.28, 0.0, 0.0]),
            (3, 3000, 91.2, TAG_CAMERA_FRONT | TAG_ANOMALY, [0.85, 0.52, 0.0, 0.0]),
            (4, 4000, 29.0, TAG_CAMERA_FRONT, [0.0, 1.0, 0.0, 0.0]),
        ]
        for vec_id, ts, temp_c, tags, embedding in samples:
            db.put_f64(series_id=7, timestamp=ts, value=temp_c)
            db.vector_upsert(vec_id, embedding, series_id=7, timestamp=ts, tag_bits=tags)

        query = HybridQuery(
            query_vector=[1.0, 0.1, 0.0, 0.0],
            top_k=3,
            start_ts=1500,
            end_ts=4500,
            series_ids=[7],
            required_tag_mask=TAG_ANOMALY,
            attach_metric_value=True,
            min_metric_value=70.0,
            strategy=HybridStrategy.AUTO,
            score_mode=HybridScoreMode.TEMPORAL_DECAY,
            temporal_weight=0.25,
            decay_half_life=5000.0,
        )

        print("=== Cost-Based Optimizer Plan ===")
        print(db.hybrid_explain(query))

        result = db.hybrid_search(query)
        print(f"=== Hybrid Search ({result.strategy_used.name}, {result.latency_us:.1f} us) ===")
        for hit in result.hits:
            print(
                f"  id={hit.vector_id} ts={hit.timestamp} dist={hit.vector_distance:.4f} "
                f"score={hit.hybrid_score:.4f} temp={hit.metric_value}"
            )


if __name__ == "__main__":
    main()
