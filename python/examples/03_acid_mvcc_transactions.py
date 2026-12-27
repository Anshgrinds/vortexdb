"""Example 03: ACID MVCC transactions, nested savepoints, conflict detection & snapshots."""

from __future__ import annotations

from vortexdb import (
    IsolationLevel,
    TransactionOptions,
    VortexConflictError,
    VortexDB,
)


def main() -> None:
    with VortexDB.open_in_memory() as db:
        db.put_f64(series_id=1, timestamp=1000, value=100.0)

        # Acquire a pinned snapshot before concurrent writes
        with db.snapshot() as snap:
            # Transaction with nested savepoint rollback
            with db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT)) as txn:
                txn.put_f64(1, 1000, 125.0)
                try:
                    with txn.savepoint("calibration_check"):
                        txn.put_f64(1, 1000, -999.0)
                        raise ValueError("Calibration out of bounds")
                except ValueError as err:
                    print(f"Rolled back savepoint cleanly: {err}")

                print(f"RYOW value inside txn: {txn.get_f64(1, 1000)}")

            print(f"Committed latest value: {db.get_f64(1, 1000)}")
            print(f"Historical snapshot value (seq #{snap.sequence}): {snap.get_f64(1, 1000)}")

        # Demonstrate First-Committer-Wins conflict detection
        t1 = db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT))
        t2 = db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT))
        try:
            t1.put_f64(1, 1000, 150.0)
            t2.put_f64(1, 1000, 175.0)
            t1.commit()
            try:
                t2.commit()
            except VortexConflictError as conflict:
                print(f"Expected MVCC conflict caught: {conflict}")
        finally:
            t1.close()
            t2.close()


if __name__ == "__main__":
    main()
