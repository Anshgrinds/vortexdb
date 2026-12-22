#include "vortex/vortex.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define VORTEX_CHECK(cond)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                        \
                      << " assertion failed: " #cond << std::endl;                       \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

std::filesystem::path fresh_test_dir(const std::string& subdir) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day22_mvcc_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

int64_t parse_i64(const std::string& s) {
    return std::stoll(s);
}

// ============================================================================
// Test 1: Atomicity, RYOW (Point + Merged Scan), Savepoints & Read-Only Guard
// ============================================================================
void test_acid_atomicity_ryow_and_savepoints() {
    using namespace vortex;

    FlushCoordinator fc;
    TransactionManager tm(&fc);
    VORTEX_CHECK(tm.init_status().ok());
    VORTEX_CHECK(tm.published_sequence() == 0);

    // Seed baseline data atomically.
    {
        Transaction t0 = tm.begin();
        VORTEX_CHECK(t0.is_active());
        VORTEX_CHECK(t0.start_sequence() == 0);
        VORTEX_CHECK(t0.put(1, 10, "base_10").ok());
        VORTEX_CHECK(t0.put(1, 20, "base_20").ok());
        VORTEX_CHECK(t0.put(1, 30, "base_30").ok());
        VORTEX_CHECK(t0.put(1, 40, "base_40").ok());
        VORTEX_CHECK(t0.commit().ok());
        VORTEX_CHECK(t0.state() == TransactionState::Committed);
        VORTEX_CHECK(t0.commit_sequence() == 1);
    }
    VORTEX_CHECK(tm.published_sequence() == 1);

    // Uncommitted writes must be completely invisible to concurrent readers (no dirty reads),
    // while visible to the writing transaction itself (RYOW) for point get + merged scan.
    {
        Transaction writer = tm.begin();
        Transaction observer = tm.begin_read_only();

        VORTEX_CHECK(writer.put(1, 15, "uncommitted_15").ok());
        VORTEX_CHECK(writer.put(1, 20, "updated_20").ok());
        VORTEX_CHECK(writer.remove(1, 30).ok());
        VORTEX_CHECK(writer.put(1, 50, "uncommitted_50").ok());

        // Observer sees NO dirty writes.
        std::string val;
        VORTEX_CHECK(observer.get(1, 15, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(observer.get(1, 20, val).ok() && val == "base_20");
        VORTEX_CHECK(observer.get(1, 30, val).ok() && val == "base_30");
        VORTEX_CHECK(observer.get(1, 50, val).code() == StatusCode::NotFound);

        // Writer sees its own writes (RYOW) via get() and exists().
        VORTEX_CHECK(writer.get(1, 15, val).ok() && val == "uncommitted_15");
        VORTEX_CHECK(writer.get(1, 20, val).ok() && val == "updated_20");
        VORTEX_CHECK(writer.get(1, 30, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(!writer.exists(1, 30));
        VORTEX_CHECK(writer.exists(1, 50));

        // Writer merged scan reflects inserts, updates, deletes, and pagination accurately.
        std::vector<QueryResult> merged;
        VORTEX_CHECK(writer.scan_series(1, 0, 100, merged).ok());
        VORTEX_CHECK(merged.size() == 5);
        VORTEX_CHECK(merged[0].key.timestamp == 10 && merged[0].value == "base_10");
        VORTEX_CHECK(merged[1].key.timestamp == 15 && merged[1].value == "uncommitted_15");
        VORTEX_CHECK(merged[2].key.timestamp == 20 && merged[2].value == "updated_20");
        VORTEX_CHECK(merged[3].key.timestamp == 40 && merged[3].value == "base_40");
        VORTEX_CHECK(merged[4].key.timestamp == 50 && merged[4].value == "uncommitted_50");

        // Pagination (offset + limit) over merged scan.
        ScanOptions page_opts;
        page_opts.offset = 1;
        page_opts.limit = 3;
        std::vector<QueryResult> paged;
        VORTEX_CHECK(writer.scan_series(1, 0, 100, paged, page_opts).ok());
        VORTEX_CHECK(paged.size() == 3);
        VORTEX_CHECK(paged[0].key.timestamp == 15);
        VORTEX_CHECK(paged[1].key.timestamp == 20);
        VORTEX_CHECK(paged[2].key.timestamp == 40);

        // Read-only transaction rejects mutations.
        VORTEX_CHECK(observer.put(1, 99, "bad").code() == StatusCode::InvalidArgument);
        VORTEX_CHECK(observer.remove(1, 10).code() == StatusCode::InvalidArgument);
        VORTEX_CHECK(observer.get_for_update(1, 10, val).code() == StatusCode::InvalidArgument);

        // Explicit rollback discards all uncommitted writes.
        VORTEX_CHECK(writer.rollback().ok());
        VORTEX_CHECK(writer.state() == TransactionState::Aborted);
        VORTEX_CHECK(writer.put(1, 60, "after_abort").code() == StatusCode::Aborted);
        VORTEX_CHECK(observer.commit().ok());
    }

    // RAII auto-rollback on scope exit leaves storage untouched.
    {
        Transaction auto_rb = tm.begin();
        VORTEX_CHECK(auto_rb.put(1, 10, "should_disappear").ok());
        VORTEX_CHECK(auto_rb.put(1, 999, "never_committed").ok());
    }
    {
        Transaction check = tm.begin_read_only();
        std::string val;
        VORTEX_CHECK(check.get(1, 10, val).ok() && val == "base_10");
        VORTEX_CHECK(check.get(1, 999, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(check.commit().ok());
    }

    // Nested Savepoints: set, rollback_to, re-write, release, and commit.
    {
        Transaction sp_txn = tm.begin();
        VORTEX_CHECK(sp_txn.put(2, 1, "v1").ok());
        VORTEX_CHECK(sp_txn.set_savepoint("sp1").ok());
        VORTEX_CHECK(sp_txn.put(2, 1, "v1_modified").ok());
        VORTEX_CHECK(sp_txn.put(2, 2, "v2_temp").ok());
        VORTEX_CHECK(sp_txn.set_savepoint("sp2").ok());
        VORTEX_CHECK(sp_txn.put(2, 3, "v3_temp").ok());
        VORTEX_CHECK(sp_txn.remove(1, 10).ok());
        VORTEX_CHECK(sp_txn.savepoint_count() == 2);

        // Rollback to sp2 undoes (2,3) and remove(1,10), keeps (2,2) and v1_modified.
        VORTEX_CHECK(sp_txn.rollback_to_savepoint("sp2").ok());
        std::string val;
        VORTEX_CHECK(sp_txn.get(2, 3, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(sp_txn.get(1, 10, val).ok() && val == "base_10");
        VORTEX_CHECK(sp_txn.get(2, 2, val).ok() && val == "v2_temp");
        VORTEX_CHECK(sp_txn.get(2, 1, val).ok() && val == "v1_modified");

        // Rollback to sp1 restores (2,1) back to "v1" and removes (2,2); pops sp2.
        VORTEX_CHECK(sp_txn.rollback_to_savepoint("sp1").ok());
        VORTEX_CHECK(sp_txn.savepoint_count() == 1);
        VORTEX_CHECK(sp_txn.get(2, 1, val).ok() && val == "v1");
        VORTEX_CHECK(sp_txn.get(2, 2, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(sp_txn.rollback_to_savepoint("missing_sp").code() == StatusCode::NotFound);

        VORTEX_CHECK(sp_txn.put(2, 2, "v2_final").ok());
        VORTEX_CHECK(sp_txn.release_savepoint("sp1").ok());
        VORTEX_CHECK(sp_txn.savepoint_count() == 0);
        VORTEX_CHECK(sp_txn.commit().ok());
    }

    {
        Transaction verify = tm.begin_read_only();
        std::string val;
        VORTEX_CHECK(verify.get(2, 1, val).ok() && val == "v1");
        VORTEX_CHECK(verify.get(2, 2, val).ok() && val == "v2_final");
        VORTEX_CHECK(verify.get(2, 3, val).code() == StatusCode::NotFound);
        VORTEX_CHECK(verify.commit().ok());
    }

    const auto st = tm.stats();
    VORTEX_CHECK(st.active_transactions == 0);
    VORTEX_CHECK(st.active_snapshots == 0);
    VORTEX_CHECK(st.total_rolled_back >= 2);
    fc.shutdown();

    std::cout << "[PASS] test_acid_atomicity_ryow_and_savepoints" << std::endl;
}

// ============================================================================
// Test 2: MVCC Snapshot Isolation, ReadCommitted, First-Committer-Wins & Pruning
// ============================================================================
void test_mvcc_snapshot_isolation_and_read_committed() {
    using namespace vortex;

    FlushCoordinator fc;
    TransactionManager tm(&fc);

    // Snapshot S0 taken before any writes (seq = 0).
    ManagedSnapshot s0 = tm.acquire_snapshot();
    VORTEX_CHECK(s0.valid() && s0.sequence() == 0);

    // Commit v1 at seq = 1.
    {
        Transaction t = tm.begin();
        VORTEX_CHECK(t.put(10, 100, "v1").ok());
        VORTEX_CHECK(t.put(10, 200, "a1").ok());
        VORTEX_CHECK(t.commit().ok());
        VORTEX_CHECK(t.commit_sequence() == 1);
    }

    ManagedSnapshot s1 = tm.acquire_snapshot();
    VORTEX_CHECK(s1.sequence() == 1);

    // Open a SnapshotIsolation reader AND a ReadCommitted reader at seq = 1.
    Transaction si_reader = tm.begin_read_only();
    TransactionOptions rc_opts;
    rc_opts.isolation = IsolationLevel::ReadCommitted;
    Transaction rc_reader = tm.begin(rc_opts);

    // Commit v2 at seq = 2 (update 100, delete 200, insert 300).
    {
        Transaction t = tm.begin();
        VORTEX_CHECK(t.put(10, 100, "v2").ok());
        VORTEX_CHECK(t.remove(10, 200).ok());
        VORTEX_CHECK(t.put(10, 300, "c2").ok());
        VORTEX_CHECK(t.commit().ok());
        VORTEX_CHECK(t.commit_sequence() == 2);
    }

    std::string val;
    // S0 still sees empty DB.
    VORTEX_CHECK(s0.get(10, 100, val).code() == StatusCode::NotFound);

    // S1 and si_reader see exact seq = 1 snapshot (repeatable reads, no phantoms).
    VORTEX_CHECK(s1.get(10, 100, val).ok() && val == "v1");
    VORTEX_CHECK(s1.get(10, 200, val).ok() && val == "a1");
    VORTEX_CHECK(s1.get(10, 300, val).code() == StatusCode::NotFound);

    VORTEX_CHECK(si_reader.get(10, 100, val).ok() && val == "v1");
    VORTEX_CHECK(si_reader.get(10, 200, val).ok() && val == "a1");
    VORTEX_CHECK(si_reader.get(10, 300, val).code() == StatusCode::NotFound);

    // ReadCommitted sees the newly committed seq = 2 values immediately.
    VORTEX_CHECK(rc_reader.get(10, 100, val).ok() && val == "v2");
    VORTEX_CHECK(rc_reader.get(10, 200, val).code() == StatusCode::NotFound);
    VORTEX_CHECK(rc_reader.get(10, 300, val).ok() && val == "c2");

    VORTEX_CHECK(si_reader.commit().ok());
    VORTEX_CHECK(rc_reader.commit().ok());
    s0.release();
    s1.release();

    // First-Committer-Wins write-write conflict detection under SnapshotIsolation.
    {
        Transaction t_a = tm.begin();
        Transaction t_b = tm.begin();
        Transaction t_disjoint = tm.begin();

        VORTEX_CHECK(t_a.put(10, 100, "from_A").ok());
        VORTEX_CHECK(t_b.put(10, 100, "from_B").ok());
        VORTEX_CHECK(t_disjoint.put(10, 999, "from_disjoint").ok());

        // t_a commits first -> succeeds.
        VORTEX_CHECK(t_a.commit().ok());
        // t_b conflicts on (10, 100) -> aborted with StatusCode::Conflict.
        Status b_st = t_b.commit();
        VORTEX_CHECK(b_st.code() == StatusCode::Conflict);
        VORTEX_CHECK(t_b.state() == TransactionState::Aborted);
        // t_disjoint modifies a disjoint key -> succeeds!
        VORTEX_CHECK(t_disjoint.commit().ok());
    }

    // Verify winner value and bounded commit history pruning once all RW txns conclude.
    {
        Transaction t_prune = tm.begin();
        VORTEX_CHECK(t_prune.put(10, 1000, "trigger_prune").ok());
        VORTEX_CHECK(t_prune.commit().ok());
    }

    const auto st = tm.stats();
    VORTEX_CHECK(st.write_write_conflicts >= 1);
    VORTEX_CHECK(st.commit_history_size == 0);
    VORTEX_CHECK(st.commit_history_pruned >= 1);
    VORTEX_CHECK(st.active_transactions == 0);
    VORTEX_CHECK(st.active_snapshots == 0);

    fc.shutdown();
    std::cout << "[PASS] test_mvcc_snapshot_isolation_and_read_committed" << std::endl;
}

// ============================================================================
// Test 3: Serializable Snapshot Isolation (SSI) — Write Skew & Phantom Defense
// ============================================================================
void test_serializable_ssi_write_skew_and_phantoms() {
    using namespace vortex;

    FlushCoordinator fc;
    TransactionManager tm(&fc);

    const UserKey acct_a{100, 1};
    const UserKey acct_b{100, 2};

    // Initialize Accounts A = 100, B = 100 (invariant: A + B >= 100).
    {
        Transaction init = tm.begin();
        VORTEX_CHECK(init.put(acct_a, "100").ok());
        VORTEX_CHECK(init.put(acct_b, "100").ok());
        VORTEX_CHECK(init.commit().ok());
    }

    // Part A: Demonstrate Write Skew prevention under IsolationLevel::Serializable.
    {
        Transaction t1 = tm.begin_serializable();
        Transaction t2 = tm.begin_serializable();

        std::string a1, b1, a2, b2;
        VORTEX_CHECK(t1.get(acct_a, a1).ok());
        VORTEX_CHECK(t1.get(acct_b, b1).ok());
        VORTEX_CHECK(t2.get(acct_a, a2).ok());
        VORTEX_CHECK(t2.get(acct_b, b2).ok());

        // Both see A + B == 200 >= 100 and try to withdraw 100 from disjoint accounts.
        VORTEX_CHECK(parse_i64(a1) + parse_i64(b1) >= 200);
        VORTEX_CHECK(t1.put(acct_a, "0").ok());
        VORTEX_CHECK(t2.put(acct_b, "0").ok());

        // T1 commits first -> OK.
        VORTEX_CHECK(t1.commit().ok());
        // T2's read-set {A, B} was modified by T1 (wrote A) -> SSI aborts T2!
        Status t2_st = t2.commit();
        VORTEX_CHECK(t2_st.code() == StatusCode::Conflict);
        VORTEX_CHECK(t2.state() == TransactionState::Aborted);
    }

    // Verify invariant A + B >= 100 holds!
    {
        Transaction verify = tm.begin_read_only();
        std::string a, b;
        VORTEX_CHECK(verify.get(acct_a, a).ok());
        VORTEX_CHECK(verify.get(acct_b, b).ok());
        VORTEX_CHECK(parse_i64(a) + parse_i64(b) == 100);
        VORTEX_CHECK(verify.commit().ok());
    }

    // Part B: Phantom Read Defense on Range Scans under Serializable.
    {
        Transaction t_scan = tm.begin_serializable();
        Transaction t_phantom = tm.begin_serializable();

        std::vector<QueryResult> rows;
        VORTEX_CHECK(t_scan.scan_series(200, 10, 50, rows).ok());
        VORTEX_CHECK(rows.empty());
        VORTEX_CHECK(t_scan.read_range_count() == 1);
        VORTEX_CHECK(t_scan.put(201, 1, "summary_empty").ok());

        // Concurrent transaction inserts a phantom row inside [10, 50] and commits.
        VORTEX_CHECK(t_phantom.put(200, 25, "phantom_row").ok());
        VORTEX_CHECK(t_phantom.commit().ok());

        // t_scan must be rejected with Conflict due to phantom insertion in its scanned range.
        Status scan_st = t_scan.commit();
        VORTEX_CHECK(scan_st.code() == StatusCode::Conflict);
    }

    // Part C: Non-overlapping insertion outside scanned range must NOT cause false conflict.
    {
        Transaction t_scan = tm.begin_serializable();
        Transaction t_outside = tm.begin_serializable();

        std::vector<QueryResult> rows;
        VORTEX_CHECK(t_scan.scan_series(200, 10, 50, rows).ok());
        VORTEX_CHECK(rows.size() == 1);
        VORTEX_CHECK(t_scan.put(201, 2, "summary_one").ok());

        VORTEX_CHECK(t_outside.put(200, 99, "outside_range").ok());
        VORTEX_CHECK(t_outside.commit().ok());

        VORTEX_CHECK(t_scan.commit().ok());
    }

    // Part D: TransactionManager::execute() automatic retry on Conflict.
    {
        int attempts = 0;
        TransactionOptions ssi_opts;
        ssi_opts.isolation = IsolationLevel::Serializable;

        Status ex_st = tm.execute(
            [&](Transaction& txn) -> Status {
                ++attempts;
                std::string cur;
                Status gs = txn.get(acct_b, cur);
                if (!gs.ok()) {
                    return gs;
                }
                if (attempts == 1) {
                    // Inject a concurrent conflicting commit on the first attempt.
                    Transaction intruder = tm.begin();
                    Status ps = intruder.put(acct_b, "150");
                    if (!ps.ok()) return ps;
                    Status cs = intruder.commit();
                    if (!cs.ok()) return cs;
                }
                const int64_t next_val = parse_i64(cur) + 25;
                return txn.put(acct_b, std::to_string(next_val));
            },
            ssi_opts, /*max_retries=*/3);

        VORTEX_CHECK(ex_st.ok());
        VORTEX_CHECK(attempts == 2);

        Transaction verify = tm.begin_read_only();
        std::string final_b;
        VORTEX_CHECK(verify.get(acct_b, final_b).ok());
        VORTEX_CHECK(final_b == "175");
        VORTEX_CHECK(verify.commit().ok());
    }

    const auto st = tm.stats();
    VORTEX_CHECK(st.read_write_conflicts >= 1);
    VORTEX_CHECK(st.phantom_conflicts >= 1);

    fc.shutdown();
    std::cout << "[PASS] test_serializable_ssi_write_skew_and_phantoms" << std::endl;
}

// ============================================================================
// Test 4: Pessimistic 2PL Locking, Wait-For-Graph Deadlock Detection & Timeouts
// ============================================================================
void test_pessimistic_locking_deadlock_detection_and_timeout() {
    using namespace vortex;

    FlushCoordinator fc;
    TransactionManagerOptions mgr_opts;
    mgr_opts.lock_timeout_ms = 2000;
    mgr_opts.enable_deadlock_detection = true;
    TransactionManager tm(&fc, nullptr, nullptr, mgr_opts);

    const UserKey kA{300, 1};
    const UserKey kB{300, 2};
    const UserKey kC{300, 3};

    {
        Transaction init = tm.begin();
        VORTEX_CHECK(init.put(kA, "A0").ok());
        VORTEX_CHECK(init.put(kB, "B0").ok());
        VORTEX_CHECK(init.put(kC, "C0").ok());
        VORTEX_CHECK(init.commit().ok());
    }

    // 4A. Readers NEVER block on pessimistic writer locks.
    {
        Transaction holder = tm.begin_pessimistic();
        std::string v;
        VORTEX_CHECK(holder.get_for_update(kA, v).ok() && v == "A0");
        VORTEX_CHECK(holder.put(kA, "A_locked_uncommitted").ok());
        VORTEX_CHECK(holder.held_lock_count() == 1);

        // Concurrent reader immediately sees A0 without blocking.
        Transaction reader = tm.begin_read_only();
        std::string rv;
        VORTEX_CHECK(reader.get(kA, rv).ok() && rv == "A0");
        VORTEX_CHECK(reader.commit().ok());

        // Short-timeout pessimistic writer fails cleanly with StatusCode::TimedOut.
        TransactionOptions short_opts;
        short_opts.concurrency = ConcurrencyMode::Pessimistic;
        short_opts.lock_timeout_ms = 40;
        Transaction impatient = tm.begin(short_opts);
        Status to_st = impatient.put(kA, "timeout_write");
        VORTEX_CHECK(to_st.code() == StatusCode::TimedOut);
        VORTEX_CHECK(impatient.rollback().ok());

        VORTEX_CHECK(holder.commit().ok());
    }

    // 4B. 2-Way Deadlock Detection (T1: A -> B, T2: B -> A) aborts fast without timeout stall.
    {
        std::atomic<bool> t1_holds_a{false};
        std::atomic<bool> t2_holds_b{false};
        std::atomic<int> deadlocks_seen{0};
        std::atomic<int> commits_succeeded{0};

        auto start_tp = std::chrono::steady_clock::now();

        std::thread th1([&]() {
            Transaction t1 = tm.begin_pessimistic(IsolationLevel::ReadCommitted);
            VORTEX_CHECK(t1.put(kA, "T1_A").ok());
            t1_holds_a.store(true, std::memory_order_release);
            while (!t2_holds_b.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            Status s = t1.put(kB, "T1_B");
            if (s.code() == StatusCode::Aborted) {
                deadlocks_seen.fetch_add(1);
                VORTEX_CHECK(t1.rollback().ok());
            } else {
                VORTEX_CHECK(s.ok());
                VORTEX_CHECK(t1.commit().ok());
                commits_succeeded.fetch_add(1);
            }
        });

        std::thread th2([&]() {
            Transaction t2 = tm.begin_pessimistic(IsolationLevel::ReadCommitted);
            VORTEX_CHECK(t2.put(kB, "T2_B").ok());
            t2_holds_b.store(true, std::memory_order_release);
            while (!t1_holds_a.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // Brief yield so th1 enters wait_for_edge_ cleanly or vice versa.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            Status s = t2.put(kA, "T2_A");
            if (s.code() == StatusCode::Aborted) {
                deadlocks_seen.fetch_add(1);
                VORTEX_CHECK(t2.rollback().ok());
            } else {
                VORTEX_CHECK(s.ok());
                VORTEX_CHECK(t2.commit().ok());
                commits_succeeded.fetch_add(1);
            }
        });

        th1.join();
        th2.join();

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - start_tp)
                                    .count();
        VORTEX_CHECK(deadlocks_seen.load() == 1);
        VORTEX_CHECK(commits_succeeded.load() == 1);
        // Must resolve via WFG deadlock detector well under the 2000ms lock timeout!
        VORTEX_CHECK(elapsed_ms < 1000);
    }

    // 4C. 3-Way Deadlock Detection (T1: A->B, T2: B->C, T3: C->A).
    {
        std::atomic<int> locked_initial{0};
        std::atomic<int> deadlocks_3way{0};
        std::atomic<int> commits_3way{0};

        auto run_worker = [&](const UserKey& first, const UserKey& second, int delay_ms) {
            Transaction txn = tm.begin_pessimistic(IsolationLevel::ReadCommitted);
            VORTEX_CHECK(txn.put(first, "step1").ok());
            locked_initial.fetch_add(1, std::memory_order_acq_rel);
            while (locked_initial.load(std::memory_order_acquire) < 3) {
                std::this_thread::yield();
            }
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
            Status s = txn.put(second, "step2");
            if (s.code() == StatusCode::Aborted) {
                deadlocks_3way.fetch_add(1);
                VORTEX_CHECK(txn.rollback().ok());
            } else {
                VORTEX_CHECK(s.ok());
                VORTEX_CHECK(txn.commit().ok());
                commits_3way.fetch_add(1);
            }
        };

        std::thread w1(run_worker, kA, kB, 0);
        std::thread w2(run_worker, kB, kC, 15);
        std::thread w3(run_worker, kC, kA, 35);
        w1.join();
        w2.join();
        w3.join();

        VORTEX_CHECK(deadlocks_3way.load() == 1);
        VORTEX_CHECK(commits_3way.load() == 2);
    }

    const auto st = tm.stats();
    VORTEX_CHECK(st.lock_timeouts >= 1);
    VORTEX_CHECK(st.deadlocks_detected >= 2);
    VORTEX_CHECK(st.active_key_locks == 0);

    fc.shutdown();
    std::cout << "[PASS] test_pessimistic_locking_deadlock_detection_and_timeout" << std::endl;
}

// ============================================================================
// Test 5: Atomic WAL Batch Codec, Durability & Torn-Tail Crash Recovery
// ============================================================================
void test_wal_batch_codec_durability_and_crash_recovery() {
    using namespace vortex;

    // 5A. Codec roundtrip & corruption validation.
    {
        TxnWalBatch orig;
        orig.txn_id = 42;
        orig.commit_sequence = 77;
        orig.ops.push_back(WriteBatchOp{1, 1000, EntryType::Put, "hello"});
        orig.ops.push_back(WriteBatchOp{1, 2000, EntryType::Delete, ""});
        orig.ops.push_back(WriteBatchOp{9, 3000, EntryType::Put, std::string(128, 'Z')});

        const auto bytes = encode_txn_wal_batch(orig);
        TxnWalBatch decoded;
        VORTEX_CHECK(decode_txn_wal_batch(bytes, decoded).ok());
        VORTEX_CHECK(decoded.txn_id == 42);
        VORTEX_CHECK(decoded.commit_sequence == 77);
        VORTEX_CHECK(decoded.ops.size() == 3);
        VORTEX_CHECK(decoded.ops[0].value == "hello");
        VORTEX_CHECK(decoded.ops[1].entry_type == EntryType::Delete);
        VORTEX_CHECK(decoded.ops[2].value == std::string(128, 'Z'));

        // Bad magic
        auto bad_magic = bytes;
        bad_magic[0] = 'X';
        VORTEX_CHECK(decode_txn_wal_batch(bad_magic, decoded).code() == StatusCode::Corruption);

        // Truncated
        VORTEX_CHECK(decode_txn_wal_batch(bytes.data(), 10, decoded).code() == StatusCode::Corruption);

        // Trailing garbage
        auto extra = bytes;
        extra.push_back(0xAA);
        VORTEX_CHECK(decode_txn_wal_batch(extra, decoded).code() == StatusCode::Corruption);
    }

    // 5B. Durable commit -> simulated crash with torn tail -> full automatic recovery.
    const auto dir = fresh_test_dir("wal_recovery");
    const auto wal_path = dir / "vortex_mvcc.wal";

    {
        FlushCoordinator fc;
        TransactionManagerOptions opts;
        opts.wal_path = wal_path;
        opts.sync_wal_on_commit = true;
        TransactionManager tm(&fc, nullptr, nullptr, opts);
        VORTEX_CHECK(tm.init_status().ok());

        Transaction t1 = tm.begin();
        VORTEX_CHECK(t1.put(5, 10, "tx1_a").ok());
        VORTEX_CHECK(t1.put(5, 20, "tx1_b").ok());
        VORTEX_CHECK(t1.commit().ok());

        // Rolled-back transaction must NOT appear in WAL.
        Transaction t_rb = tm.begin();
        VORTEX_CHECK(t_rb.put(5, 10, "rolled_back").ok());
        VORTEX_CHECK(t_rb.put(5, 99, "rolled_back_99").ok());
        VORTEX_CHECK(t_rb.rollback().ok());

        Transaction t2 = tm.begin();
        VORTEX_CHECK(t2.put(5, 20, "tx2_b_updated").ok());
        VORTEX_CHECK(t2.remove(5, 10).ok());
        VORTEX_CHECK(t2.put(5, 30, "tx2_c").ok());
        VORTEX_CHECK(t2.commit().ok());

        VORTEX_CHECK(tm.stats().wal_batches_written == 2);
        tm.close_wal();
        fc.shutdown();
    }

    // Simulate power failure mid-commit by appending partial torn WAL frame at tail.
    {
        std::ofstream corrupt_append(wal_path, std::ios::binary | std::ios::app);
        VORTEX_CHECK(corrupt_append.is_open());
        const uint8_t torn_bytes[13] = {
            0x64, 0x00, 0x00, 0x00, // length = 100 bytes (incomplete!)
            0xDE, 0xAD, 0xBE, 0xEF, // bogus checksum
            static_cast<uint8_t>(WalRecordType::Batch),
            'V', 'T', 'X', 'B'      // only 4 of 100 payload bytes written
        };
        corrupt_append.write(reinterpret_cast<const char*>(torn_bytes), sizeof(torn_bytes));
        corrupt_append.flush();
    }

    // Restart from cold memory (fresh FlushCoordinator + TransactionManager) with WAL replay.
    {
        FlushCoordinator fc_recovered;
        TransactionManagerOptions opts;
        opts.wal_path = wal_path;
        opts.auto_recover_wal = false; // Explicitly inspect WalRecoveryReport first.
        TransactionManager tm_recovered(&fc_recovered, nullptr, nullptr, opts);

        WalRecoveryReport report{};
        VORTEX_CHECK(tm_recovered.recover_from_wal(wal_path, &report).ok());
        VORTEX_CHECK(report.truncated);
        VORTEX_CHECK(report.valid_records_read == 2);
        VORTEX_CHECK(tm_recovered.stats().wal_batches_recovered == 2);
        VORTEX_CHECK(tm_recovered.published_sequence() == 2);

        Transaction verify = tm_recovered.begin_read_only();
        std::string val;
        VORTEX_CHECK(verify.get(5, 10, val).code() == StatusCode::NotFound); // Deleted in t2!
        VORTEX_CHECK(verify.get(5, 20, val).ok() && val == "tx2_b_updated");
        VORTEX_CHECK(verify.get(5, 30, val).ok() && val == "tx2_c");
        VORTEX_CHECK(verify.get(5, 99, val).code() == StatusCode::NotFound); // Rolled back!
        VORTEX_CHECK(verify.commit().ok());

        // New transaction after recovery receives strictly greater monotonic sequence (seq = 3).
        Transaction t3 = tm_recovered.begin();
        VORTEX_CHECK(t3.put(5, 40, "post_recovery_tx3").ok());
        VORTEX_CHECK(t3.commit().ok());
        VORTEX_CHECK(t3.commit_sequence() == 3);

        tm_recovered.close_wal();
        fc_recovered.shutdown();
    }

    // Second restart using automatic constructor recovery verifies t3 also survived.
    {
        FlushCoordinator fc_auto;
        TransactionManagerOptions opts;
        opts.wal_path = wal_path;
        opts.auto_recover_wal = true;
        TransactionManager tm_auto(&fc_auto, nullptr, nullptr, opts);
        VORTEX_CHECK(tm_auto.init_status().ok());
        VORTEX_CHECK(tm_auto.published_sequence() == 3);

        Transaction verify = tm_auto.begin_read_only();
        std::string val;
        VORTEX_CHECK(verify.get(5, 40, val).ok() && val == "post_recovery_tx3");
        VORTEX_CHECK(verify.commit().ok());

        tm_auto.close_wal();
        fc_auto.shutdown();
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_wal_batch_codec_durability_and_crash_recovery" << std::endl;
}

// ============================================================================
// Test 6: MVCC Compaction Garbage-Collection Watermark Protection
// ============================================================================
void test_compaction_mvcc_snapshot_gc_watermark() {
    using namespace vortex;

    const auto dir = fresh_test_dir("compaction_gc");

    CompactionOptions copts;
    copts.data_dir = dir;
    copts.strategy = CompactionStrategy::Levelled;
    copts.num_levels = 3;
    copts.l0_compaction_trigger = 2;
    copts.enable_background_compaction = false;
    copts.enable_trivial_move = false;
    CompactionEngine compaction(copts);

    FlushCoordinatorOptions fopts;
    fopts.max_memtable_bytes = 64 * 1024 * 1024;
    FlushCoordinator fc(fopts, compaction.make_flush_callback());

    QueryEngine qe(&fc, &compaction);
    TransactionManagerOptions tm_opts;
    tm_opts.register_compaction_watermark = true;
    TransactionManager tm(&fc, &compaction, &qe, tm_opts);

    // Idle watermark must be UINT64_MAX (unrestricted GC).
    VORTEX_CHECK(compaction.current_snapshot_watermark() ==
                 std::numeric_limits<uint64_t>::max());

    // Commit v1 (seq = 1) and flush to L0 SSTable.
    {
        Transaction t1 = tm.begin();
        VORTEX_CHECK(t1.put(77, 1000, "version_1").ok());
        VORTEX_CHECK(t1.commit().ok());
        VORTEX_CHECK(t1.commit_sequence() == 1);
    }
    VORTEX_CHECK(fc.freeze_active().ok());
    VORTEX_CHECK(fc.wait_for_flush().ok());

    // Pin an active MVCC snapshot at seq = 1!
    ManagedSnapshot snap_v1 = tm.acquire_snapshot();
    VORTEX_CHECK(snap_v1.sequence() == 1);
    VORTEX_CHECK(compaction.current_snapshot_watermark() == 1);

    // Commit v2 (seq = 2), Delete (seq = 3), and v4 (seq = 4), each flushed into separate L0 files.
    {
        Transaction t2 = tm.begin();
        VORTEX_CHECK(t2.put(77, 1000, "version_2").ok());
        VORTEX_CHECK(t2.commit().ok());
        VORTEX_CHECK(fc.freeze_active().ok());
        VORTEX_CHECK(fc.wait_for_flush().ok());

        Transaction t3 = tm.begin();
        VORTEX_CHECK(t3.remove(77, 1000).ok());
        VORTEX_CHECK(t3.commit().ok());
        VORTEX_CHECK(fc.freeze_active().ok());
        VORTEX_CHECK(fc.wait_for_flush().ok());

        Transaction t4 = tm.begin();
        VORTEX_CHECK(t4.put(77, 1000, "version_4").ok());
        VORTEX_CHECK(t4.commit().ok());
        VORTEX_CHECK(fc.freeze_active().ok());
        VORTEX_CHECK(fc.wait_for_flush().ok());
    }

    // Run full major compaction to bottommost level WHILE snap_v1 is active!
    VORTEX_CHECK(compaction.compact_all().ok());
    VORTEX_CHECK(compaction.verify_level_invariants());

    // Verify directly against compacted bottommost SSTables via fresh QueryEngine lookups
    // (NOT relying on snap_v1's cached old MemTable!) that ALL versions needed at >= 1 survived!
    std::string val;
    ReadOptions ro;
    ro.snapshot_sequence = 1;
    VORTEX_CHECK(qe.get(77, 1000, val, ro).ok() && val == "version_1");

    ro.snapshot_sequence = 2;
    VORTEX_CHECK(qe.get(77, 1000, val, ro).ok() && val == "version_2");

    ro.snapshot_sequence = 3;
    VORTEX_CHECK(qe.get(77, 1000, val, ro).code() == StatusCode::NotFound);

    ro.snapshot_sequence = 4;
    VORTEX_CHECK(qe.get(77, 1000, val, ro).ok() && val == "version_4");

    // Count total internal entries stored on bottommost SSTable(s) while snap_v1 is alive:
    // must be 4 (seq 4, seq 3 tombstone, seq 2, seq 1).
    {
        const LevelSnapshot ls = compaction.snapshot();
        uint64_t total_entries = 0;
        for (const auto& lvl : ls.levels) {
            for (const auto& f : lvl) {
                total_entries += f.entry_count;
            }
        }
        VORTEX_CHECK(total_entries == 4);
    }

    // Now release snap_v1 -> watermark returns to UINT64_MAX -> next compaction GCs old versions!
    snap_v1.release();
    VORTEX_CHECK(compaction.current_snapshot_watermark() ==
                 std::numeric_limits<uint64_t>::max());

    VORTEX_CHECK(compaction.compact_all().ok());
    {
        const LevelSnapshot ls = compaction.snapshot();
        uint64_t total_entries = 0;
        for (const auto& lvl : ls.levels) {
            for (const auto& f : lvl) {
                total_entries += f.entry_count;
            }
        }
        // Only the latest version (version_4) remains after MVCC GC!
        VORTEX_CHECK(total_entries == 1);
    }

    VORTEX_CHECK(qe.get(77, 1000, val).ok() && val == "version_4");

    fc.shutdown();
    compaction.shutdown();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_compaction_mvcc_snapshot_gc_watermark" << std::endl;
}

// ============================================================================
// Test 7: Concurrent MVCC Stress (Readers Never Block Writers + Zero Torn Reads)
// ============================================================================
void test_concurrent_mvcc_readers_never_block_writers_stress() {
    using namespace vortex;

    const auto dir = fresh_test_dir("concurrent_stress");

    CompactionOptions copts;
    copts.data_dir = dir;
    copts.strategy = CompactionStrategy::Levelled;
    copts.num_levels = 3;
    copts.l0_compaction_trigger = 3;
    copts.enable_background_compaction = true;
    CompactionEngine compaction(copts);

    FlushCoordinatorOptions fopts;
    fopts.max_memtable_bytes = 24 * 1024; // Frequent background MemTable flushes!
    fopts.max_immutable_queue = 16;
    FlushCoordinator fc(fopts, compaction.make_flush_callback());

    QueryEngine qe(&fc, &compaction);
    TransactionManager tm(&fc, &compaction, &qe);

    constexpr size_t kNumPairs = 6;
    constexpr int64_t kPairTotal = 1000;

    // Seed 6 account pairs: (pair_id, 0) + (pair_id, 1) == 1000 invariant.
    {
        Transaction init = tm.begin();
        for (size_t p = 0; p < kNumPairs; ++p) {
            VORTEX_CHECK(init.put(1000 + p, 0, "500").ok());
            VORTEX_CHECK(init.put(1000 + p, 1, "500").ok());
        }
        VORTEX_CHECK(init.commit().ok());
    }

    std::atomic<bool> writers_done{false};
    std::atomic<uint64_t> total_transfers_committed{0};
    std::atomic<uint64_t> total_reader_checks{0};
    std::atomic<uint64_t> torn_reads_detected{0};

    constexpr size_t kWriterThreads = 4;
    constexpr size_t kTransfersPerWriter = 45;
    constexpr size_t kReaderThreads = 4;

    std::vector<std::thread> writers;
    writers.reserve(kWriterThreads);
    for (size_t w = 0; w < kWriterThreads; ++w) {
        writers.emplace_back([&, w]() {
            uint64_t rng = 0x123456789ABCDEF0ULL ^ (w * 0x9E3779B97F4A7C15ULL);
            auto next_u64 = [&]() {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return rng * 0x2545F4914F6CDD1DULL;
            };

            TransactionOptions opts;
            opts.isolation = IsolationLevel::Serializable;
            opts.concurrency = ConcurrencyMode::Optimistic;

            for (size_t iter = 0; iter < kTransfersPerWriter; ++iter) {
                const size_t pair_id = static_cast<size_t>(next_u64() % kNumPairs);
                const int64_t delta = static_cast<int64_t>((next_u64() % 37) + 1);
                const uint64_t sid = 1000 + pair_id;

                Status st = tm.execute(
                    [&](Transaction& txn) -> Status {
                        std::string v0, v1;
                        Status s0 = txn.get(sid, 0, v0);
                        if (!s0.ok()) return s0;
                        Status s1 = txn.get(sid, 1, v1);
                        if (!s1.ok()) return s1;

                        int64_t a = parse_i64(v0);
                        int64_t b = parse_i64(v1);
                        if (a + b != kPairTotal) {
                            torn_reads_detected.fetch_add(1);
                            return Status::Corruption("Invariant broken inside writer!");
                        }
                        if (a >= delta) {
                            a -= delta;
                            b += delta;
                        } else {
                            b -= delta;
                            a += delta;
                        }
                        Status p0 = txn.put(sid, 0, std::to_string(a));
                        if (!p0.ok()) return p0;
                        return txn.put(sid, 1, std::to_string(b));
                    },
                    opts, /*max_retries=*/32);

                if (st.ok()) {
                    total_transfers_committed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    // Lock-free concurrent MVCC reader threads continuously verify pair sum == 1000.
    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);
    for (size_t r = 0; r < kReaderThreads; ++r) {
        readers.emplace_back([&, r]() {
            size_t round = 0;
            while (!writers_done.load(std::memory_order_acquire) || round < 20) {
                ++round;
                if ((round + r) % 2 == 0) {
                    Transaction ro = tm.begin_read_only();
                    for (size_t p = 0; p < kNumPairs; ++p) {
                        std::string v0, v1;
                        VORTEX_CHECK(ro.get(1000 + p, 0, v0).ok());
                        VORTEX_CHECK(ro.get(1000 + p, 1, v1).ok());
                        if (parse_i64(v0) + parse_i64(v1) != kPairTotal) {
                            torn_reads_detected.fetch_add(1);
                        }
                    }
                    VORTEX_CHECK(ro.commit().ok());
                } else {
                    ManagedSnapshot snap = tm.acquire_snapshot();
                    std::vector<QueryResult> rows;
                    VORTEX_CHECK(snap.scan(UserKey{1000, 0},
                                           UserKey{1000 + kNumPairs - 1, 1}, rows)
                                     .ok());
                    if (rows.size() != kNumPairs * 2) {
                        torn_reads_detected.fetch_add(1);
                    } else {
                        for (size_t p = 0; p < kNumPairs; ++p) {
                            const int64_t a = parse_i64(rows[p * 2].value);
                            const int64_t b = parse_i64(rows[p * 2 + 1].value);
                            if (a + b != kPairTotal) {
                                torn_reads_detected.fetch_add(1);
                            }
                        }
                    }
                }
                total_reader_checks.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& th : writers) {
        th.join();
    }
    writers_done.store(true, std::memory_order_release);
    for (auto& th : readers) {
        th.join();
    }

    VORTEX_CHECK(fc.wait_for_flush().ok());
    VORTEX_CHECK(compaction.wait_for_idle().ok());

    VORTEX_CHECK(torn_reads_detected.load() == 0);
    VORTEX_CHECK(total_transfers_committed.load() >= kWriterThreads * kTransfersPerWriter / 2);
    VORTEX_CHECK(total_reader_checks.load() >= kReaderThreads * 20);

    // Final post-compaction audit of every account pair invariant.
    {
        Transaction final_ro = tm.begin_read_only();
        for (size_t p = 0; p < kNumPairs; ++p) {
            std::string v0, v1;
            VORTEX_CHECK(final_ro.get(1000 + p, 0, v0).ok());
            VORTEX_CHECK(final_ro.get(1000 + p, 1, v1).ok());
            VORTEX_CHECK(parse_i64(v0) + parse_i64(v1) == kPairTotal);
        }
        VORTEX_CHECK(final_ro.commit().ok());
    }

    const auto st = tm.stats();
    VORTEX_CHECK(st.active_transactions == 0);
    VORTEX_CHECK(st.active_snapshots == 0);
    VORTEX_CHECK(st.published_sequence >= 1 + total_transfers_committed.load());

    fc.shutdown();
    compaction.shutdown();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "[PASS] test_concurrent_mvcc_readers_never_block_writers_stress"
              << " (committed=" << total_transfers_committed.load()
              << ", reader_snapshots=" << total_reader_checks.load()
              << ", conflicts=" << (st.write_write_conflicts + st.read_write_conflicts)
              << ", published_seq=" << st.published_sequence << ")" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== VortexDB Day 22: ACID Transaction Manager (MVCC) Test Suite ==="
              << std::endl;

    test_acid_atomicity_ryow_and_savepoints();
    test_mvcc_snapshot_isolation_and_read_committed();
    test_serializable_ssi_write_skew_and_phantoms();
    test_pessimistic_locking_deadlock_detection_and_timeout();
    test_wal_batch_codec_durability_and_crash_recovery();
    test_compaction_mvcc_snapshot_gc_watermark();
    test_concurrent_mvcc_readers_never_block_writers_stress();

    std::cout << "=== All 7 Day 22 ACID MVCC Tests PASSED ===" << std::endl;
    return 0;
}
