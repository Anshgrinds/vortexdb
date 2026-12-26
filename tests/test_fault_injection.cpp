#include "vortex/fault_injection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace vortex;

namespace {

#define VORTEX_CHECK(cond)                                                              \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                       \
                      << " assertion failed: " #cond << std::endl;                      \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

std::filesystem::path make_temp_dir(const std::string& tag) {
    static uint64_t counter = 0;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() /
                     ("vortex_d27_" + tag + "_" + std::to_string(now % 100000000LL) + "_" +
                      std::to_string(++counter));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::filesystem::path p) : path(std::move(p)) {}
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void copy_single_file(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::ifstream ifs(src, std::ios::binary);
    VORTEX_CHECK(ifs.is_open());
    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    VORTEX_CHECK(ofs.is_open());
    ofs << ifs.rdbuf();
    ofs.flush();
    VORTEX_CHECK(ofs.good());
}

// ============================================================================
// Test 1: Exhaustive 10-Mode WAL Fault Matrix & Automated Log Repair
// ============================================================================
void test_wal_fault_matrix_and_automated_repair() {
    TempDirGuard root(make_temp_dir("wal_matrix"));
    const auto base_wal = root.path / "base.wal";

    constexpr size_t kNumRecords = 20;
    {
        WalWriter writer;
        WalWriterOptions wopts;
        wopts.sync_on_write = false;
        wopts.buffer_size = 4096;
        wopts.append_existing = false;
        VORTEX_CHECK(writer.open(base_wal, wopts).ok());

        for (size_t i = 0; i < kNumRecords; ++i) {
            TxnWalBatch batch;
            batch.txn_id = i + 1;
            batch.commit_sequence = i + 1;
            WriteBatchOp op;
            op.series_id = 10 + (i % 4);
            op.timestamp = 1000 + static_cast<Timestamp>(i * 10);
            op.entry_type = EntryType::Put;
            op.value = "wal_payload_record_" + std::to_string(i) + "_0123456789ABCDEF";
            batch.ops.push_back(std::move(op));
            const auto encoded = encode_txn_wal_batch(batch);
            VORTEX_CHECK(writer.append(WalRecordType::Batch, encoded.data(), encoded.size()).ok());
        }
        VORTEX_CHECK(writer.sync().ok());
        writer.close();
    }

    // Baseline WAL must scrub 100% healthy.
    WalIntegrityReport base_rep;
    VORTEX_CHECK(IntegrityVerifier::verify_wal(base_wal, base_rep, true).ok());
    VORTEX_CHECK(base_rep.healthy);
    VORTEX_CHECK(base_rep.valid_records == kNumRecords);
    VORTEX_CHECK(base_rep.valid_txn_batches == kNumRecords);
    VORTEX_CHECK(base_rep.max_commit_sequence == kNumRecords);
    VORTEX_CHECK(base_rep.monotonic_sequences);

    const std::array<WalFaultType, 10> all_faults = {
        WalFaultType::TruncateMidHeader,
        WalFaultType::TruncateMidPayload,
        WalFaultType::ZeroFillTail,
        WalFaultType::BitFlipHeaderLength,
        WalFaultType::BitFlipHeaderChecksum,
        WalFaultType::BitFlipRecordType,
        WalFaultType::BitFlipPayload,
        WalFaultType::PhantomGarbageTail,
        WalFaultType::CorruptMidLogRecord,
        WalFaultType::TornMultiRecordTail
    };

    ChaosRng rng(0x2701ULL);
    for (size_t fi = 0; fi < all_faults.size(); ++fi) {
        const WalFaultType ft = all_faults[fi];
        const auto test_wal = root.path / ("case_" + std::to_string(fi) + ".wal");
        copy_single_file(base_wal, test_wal);

        FaultInjectionRecord frec;
        VORTEX_CHECK(FaultInjector::inject_wal_fault(test_wal, ft, rng, &frec).ok());
        VORTEX_CHECK(!frec.fault_name.empty());
        VORTEX_CHECK(frec.bytes_affected > 0);

        // Read-only integrity scrub must detect corruption without modifying the file.
        WalIntegrityReport dirty_rep;
        VORTEX_CHECK(IntegrityVerifier::verify_wal(test_wal, dirty_rep, true).ok());
        VORTEX_CHECK(!dirty_rep.healthy);
        VORTEX_CHECK(dirty_rep.corrupt_tail_bytes > 0);

        // Automated repair must truncate back to the exact clean prefix.
        WalReaderOptions ropts;
        ropts.recovery_mode = WalRecoveryMode::TruncateCorrupted;
        ropts.verify_checksums = true;
        WalRecoveryReport rec_rep{};
        VORTEX_CHECK(WalReader::recover_and_repair(test_wal, ropts, rec_rep).ok());
        VORTEX_CHECK(rec_rep.truncated);

        const size_t expected_surviving =
            (ft == WalFaultType::ZeroFillTail ||
             ft == WalFaultType::PhantomGarbageTail ||
             ft == WalFaultType::TornMultiRecordTail)
                ? kNumRecords
                : (ft == WalFaultType::CorruptMidLogRecord ? (kNumRecords / 2)
                                                           : (kNumRecords - 1));
        VORTEX_CHECK(rec_rep.valid_records_read == expected_surviving);

        // Post-repair scrub must report 100% healthy.
        WalIntegrityReport clean_rep;
        VORTEX_CHECK(IntegrityVerifier::verify_wal(test_wal, clean_rep, true).ok());
        VORTEX_CHECK(clean_rep.healthy);
        VORTEX_CHECK(clean_rep.valid_records == expected_surviving);
        VORTEX_CHECK(clean_rep.corrupt_tail_bytes == 0);
    }

    // Also test a CRC-valid WalRecordType::Batch containing a malformed inner TxnWalBatch payload.
    const auto inner_bad_dir = root.path / "inner_bad_db";
    std::filesystem::create_directories(inner_bad_dir);
    const auto inner_wal = inner_bad_dir / "vortex.wal";
    copy_single_file(base_wal, inner_wal);
    {
        WalWriter w;
        WalWriterOptions wopts;
        wopts.append_existing = true;
        VORTEX_CHECK(w.open(inner_wal, wopts).ok());
        const std::string bad_inner = "NOT_A_VALID_VTXB_BATCH_PAYLOAD";
        VORTEX_CHECK(w.append(WalRecordType::Batch, bad_inner).ok());
        VORTEX_CHECK(w.sync().ok());
        w.close();
    }
    WalIntegrityReport inner_rep;
    VORTEX_CHECK(IntegrityVerifier::verify_wal(inner_wal, inner_rep, true).ok());
    VORTEX_CHECK(!inner_rep.healthy);
    VORTEX_CHECK(inner_rep.valid_txn_batches == kNumRecords);

    DisasterRecoveryOptions dropts;
    dropts.verify_reopen = false;
    DisasterRecoveryReport dr_rep;
    VORTEX_CHECK(DisasterRecoveryManager::recover_database(inner_bad_dir, dropts, dr_rep).ok());
    VORTEX_CHECK(dr_rep.wal_repaired);
    VORTEX_CHECK(dr_rep.wal_valid_records == kNumRecords);
    VORTEX_CHECK(dr_rep.wal_truncated_bytes > 0);

    std::cout << "  [PASS] test_wal_fault_matrix_and_automated_repair (10/10 WAL fault modes + malformed batch)\n";
}

// ============================================================================
// Test 2: SSTable Layout Inspector, Deep Scrubber & All 12 Corruption Modes
// ============================================================================
void test_sstable_layout_deep_scrub_and_all_12_fault_modes() {
    TempDirGuard root(make_temp_dir("sst_matrix"));
    const auto base_sst = root.path / "L0_000001.sst";

    // Build a multi-block, multi-partition two-level SSTable with Bloom filter.
    constexpr size_t kEntries = 300;
    {
        SSTableOptions opts;
        opts.block_size = 256;
        opts.block_restart_interval = 4;
        opts.index_block_size = 128;
        opts.enable_two_level_index = true;
        opts.enable_bloom_filter = true;

        SSTableBuilder builder(base_sst, opts);
        VORTEX_CHECK(builder.open().ok());
        for (size_t i = 0; i < kEntries; ++i) {
            const MemTableKey mk(100ULL + (i / 100ULL), 1000ULL + static_cast<Timestamp>(i), i + 1);
            const std::string val =
                "telemetry_sensor_reading_" + std::to_string(i) + "_padding_data_block";
            VORTEX_CHECK(builder.add(mk, val, EntryType::Put).ok());
        }
        VORTEX_CHECK(builder.finish().ok());
    }

    SstableLayout layout;
    VORTEX_CHECK(FaultInjector::inspect_sstable_layout(base_sst, layout).ok());
    VORTEX_CHECK(layout.has_bloom);
    VORTEX_CHECK(layout.two_level_index);
    VORTEX_CHECK(layout.sub_index_handles.size() >= 2);
    VORTEX_CHECK(layout.data_block_handles.size() >= 10);

    SstableIntegrityReport clean_rep;
    VORTEX_CHECK(IntegrityVerifier::verify_sstable_deep(base_sst, clean_rep, true).ok());
    VORTEX_CHECK(clean_rep.healthy);
    VORTEX_CHECK(clean_rep.entries_verified == kEntries);
    VORTEX_CHECK(clean_rep.healthy_data_blocks == layout.data_block_handles.size());
    VORTEX_CHECK(clean_rep.corrupted_data_blocks == 0);

    const std::array<SstableFaultType, 12> all_sst_faults = {
        SstableFaultType::TruncateMidFooter,
        SstableFaultType::CorruptFooterMagic,
        SstableFaultType::CorruptFooterChecksum,
        SstableFaultType::CorruptFooterVersion,
        SstableFaultType::CorruptMetaIndexBlock,
        SstableFaultType::CorruptTopIndexBlock,
        SstableFaultType::CorruptSubIndexBlock,
        SstableFaultType::CorruptBloomFilterBlock,
        SstableFaultType::CorruptDataBlockPayload,
        SstableFaultType::CorruptDataBlockTrailer,
        SstableFaultType::TruncateMidDataBlock,
        SstableFaultType::ZeroOutSector
    };

    ChaosRng rng(0x2702ULL);
    for (size_t fi = 0; fi < all_sst_faults.size(); ++fi) {
        const SstableFaultType ft = all_sst_faults[fi];
        const auto corrupt_sst = root.path / ("corrupt_" + std::to_string(fi) + ".sst");
        copy_single_file(base_sst, corrupt_sst);

        const size_t target_idx =
            (ft == SstableFaultType::CorruptSubIndexBlock)
                ? (layout.sub_index_handles.size() / 2)
                : (layout.data_block_handles.size() / 2);

        FaultInjectionRecord frec;
        VORTEX_CHECK(FaultInjector::inject_sstable_fault(
                         corrupt_sst, ft, rng, &frec, target_idx)
                         .ok());
        VORTEX_CHECK(frec.bytes_affected > 0);

        SstableIntegrityReport dirty_rep;
        VORTEX_CHECK(IntegrityVerifier::verify_sstable_deep(corrupt_sst, dirty_rep, true).ok());
        VORTEX_CHECK(!dirty_rep.healthy);

        // Specifically verify middle-block corruption catches BOTH deep scrub AND full scan!
        if (ft == SstableFaultType::CorruptDataBlockPayload ||
            ft == SstableFaultType::CorruptDataBlockTrailer ||
            ft == SstableFaultType::ZeroOutSector) {
            VORTEX_CHECK(dirty_rep.corrupted_data_blocks == 1);
            VORTEX_CHECK(dirty_rep.corrupted_block_indices.size() == 1);
            VORTEX_CHECK(dirty_rep.corrupted_block_indices[0] == target_idx);
            VORTEX_CHECK(dirty_rep.healthy_data_blocks == layout.data_block_handles.size() - 1);

            std::unique_ptr<SSTableReader> reader;
            VORTEX_CHECK(SSTableReader::open(corrupt_sst, reader).ok());
            auto it = reader->new_iterator();
            for (it.seek_to_first(); it.valid(); it.next()) {
            }
            VORTEX_CHECK(it.status().code() == StatusCode::Corruption);
        }
    }

    std::cout << "  [PASS] test_sstable_layout_deep_scrub_and_all_12_fault_modes (12/12 SSTable fault modes, "
              << layout.data_block_handles.size() << " blocks, "
              << layout.sub_index_handles.size() << " L2 partitions)\n";
}

// ============================================================================
// Test 3: Block-Level SSTable Salvage & 100% Lossless WAL Backfill Recovery
// ============================================================================
void test_block_level_sstable_salvage_and_lossless_wal_backfill() {
    TempDirGuard root(make_temp_dir("dr_salvage"));
    const auto live_dir = root.path / "live_db";

    auto make_opts = [](const std::filesystem::path& dir) {
        VortexDBOptions opts;
        opts.data_dir = dir;
        opts.in_memory = false;
        opts.create_if_missing = true;
        opts.flush_on_close = false;
        opts.flush_options.max_memtable_bytes = 64 * 1024;
        opts.compaction_options.enable_background_compaction = false;
        opts.compaction_options.sstable_options.block_size = 256;
        opts.compaction_options.sstable_options.index_block_size = 256;
        opts.enable_wal = true;
        opts.transaction_options.sync_wal_on_commit = true;
        opts.transaction_options.auto_recover_wal = true;
        return opts;
    };

    std::map<UserKey, std::string> expected;
    const auto crash_a = root.path / "crash_salvage_no_wal";
    const auto crash_b = root.path / "crash_lossless_wal_backfill";

    {
        auto db_res = VortexDB::open(make_opts(live_dir));
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        // Batch 1 -> flushed to L0_000001.sst (80 entries across multiple 256B data blocks)
        for (uint64_t i = 0; i < 80; ++i) {
            const UserKey k{1, 1000 + i};
            const std::string v = "batch1_sensor_metric_" + std::to_string(i) + "_abcdefghijkl";
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            expected[k] = v;
        }
        VORTEX_CHECK(db->flush(true).ok());

        // Batch 2 -> flushed to L0_000002.sst (80 entries)
        for (uint64_t i = 0; i < 80; ++i) {
            const UserKey k{2, 2000 + i};
            const std::string v = "batch2_sensor_metric_" + std::to_string(i) + "_mnopqrstuvwx";
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            expected[k] = v;
        }
        VORTEX_CHECK(db->flush(true).ok());

        // Batch 3 -> committed in WAL + active MemTable ONLY (NOT flushed!)
        for (uint64_t i = 0; i < 20; ++i) {
            const UserKey k{3, 3000 + i};
            const std::string v = "batch3_unflushed_wal_only_" + std::to_string(i);
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            expected[k] = v;
        }

        // Capture two independent sudden-power-loss snapshots while DB is still open.
        ChaosRng snap_rng(0x2703AULL);
        PowerLossOptions clean_pl;
        VORTEX_CHECK(
            PowerLossSimulator::capture_crash_snapshot(live_dir, crash_a, clean_pl, snap_rng).ok());
        VORTEX_CHECK(
            PowerLossSimulator::capture_crash_snapshot(live_dir, crash_b, clean_pl, snap_rng).ok());
        VORTEX_CHECK(db->close().ok());
    }

    // --- Scenario 3A: Partial SSTable block salvage WITHOUT WAL (WAL removed/rotated) ---
    {
        ChaosRng rng(0x27031ULL);
        std::error_code ec;
        std::filesystem::remove(crash_a / "vortex.wal", ec);

        const auto sst1 = crash_a / "sstables" / "L0_000001.sst";
        SstableLayout l1;
        VORTEX_CHECK(FaultInjector::inspect_sstable_layout(sst1, l1).ok());
        VORTEX_CHECK(l1.data_block_handles.size() >= 4);

        const size_t victim_block = l1.data_block_handles.size() / 2;
        VORTEX_CHECK(FaultInjector::inject_sstable_fault(
                         sst1, SstableFaultType::ZeroOutSector, rng, nullptr, victim_block)
                         .ok());

        DisasterRecoveryOptions dropts;
        dropts.sstable_policy = SstableRecoveryPolicy::SalvageAndQuarantine;
        dropts.merge_wal_into_salvaged_sstables = true;
        dropts.verify_reopen = true;
        dropts.use_custom_reopen_options = true;
        dropts.reopen_options = make_opts(crash_a);

        DisasterRecoveryReport dr_rep;
        VORTEX_CHECK(DisasterRecoveryManager::recover_database(crash_a, dropts, dr_rep).ok());
        VORTEX_CHECK(dr_rep.recovered);
        VORTEX_CHECK(dr_rep.sstables_verified_healthy == 1);
        VORTEX_CHECK(dr_rep.sstables_salvaged == 1);
        VORTEX_CHECK(dr_rep.sstable_actions.size() == 1);
        VORTEX_CHECK(dr_rep.sstable_actions[0].salvaged);
        VORTEX_CHECK(dr_rep.sstable_actions[0].blocks_lost == 1);
        VORTEX_CHECK(dr_rep.sstable_actions[0].blocks_salvaged == l1.data_block_handles.size() - 1);
        VORTEX_CHECK(dr_rep.sstable_actions[0].entries_salvaged > 40);
        VORTEX_CHECK(std::filesystem::exists(dr_rep.sstable_actions[0].quarantined_path));

        // Reopen salvaged DB and verify every readable key matches oracle and zero Corruption occurs.
        auto rdb_res = VortexDB::open(make_opts(crash_a));
        VORTEX_CHECK(rdb_res.ok());
        auto rdb = std::move(rdb_res.value());
        auto scan_res = rdb->scan().execute();
        VORTEX_CHECK(scan_res.ok());
        VORTEX_CHECK(scan_res.value().size() == 80 + dr_rep.sstable_actions[0].entries_salvaged);
        for (const auto& row : scan_res.value()) {
            const UserKey uk{row.series_id, row.timestamp};
            VORTEX_CHECK(expected.count(uk) == 1);
            VORTEX_CHECK(expected[uk] == row.value);
        }
        VORTEX_CHECK(rdb->close().ok());
    }

    // --- Scenario 3B: Combined middle-block corruption + destroyed footer + torn WAL + temps -> 100% LOSSLESS ---
    {
        ChaosRng rng(0x27032ULL);
        const auto sst1 = crash_b / "sstables" / "L0_000001.sst";
        const auto sst2 = crash_b / "sstables" / "L0_000002.sst";
        const auto wal_b = crash_b / "vortex.wal";

        // 1. Corrupt middle data block in L0_000001.sst
        VORTEX_CHECK(FaultInjector::inject_sstable_fault(
                         sst1, SstableFaultType::CorruptDataBlockPayload, rng, nullptr, 2)
                         .ok());
        // 2. Destroy footer magic in L0_000002.sst (unparseable -> must be quarantined!)
        VORTEX_CHECK(FaultInjector::inject_sstable_fault(
                         sst2, SstableFaultType::CorruptFooterMagic, rng)
                         .ok());
        // 3. Append a torn multi-key uncommitted batch to WAL
        TxnWalBatch torn;
        torn.txn_id = 888888ULL;
        torn.commit_sequence = 888888ULL;
        for (uint64_t j = 0; j < 4; ++j) {
            torn.ops.push_back(WriteBatchOp{999ULL, 9000 + j, EntryType::Put, "TORN_LEAK"});
        }
        VORTEX_CHECK(FaultInjector::inject_wal_fault(
                         wal_b, WalFaultType::TornMultiRecordTail, rng, nullptr, std::nullopt, &torn)
                         .ok());
        // 4. Inject 4 orphan temp files
        VORTEX_CHECK(FaultInjector::inject_orphan_temp_files(crash_b, rng).ok());

        // Directory scrub must detect all anomalies.
        DatabaseIntegrityReport scrub;
        VORTEX_CHECK(IntegrityVerifier::verify_database_directory(crash_b, scrub).ok());
        VORTEX_CHECK(!scrub.healthy());
        VORTEX_CHECK(!scrub.wal.healthy);
        VORTEX_CHECK(scrub.corrupted_sstable_count() == 2);
        VORTEX_CHECK(scrub.orphan_temp_files.size() == 4);
        VORTEX_CHECK(!format_integrity_report(scrub).empty());

        // FailFast policy must abort cleanly on corrupted SSTables.
        DisasterRecoveryOptions ff_opts;
        ff_opts.sstable_policy = SstableRecoveryPolicy::FailFast;
        ff_opts.repair_wal = false;
        ff_opts.clean_orphan_temp_files = false;
        DisasterRecoveryReport ff_rep;
        VORTEX_CHECK(DisasterRecoveryManager::recover_database(crash_b, ff_opts, ff_rep).code() ==
                     StatusCode::Corruption);

        // Full SalvageAndQuarantine + WAL backfill must achieve 100% zero data loss!
        DisasterRecoveryOptions dropts;
        dropts.sstable_policy = SstableRecoveryPolicy::SalvageAndQuarantine;
        dropts.merge_wal_into_salvaged_sstables = true;
        dropts.verify_reopen = true;
        dropts.use_custom_reopen_options = true;
        dropts.reopen_options = make_opts(crash_b);

        DisasterRecoveryReport dr_rep;
        VORTEX_CHECK(DisasterRecoveryManager::recover_database(crash_b, dropts, dr_rep).ok());
        VORTEX_CHECK(dr_rep.recovered);
        VORTEX_CHECK(dr_rep.reopen_verified);
        VORTEX_CHECK(dr_rep.orphan_temps_removed == 4);
        VORTEX_CHECK(dr_rep.wal_repaired);
        VORTEX_CHECK(dr_rep.wal_truncated_bytes > 0);
        VORTEX_CHECK(dr_rep.sstables_salvaged == 1);
        VORTEX_CHECK(dr_rep.sstables_quarantined == 1);
        VORTEX_CHECK(dr_rep.entries_restored_from_wal_backfill > 0);
        VORTEX_CHECK(!format_recovery_report(dr_rep).empty());

        // Verify post-recovery scrub is 100% healthy!
        DatabaseIntegrityReport post_scrub;
        VORTEX_CHECK(IntegrityVerifier::verify_database_directory(crash_b, post_scrub).ok());
        VORTEX_CHECK(post_scrub.healthy());

        // Reopen and verify ALL 180 committed keys survived byte-for-byte with 0 torn leaks!
        auto rdb_res = VortexDB::open(make_opts(crash_b));
        VORTEX_CHECK(rdb_res.ok());
        auto rdb = std::move(rdb_res.value());
        for (const auto& [uk, val] : expected) {
            auto g = rdb->get(uk.series_id, uk.timestamp);
            VORTEX_CHECK(g.ok());
            VORTEX_CHECK(g.value() == val);
        }
        for (uint64_t j = 0; j < 4; ++j) {
            VORTEX_CHECK(rdb->get(999ULL, 9000 + j).code() == StatusCode::NotFound);
        }
        VORTEX_CHECK(rdb->close().ok());
    }

    std::cout << "  [PASS] test_block_level_sstable_salvage_and_lossless_wal_backfill (180/180 lossless recovery)\n";
}

// ============================================================================
// Test 4: Simulated Sudden Power Loss, Unflushed MemTable Replay & ACID Atomicity
// ============================================================================
void test_sudden_power_loss_unflushed_memtable_and_acid_atomicity() {
    TempDirGuard root(make_temp_dir("power_loss"));
    const auto live_dir = root.path / "live";
    const auto crash_dir = root.path / "crash_1";
    const auto crash_dir_2 = root.path / "crash_2";

    auto make_opts = [](const std::filesystem::path& dir) {
        VortexDBOptions opts;
        opts.data_dir = dir;
        opts.in_memory = false;
        opts.create_if_missing = true;
        opts.flush_on_close = false;
        opts.compaction_options.enable_background_compaction = false;
        opts.enable_wal = true;
        opts.transaction_options.sync_wal_on_commit = true;
        opts.transaction_options.auto_recover_wal = true;
        return opts;
    };

    std::map<UserKey, std::string> oracle;
    std::set<UserKey> deleted_keys;
    std::vector<UserKey> forbidden_keys;

    // Power-loss Generation 1: live DB never closes before crash snapshot!
    {
        auto db_res = VortexDB::open(make_opts(live_dir));
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        // 1. 30 keys flushed to L0 SSTable
        for (uint64_t i = 0; i < 30; ++i) {
            const UserKey k{1, 100 + i};
            const std::string v = "flushed_v1_" + std::to_string(i);
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            oracle[k] = v;
        }
        VORTEX_CHECK(db->flush(true).ok());

        // 2. 25 brand-new keys committed to WAL + MemTable ONLY (never flushed!)
        for (uint64_t i = 0; i < 25; ++i) {
            const UserKey k{2, 200 + i};
            const std::string v = "memtable_only_" + std::to_string(i);
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            oracle[k] = v;
        }

        // 3. Overwrite 10 flushed keys & delete 8 flushed keys in MemTable + WAL
        for (uint64_t i = 0; i < 10; ++i) {
            const UserKey k{1, 100 + i};
            const std::string v = "updated_in_wal_" + std::to_string(i);
            VORTEX_CHECK(db->put(k.series_id, k.timestamp, v, true).ok());
            oracle[k] = v;
        }
        for (uint64_t i = 10; i < 18; ++i) {
            const UserKey k{1, 100 + i};
            VORTEX_CHECK(db->remove(k.series_id, k.timestamp, true).ok());
            oracle.erase(k);
            deleted_keys.insert(k);
        }

        // 4. Atomic multi-key ACID transaction with rolled-back savepoint
        {
            auto tres = db->transaction().serializable().sync_wal(true).begin();
            VORTEX_CHECK(tres.ok());
            Transaction txn = std::move(tres.value());
            for (uint64_t i = 0; i < 5; ++i) {
                const UserKey k{3, 300 + i};
                VORTEX_CHECK(txn.put(k, "acid_committed_" + std::to_string(i)).ok());
                oracle[k] = "acid_committed_" + std::to_string(i);
            }
            VORTEX_CHECK(txn.set_savepoint("before_bad_writes").ok());
            for (uint64_t i = 0; i < 3; ++i) {
                const UserKey k{3, 900 + i};
                VORTEX_CHECK(txn.put(k, "SAVEPOINT_SHOULD_NOT_EXIST").ok());
                forbidden_keys.push_back(k);
            }
            VORTEX_CHECK(txn.rollback_to_savepoint("before_bad_writes").ok());
            VORTEX_CHECK(txn.commit().ok());
        }

        // 5. Active UNCOMMITTED transaction held open when power fails!
        auto utres = db->transaction().snapshot_isolation().sync_wal(true).begin();
        VORTEX_CHECK(utres.ok());
        Transaction uncommitted = std::move(utres.value());
        for (uint64_t i = 0; i < 5; ++i) {
            const UserKey k{9, 900 + i};
            VORTEX_CHECK(uncommitted.put(k, "UNCOMMITTED_CRASH_LEAK").ok());
            forbidden_keys.push_back(k);
        }

        // 6. Simulate sudden power failure + half-written multi-key WAL batch + orphan .tmp files
        TxnWalBatch torn_tail;
        torn_tail.txn_id = 77777ULL;
        torn_tail.commit_sequence = db->published_sequence() + 1;
        for (uint64_t i = 0; i < 6; ++i) {
            const UserKey k{8, 800 + i};
            torn_tail.ops.push_back(WriteBatchOp{k.series_id, k.timestamp, EntryType::Put,
                                                 "HALF_WRITTEN_ATOMIC_TXN_" + std::to_string(i)});
            forbidden_keys.push_back(k);
        }

        PowerLossOptions pl;
        pl.wal_fault = WalFaultType::TornMultiRecordTail;
        pl.torn_tail_batch = torn_tail;
        pl.inject_orphan_temps = true;

        ChaosRng rng(0x2704ULL);
        PowerLossSnapshotReport srep;
        VORTEX_CHECK(
            PowerLossSimulator::capture_crash_snapshot(live_dir, crash_dir, pl, rng, &srep).ok());
        VORTEX_CHECK(srep.files_copied >= 2);
        VORTEX_CHECK(srep.injected_faults.size() >= 5);
    }

    // Reopen crash_dir DIRECTLY with VortexDB::open() (verifies built-in auto log replay & repair!)
    uint64_t seq_after_crash1 = 0;
    {
        auto rdb_res = VortexDB::open(make_opts(crash_dir));
        VORTEX_CHECK(rdb_res.ok());
        auto rdb = std::move(rdb_res.value());

        seq_after_crash1 = rdb->published_sequence();
        VORTEX_CHECK(seq_after_crash1 > 0);
        VORTEX_CHECK(rdb->stats().transactions.wal_batches_recovered > 0);

        for (const auto& [uk, val] : oracle) {
            auto g = rdb->get(uk.series_id, uk.timestamp);
            VORTEX_CHECK(g.ok());
            VORTEX_CHECK(g.value() == val);
        }
        for (const auto& dk : deleted_keys) {
            VORTEX_CHECK(rdb->get(dk.series_id, dk.timestamp).code() == StatusCode::NotFound);
        }
        for (const auto& fk : forbidden_keys) {
            VORTEX_CHECK(rdb->get(fk.series_id, fk.timestamp).code() == StatusCode::NotFound);
        }

        // Write post-recovery mutations, then trigger a SECOND sudden power loss!
        for (uint64_t i = 0; i < 10; ++i) {
            const UserKey k{4, 400 + i};
            const std::string v = "gen2_post_recovery_" + std::to_string(i);
            auto put_res = rdb->put(k.series_id, k.timestamp, v, true);
            VORTEX_CHECK(put_res.ok());
            VORTEX_CHECK(put_res.value() > seq_after_crash1);
            oracle[k] = v;
        }

        PowerLossOptions pl2;
        pl2.wal_fault = WalFaultType::ZeroFillTail;
        ChaosRng rng2(0x27042ULL);
        VORTEX_CHECK(
            PowerLossSimulator::capture_crash_snapshot(crash_dir, crash_dir_2, pl2, rng2).ok());
    }

    // Reopen Generation 2 crash snapshot and verify all Gen1 + Gen2 keys survived!
    {
        auto rdb2_res = VortexDB::open(make_opts(crash_dir_2));
        VORTEX_CHECK(rdb2_res.ok());
        auto rdb2 = std::move(rdb2_res.value());
        VORTEX_CHECK(rdb2->published_sequence() > seq_after_crash1);
        for (const auto& [uk, val] : oracle) {
            auto g = rdb2->get(uk.series_id, uk.timestamp);
            VORTEX_CHECK(g.ok());
            VORTEX_CHECK(g.value() == val);
        }
        VORTEX_CHECK(rdb2->close().ok());
    }

    std::cout << "  [PASS] test_sudden_power_loss_unflushed_memtable_and_acid_atomicity ("
              << oracle.size() << " live keys, " << forbidden_keys.size() << " uncommitted/torn blocked)\n";
}

// ============================================================================
// Test 5: Corrupted Vector Index & Metadata Disaster Recovery
// ============================================================================
void test_corrupted_vector_index_and_metadata_disaster_recovery() {
    TempDirGuard root(make_temp_dir("vector_dr"));
    const auto live_dir = root.path / "live_vec";
    const auto snap_meta_corrupt = root.path / "snap_meta_corrupt";
    const auto snap_hnsw_corrupt = root.path / "snap_hnsw_corrupt";

    auto make_vec_opts = [](const std::filesystem::path& dir) {
        return VortexDB::builder()
            .data_dir(dir)
            .with_vector_index(8, MetricType::L2Distance, VectorPrecision::FP32)
            .hnsw_params(8, 32, 16)
            .sync_wal_on_commit(true)
            .background_compaction(false)
            .options();
    };

    {
        auto db_res = VortexDB::open(make_vec_opts(live_dir));
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        for (uint64_t i = 1; i <= 30; ++i) {
            std::vector<float> emb(8, 0.0f);
            emb[i % 8] = 1.0f;
            emb[(i + 3) % 8] = static_cast<float>(i) * 0.05f;
            VORTEX_CHECK(db->vector(1000 + i)
                             .embedding(emb)
                             .series(50)
                             .timestamp(1000 + i * 10)
                             .tags(0x3ULL)
                             .also_store_metric(static_cast<double>(i) * 2.5, true)
                             .upsert()
                             .ok());
        }
        VORTEX_CHECK(db->checkpoint().ok());

        ChaosRng rng(0x2705ULL);
        PowerLossOptions pl_meta;
        pl_meta.corrupt_vector_meta = true;
        VORTEX_CHECK(PowerLossSimulator::capture_crash_snapshot(
                         live_dir, snap_meta_corrupt, pl_meta, rng)
                         .ok());

        PowerLossOptions pl_hnsw;
        pl_hnsw.corrupt_vector_index = true;
        VORTEX_CHECK(PowerLossSimulator::capture_crash_snapshot(
                         live_dir, snap_hnsw_corrupt, pl_hnsw, rng)
                         .ok());

        VORTEX_CHECK(db->close().ok());
    }

    // Scenario 5A: Corrupted vectors.vtxmeta only -> quarantine meta, preserve HNSW & LSM!
    {
        DatabaseIntegrityReport scrub;
        VORTEX_CHECK(IntegrityVerifier::verify_database_directory(snap_meta_corrupt, scrub).ok());
        VORTEX_CHECK(!scrub.healthy());
        VORTEX_CHECK(scrub.vectors.hnsw_present && scrub.vectors.hnsw_valid);
        VORTEX_CHECK(scrub.vectors.meta_present && !scrub.vectors.meta_valid);

        DisasterRecoveryOptions dropts;
        dropts.verify_reopen = true;
        DisasterRecoveryReport dr_rep;
        VORTEX_CHECK(
            DisasterRecoveryManager::recover_database(snap_meta_corrupt, dropts, dr_rep).ok());
        VORTEX_CHECK(dr_rep.recovered);
        VORTEX_CHECK(dr_rep.vector_artifacts_quarantined == 1);

        auto rdb_res = VortexDB::open(make_vec_opts(snap_meta_corrupt));
        VORTEX_CHECK(rdb_res.ok());
        auto rdb = std::move(rdb_res.value());
        VORTEX_CHECK(rdb->has_vector_index());
        VORTEX_CHECK(rdb->stats().vector_count == 30);
        for (uint64_t i = 1; i <= 30; ++i) {
            auto mv = rdb->get_f64(50, 1000 + i * 10);
            VORTEX_CHECK(mv.ok());
            VORTEX_CHECK(std::fabs(mv.value() - static_cast<double>(i) * 2.5) < 1e-9);
        }
        VORTEX_CHECK(rdb->close().ok());
    }

    // Scenario 5B: Corrupted vectors.vtxhnsw -> quarantine HNSW + orphaned meta, preserve all 30 LSM metrics!
    {
        DatabaseIntegrityReport scrub;
        VORTEX_CHECK(IntegrityVerifier::verify_database_directory(snap_hnsw_corrupt, scrub).ok());
        VORTEX_CHECK(!scrub.healthy());
        VORTEX_CHECK(scrub.vectors.hnsw_present && !scrub.vectors.hnsw_valid);

        DisasterRecoveryOptions dropts;
        dropts.verify_reopen = true;
        DisasterRecoveryReport dr_rep;
        VORTEX_CHECK(
            DisasterRecoveryManager::recover_database(snap_hnsw_corrupt, dropts, dr_rep).ok());
        VORTEX_CHECK(dr_rep.recovered);
        VORTEX_CHECK(dr_rep.vector_artifacts_quarantined == 2);

        auto rdb_res = VortexDB::open(make_vec_opts(snap_hnsw_corrupt));
        VORTEX_CHECK(rdb_res.ok());
        auto rdb = std::move(rdb_res.value());
        VORTEX_CHECK(rdb->has_vector_index()); // Fresh empty HNSW re-initialized cleanly!
        for (uint64_t i = 1; i <= 30; ++i) {
            auto mv = rdb->get_f64(50, 1000 + i * 10);
            VORTEX_CHECK(mv.ok());
            VORTEX_CHECK(std::fabs(mv.value() - static_cast<double>(i) * 2.5) < 1e-9);
        }
        VORTEX_CHECK(rdb->close().ok());
    }

    std::cout << "  [PASS] test_corrupted_vector_index_and_metadata_disaster_recovery (HNSW & meta quarantine)\n";
}

// ============================================================================
// Test 6: Seeded Multi-Generation Chaos Fuzzer (10 Power-Loss + WAL Crash Rounds)
// ============================================================================
void test_seeded_chaos_fuzzer_multi_generation_wal_and_power_loss() {
    TempDirGuard root(make_temp_dir("chaos_wal"));

    ChaosFuzzerConfig cfg;
    cfg.work_dir = root.path / "fuzz_run";
    cfg.seed = 0xD27F0221A1B2C3D4ULL;
    cfg.num_rounds = 10;
    cfg.ops_per_round = 70;
    cfg.num_series = 5;
    cfg.max_timestamp = 35;
    cfg.memtable_bytes = 2048;
    cfg.l0_compaction_trigger = 3;
    cfg.sync_wal_on_commit = true;
    cfg.inject_wal_faults = true;
    cfg.inject_orphan_temps = true;
    cfg.inject_sstable_faults = false;
    cfg.inject_uncommitted_txns = true;
    cfg.use_disaster_recovery = true;

    ChaosFuzzReport report;
    Status st = ChaosFuzzer::run(cfg, report);
    if (!st.ok()) {
        std::cerr << format_chaos_report(report) << std::endl;
        for (const auto& r : report.rounds) {
            if (!r.passed) {
                std::cerr << "  Round " << r.round_index << " failure: " << r.failure_detail
                          << std::endl;
            }
        }
    }
    VORTEX_CHECK(st.ok());
    VORTEX_CHECK(report.all_passed());
    VORTEX_CHECK(report.rounds_completed == 10);
    VORTEX_CHECK(report.rounds_passed == 10);
    VORTEX_CHECK(report.total_crashes_simulated == 10);
    VORTEX_CHECK(report.total_wal_repairs == 10);
    VORTEX_CHECK(report.total_orphan_temps_cleaned == 40);
    VORTEX_CHECK(report.total_mismatches == 0);
    VORTEX_CHECK(report.total_uncommitted_leaks == 0);
    VORTEX_CHECK(report.total_oracle_checks > 500);

    std::cout << "  [PASS] test_seeded_chaos_fuzzer_multi_generation_wal_and_power_loss ("
              << report.rounds_passed << " gens, " << report.total_ops_committed
              << " ops, " << report.total_faults_injected << " faults, "
              << report.total_oracle_checks << " oracle checks, 0 mismatches)\n";
}

// ============================================================================
// Test 7: Extreme Combined Disaster Chaos Fuzzer (Power Loss + WAL + SSTable + Vectors)
// ============================================================================
void test_seeded_chaos_fuzzer_combined_sstable_wal_and_vector_disasters() {
    TempDirGuard root(make_temp_dir("chaos_extreme"));

    ChaosFuzzerConfig cfg;
    cfg.work_dir = root.path / "fuzz_extreme";
    cfg.seed = 0xD27E4700CAFEBABEULL;
    cfg.num_rounds = 6;
    cfg.ops_per_round = 80;
    cfg.num_series = 4;
    cfg.max_timestamp = 30;
    cfg.memtable_bytes = 1536;
    cfg.l0_compaction_trigger = 3;
    cfg.sync_wal_on_commit = true;
    cfg.enable_vectors = true;
    cfg.vector_dims = 8;
    cfg.inject_wal_faults = true;
    cfg.inject_orphan_temps = true;
    cfg.inject_sstable_faults = true;
    cfg.inject_vector_faults = true;
    cfg.inject_uncommitted_txns = true;
    cfg.use_disaster_recovery = true;

    ChaosFuzzReport report;
    Status st = ChaosFuzzer::run(cfg, report);
    if (!st.ok()) {
        std::cerr << format_chaos_report(report) << std::endl;
        for (const auto& r : report.rounds) {
            if (!r.passed) {
                std::cerr << "  Round " << r.round_index << " failure: " << r.failure_detail
                          << std::endl;
            }
        }
    }
    VORTEX_CHECK(st.ok());
    VORTEX_CHECK(report.all_passed());
    VORTEX_CHECK(report.rounds_completed == 6);
    VORTEX_CHECK(report.rounds_passed == 6);
    VORTEX_CHECK(report.total_mismatches == 0);
    VORTEX_CHECK(report.total_uncommitted_leaks == 0);
    VORTEX_CHECK(report.total_wal_repairs == 6);
    VORTEX_CHECK(report.total_sstables_salvaged + report.total_sstables_quarantined > 0);
    VORTEX_CHECK(!format_chaos_report(report).empty());

    std::cout << "  [PASS] test_seeded_chaos_fuzzer_combined_sstable_wal_and_vector_disasters ("
              << report.rounds_passed << " extreme gens, salvaged="
              << report.total_sstables_salvaged << ", quarantined="
              << report.total_sstables_quarantined << ", oracle_checks="
              << report.total_oracle_checks << ", 0 mismatches)\n";
}

} // namespace

int main() {
    std::cout << "=======================================================\n";
    std::cout << " VortexDB Day 27: Fault-Injection & Disaster Recovery\n";
    std::cout << "=======================================================\n";

    test_wal_fault_matrix_and_automated_repair();
    test_sstable_layout_deep_scrub_and_all_12_fault_modes();
    test_block_level_sstable_salvage_and_lossless_wal_backfill();
    test_sudden_power_loss_unflushed_memtable_and_acid_atomicity();
    test_corrupted_vector_index_and_metadata_disaster_recovery();
    test_seeded_chaos_fuzzer_multi_generation_wal_and_power_loss();
    test_seeded_chaos_fuzzer_combined_sstable_wal_and_vector_disasters();

    std::cout << "=======================================================\n";
    std::cout << " [ALL PASSED] Day 27 Fault-Injection & DR Suite (7/7)\n";
    std::cout << "=======================================================\n";
    return 0;
}
