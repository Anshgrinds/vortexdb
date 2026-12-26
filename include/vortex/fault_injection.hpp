#pragma once

#include "bloom_filter.hpp"
#include "client.hpp"
#include "compaction.hpp"
#include "crc32c.hpp"
#include "hnsw.hpp"
#include "memtable.hpp"
#include "sstable.hpp"
#include "transaction.hpp"
#include "types.hpp"
#include "wal.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

// ============================================================================
// Day 27: Fault-Injection, Deep Integrity Scrubber & Disaster Recovery Engine
// ============================================================================

/**
 * @brief Deterministic SplitMix64 PRNG for reproducible chaos fuzzing & replay.
 */
class ChaosRng {
public:
    explicit ChaosRng(uint64_t seed = 0x564F525445583237ULL) noexcept
        : state_(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}

    [[nodiscard]] uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    [[nodiscard]] uint64_t next_range(uint64_t min_inclusive, uint64_t max_inclusive) noexcept {
        if (min_inclusive >= max_inclusive) {
            return min_inclusive;
        }
        const uint64_t span = max_inclusive - min_inclusive;
        if (span == (std::numeric_limits<uint64_t>::max)()) {
            return next_u64();
        }
        return min_inclusive + (next_u64() % (span + 1ULL));
    }

    [[nodiscard]] size_t next_index(size_t count) noexcept {
        return count == 0 ? 0 : static_cast<size_t>(next_u64() % static_cast<uint64_t>(count));
    }

    [[nodiscard]] double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] bool next_bool(double probability = 0.5) noexcept {
        return next_unit() < probability;
    }

    [[nodiscard]] uint64_t state() const noexcept { return state_; }

private:
    uint64_t state_;
};

// ============================================================================
// Fault Taxonomies & Structural Layout Descriptors
// ============================================================================

/**
 * @brief Simulated WAL crash & corruption fault modes.
 */
enum class WalFaultType : uint8_t {
    TruncateMidHeader = 0,      ///< Power loss mid-write of 9-byte WalRecordHeader (1..8B).
    TruncateMidPayload,         ///< Power loss mid-write of record payload.
    ZeroFillTail,               ///< Pre-allocated zero-filled tail sector (unwritten DMA block).
    BitFlipHeaderLength,        ///< Corrupt 4-byte length field in record header.
    BitFlipHeaderChecksum,      ///< Flip bit(s) in stored CRC32-C checksum field.
    BitFlipRecordType,          ///< Flip bit(s) in 1-byte WalRecordType field.
    BitFlipPayload,             ///< Flip bit(s) inside a WAL record payload.
    PhantomGarbageTail,         ///< Append unframed random bytes after the last valid record.
    CorruptMidLogRecord,        ///< Bitflip a record in the middle of the WAL (prefix recovery).
    TornMultiRecordTail         ///< Append a half-written atomic multi-key TxnWalBatch at EOF.
};

/**
 * @brief Simulated SSTable structural & media corruption fault modes.
 */
enum class SstableFaultType : uint8_t {
    TruncateMidFooter = 0,      ///< Truncate inside the 48-byte footer.
    CorruptFooterMagic,         ///< Corrupt "VTXSST01" magic bytes.
    CorruptFooterChecksum,      ///< Flip bit(s) in footer CRC32-C.
    CorruptFooterVersion,       ///< Mutate footer format version.
    CorruptMetaIndexBlock,      ///< Flip bit(s) inside the meta-index block.
    CorruptTopIndexBlock,       ///< Flip bit(s) inside the top-level index block.
    CorruptSubIndexBlock,       ///< Flip bit(s) inside a Level-2 sub-index partition block.
    CorruptBloomFilterBlock,    ///< Flip bit(s) inside the Bloom filter block.
    CorruptDataBlockPayload,    ///< Flip bit(s) inside a target data block's payload.
    CorruptDataBlockTrailer,    ///< Flip bit(s) in a data block's 5-byte compression+CRC trailer.
    TruncateMidDataBlock,       ///< Truncate the SSTable cleanly inside a data block.
    ZeroOutSector               ///< Zero a disk sector inside a data block (flash/HDD tear).
};

[[nodiscard]] const char* wal_fault_name(WalFaultType type) noexcept;
[[nodiscard]] const char* sstable_fault_name(SstableFaultType type) noexcept;

/**
 * @brief Audit trail record describing a single injected storage fault.
 */
struct FaultInjectionRecord {
    std::filesystem::path target_path;
    std::string fault_name;
    uint64_t byte_offset{0};
    uint64_t bytes_affected{0};
    uint64_t original_file_size{0};
    uint64_t resulting_file_size{0};
    std::string detail;
};

/**
 * @brief Physical block layout map parsed directly from an on-disk SSTable v1 file.
 */
struct SstableLayout {
    std::filesystem::path path;
    uint64_t file_size{0};
    uint64_t footer_offset{0};
    BlockHandle meta_handle{};
    BlockHandle index_handle{};
    BlockHandle bloom_handle{};
    bool has_bloom{false};
    bool two_level_index{false};
    std::vector<BlockHandle> sub_index_handles;
    std::vector<BlockHandle> data_block_handles;
    std::vector<std::string> data_block_last_keys;
    SSTableMetadata metadata{};
};

// ============================================================================
// Binary & Structural Fault Injector
// ============================================================================

/**
 * @brief Deterministic storage fault injector targeting WAL logs, SSTable internal
 *        regions, vector artifacts, and orphaned temporary files.
 */
class FaultInjector {
public:
    /**
     * @brief Parse the physical block layout of an on-disk SSTable v1 file.
     *        Validates footer, meta-index, and index blocks to enumerate every
     *        sub-index and data block handle for surgical fault injection or salvage.
     */
    [[nodiscard]] static Status inspect_sstable_layout(const std::filesystem::path& sst_path,
                                                       SstableLayout& out_layout);

    /**
     * @brief Inject a specific crash or corruption fault into a WAL file.
     * @param wal_path Target WAL file path.
     * @param type Fault mode to apply.
     * @param rng Deterministic RNG for bit/cut offsets.
     * @param out_record Optional audit record describing the mutation.
     * @param target_record_index Optional 0-based record index (default: last or mid record).
     * @param torn_batch Optional TxnWalBatch used when type == TornMultiRecordTail.
     */
    [[nodiscard]] static Status inject_wal_fault(
        const std::filesystem::path& wal_path,
        WalFaultType type,
        ChaosRng& rng,
        FaultInjectionRecord* out_record = nullptr,
        std::optional<size_t> target_record_index = std::nullopt,
        const TxnWalBatch* torn_batch = nullptr);

    /**
     * @brief Inject a targeted structural or media corruption fault into an SSTable file.
     * @param sst_path Target SSTable path.
     * @param type Structural fault mode to apply.
     * @param rng Deterministic RNG.
     * @param out_record Optional audit record.
     * @param target_block_index Optional 0-based data/sub-index block index.
     */
    [[nodiscard]] static Status inject_sstable_fault(
        const std::filesystem::path& sst_path,
        SstableFaultType type,
        ChaosRng& rng,
        FaultInjectionRecord* out_record = nullptr,
        std::optional<size_t> target_block_index = std::nullopt);

    /**
     * @brief Flip `num_flips` deterministic bits starting near `byte_offset`.
     */
    [[nodiscard]] static Status inject_bit_flips(const std::filesystem::path& file_path,
                                                 uint64_t byte_offset,
                                                 size_t num_flips,
                                                 ChaosRng& rng,
                                                 FaultInjectionRecord* out_record = nullptr);

    /**
     * @brief Truncate a file to `new_size` bytes.
     */
    [[nodiscard]] static Status truncate_file(const std::filesystem::path& file_path,
                                              uint64_t new_size,
                                              FaultInjectionRecord* out_record = nullptr);

    /**
     * @brief Append raw bytes to the end of a file.
     */
    [[nodiscard]] static Status append_bytes(const std::filesystem::path& file_path,
                                             std::span<const uint8_t> bytes,
                                             FaultInjectionRecord* out_record = nullptr);

    /**
     * @brief Zero-fill `[offset, offset + length)` inside an existing file.
     */
    [[nodiscard]] static Status zero_range(const std::filesystem::path& file_path,
                                           uint64_t offset,
                                           uint64_t length,
                                           FaultInjectionRecord* out_record = nullptr);

    /**
     * @brief Create realistic orphaned `.tmp` files simulating power loss mid-flush,
     *        mid-compaction, or mid-checkpoint inside a VortexDB directory.
     */
    [[nodiscard]] static Status inject_orphan_temp_files(
        const std::filesystem::path& data_dir,
        ChaosRng& rng,
        std::vector<FaultInjectionRecord>* out_records = nullptr);
};

// ============================================================================
// Sudden Power-Loss Simulator
// ============================================================================

/**
 * @brief Fault profile applied to a captured sudden-power-loss disk image.
 */
struct PowerLossOptions {
    /// Optional WAL fault applied to the captured crash image's vortex.wal.
    std::optional<WalFaultType> wal_fault{};
    /// Optional uncommitted multi-key batch appended partially to WAL (for TornMultiRecordTail).
    std::optional<TxnWalBatch> torn_tail_batch{};
    /// Optional byte count trimmed off the end of vortex.wal (simulating lost OS page cache).
    uint64_t drop_wal_tail_bytes{0};

    /// Optional SSTable fault injected into one SSTable in sstables/.
    std::optional<SstableFaultType> sstable_fault{};
    std::optional<size_t> sstable_target_index{};
    std::optional<size_t> sstable_block_index{};

    /// Corrupt persisted HNSW index or temporal metadata manifest if present.
    bool corrupt_vector_index{false};
    bool corrupt_vector_meta{false};

    /// Leave behind realistic half-written .tmp artifacts.
    bool inject_orphan_temps{false};
};

/**
 * @brief Telemetry returned by PowerLossSimulator::capture_crash_snapshot().
 */
struct PowerLossSnapshotReport {
    std::filesystem::path source_dir;
    std::filesystem::path crash_dir;
    size_t files_copied{0};
    uint64_t bytes_copied{0};
    std::vector<FaultInjectionRecord> injected_faults;
};

/**
 * @brief Simulates abrupt power failure on a live VortexDB directory by cloning raw
 *        on-disk state without invoking VortexDB::close() (dropping all unflushed
 *        in-memory MemTable state) and optionally injecting torn-write/media faults.
 */
class PowerLossSimulator {
public:
    [[nodiscard]] static Status capture_crash_snapshot(
        const std::filesystem::path& live_data_dir,
        const std::filesystem::path& crash_dir,
        const PowerLossOptions& options,
        ChaosRng& rng,
        PowerLossSnapshotReport* out_report = nullptr);
};

// ============================================================================
// Deep Integrity Scrubber & Verification Engine
// ============================================================================

/**
 * @brief Detailed integrity audit for a WAL file.
 */
struct WalIntegrityReport {
    std::filesystem::path path;
    bool exists{false};
    uint64_t file_size{0};
    bool healthy{true};
    size_t valid_records{0};
    size_t valid_txn_batches{0};
    uint64_t first_corrupt_offset{0};
    uint64_t corrupt_tail_bytes{0};
    uint64_t max_commit_sequence{0};
    bool monotonic_sequences{true};
    std::string error_message;
};

/**
 * @brief Block-by-block deep integrity audit for a single SSTable v1 file.
 */
struct SstableIntegrityReport {
    std::filesystem::path path;
    size_t level{0};
    uint64_t file_number{0};
    uint64_t file_size{0};
    bool healthy{false};

    bool footer_valid{false};
    bool meta_index_valid{false};
    bool top_index_valid{false};
    bool bloom_valid{true};

    size_t total_sub_index_blocks{0};
    size_t corrupted_sub_index_blocks{0};
    size_t total_data_blocks{0};
    size_t healthy_data_blocks{0};
    size_t corrupted_data_blocks{0};
    uint64_t entries_verified{0};
    std::vector<size_t> corrupted_block_indices;
    std::string error_message;
};

/**
 * @brief Integrity audit for persisted HNSW vector index & temporal metadata files.
 */
struct VectorIntegrityReport {
    bool hnsw_present{false};
    bool hnsw_valid{true};
    size_t hnsw_nodes{0};
    bool meta_present{false};
    bool meta_valid{true};
    size_t meta_entries{0};
    std::string error_message;
};

/**
 * @brief Directory-wide deep integrity scrub report across all VortexDB artifacts.
 */
struct DatabaseIntegrityReport {
    std::filesystem::path data_dir;
    bool manifest_present{false};
    WalIntegrityReport wal{};
    std::vector<SstableIntegrityReport> sstables;
    VectorIntegrityReport vectors{};
    std::vector<std::filesystem::path> orphan_temp_files;
    bool level_invariants_valid{true};
    std::string level_invariant_error;

    [[nodiscard]] size_t corrupted_sstable_count() const noexcept {
        size_t bad = 0;
        for (const auto& s : sstables) {
            if (!s.healthy) {
                ++bad;
            }
        }
        return bad;
    }

    [[nodiscard]] bool healthy() const noexcept {
        if (!wal.healthy) return false;
        if (corrupted_sstable_count() > 0) return false;
        if (!vectors.hnsw_valid || !vectors.meta_valid) return false;
        if (!orphan_temp_files.empty()) return false;
        if (!level_invariants_valid) return false;
        return true;
    }
};

/**
 * @brief Deep read-only scrubber verifying every byte, CRC32-C checksum, block
 *        restart array, sort order, WAL batch, vector artifact, and LSM invariant.
 */
class IntegrityVerifier {
public:
    [[nodiscard]] static Status verify_wal(const std::filesystem::path& wal_path,
                                           WalIntegrityReport& out_report,
                                           bool validate_txn_batches = true);

    [[nodiscard]] static Status verify_sstable_deep(const std::filesystem::path& sst_path,
                                                    SstableIntegrityReport& out_report,
                                                    bool verify_checksums = true);

    [[nodiscard]] static Status verify_vector_meta(const std::filesystem::path& meta_path,
                                                   size_t* out_entry_count = nullptr);

    [[nodiscard]] static Status verify_database_directory(
        const std::filesystem::path& data_dir,
        DatabaseIntegrityReport& out_report,
        CompactionStrategy strategy = CompactionStrategy::Levelled);
};

[[nodiscard]] std::string format_integrity_report(const DatabaseIntegrityReport& report);

// ============================================================================
// Automated Disaster Recovery & Block-Level Salvage Engine
// ============================================================================

/**
 * @brief Policy governing corrupted SSTables encountered during disaster recovery.
 */
enum class SstableRecoveryPolicy : uint8_t {
    FailFast = 0,           ///< Abort recovery immediately if any SSTable fails deep scrub.
    QuarantineOnly,         ///< Move corrupted SSTables into quarantine/ and rely on WAL replay.
    SalvageAndQuarantine    ///< Salvage every intact data block into a replacement SSTable,
                            ///< quarantine the damaged file, and backfill lost keys from WAL.
};

/**
 * @brief Configuration for DisasterRecoveryManager::recover_database().
 */
struct DisasterRecoveryOptions {
    bool clean_orphan_temp_files{true};
    bool repair_wal{true};
    SstableRecoveryPolicy sstable_policy{SstableRecoveryPolicy::SalvageAndQuarantine};
    bool merge_wal_into_salvaged_sstables{true};
    bool quarantine_corrupted_vectors{true};
    bool verify_reopen{true};
    std::string quarantine_subdir{"quarantine"};
    CompactionStrategy compaction_strategy{CompactionStrategy::Levelled};
    VortexDBOptions reopen_options{};
    bool use_custom_reopen_options{false};
};

/**
 * @brief Per-SSTable salvage/quarantine action record.
 */
struct SalvagedSstableReport {
    std::filesystem::path original_path;
    std::filesystem::path quarantined_path;
    std::filesystem::path rebuilt_path;
    bool salvaged{false};
    bool quarantined{false};
    size_t blocks_salvaged{0};
    size_t blocks_lost{0};
    uint64_t entries_salvaged{0};
    std::string reason;
};

/**
 * @brief Complete outcome report for an automated disaster recovery pass.
 */
struct DisasterRecoveryReport {
    std::filesystem::path data_dir;
    bool recovered{false};

    size_t orphan_temps_removed{0};
    bool wal_repaired{false};
    size_t wal_valid_records{0};
    uint64_t wal_truncated_bytes{0};
    uint64_t wal_batches_replayed{0};
    uint64_t entries_restored_from_wal_backfill{0};

    size_t sstables_verified_healthy{0};
    size_t sstables_salvaged{0};
    size_t sstables_quarantined{0};
    std::vector<SalvagedSstableReport> sstable_actions;

    size_t vector_artifacts_quarantined{0};
    uint64_t recovered_published_sequence{0};
    size_t recovered_sstable_count{0};
    bool reopen_verified{false};
    std::string summary_message;
};

/**
 * @brief Automated Disaster Recovery coordinator repairing torn WALs, cleaning
 *        orphan temp files, salvaging intact data blocks from corrupted SSTables,
 *        backfilling lost keys from WAL history, quarantining damaged artifacts,
 *        and verifying clean database reopen + log replay.
 */
class DisasterRecoveryManager {
public:
    /**
     * @brief Extract all CRC32-C-verified data blocks from a partially damaged SSTable
     *        and rebuild a verified replacement SSTable at `rebuilt_path`.
     */
    [[nodiscard]] static Status salvage_sstable(
        const std::filesystem::path& corrupted_sst_path,
        const std::filesystem::path& rebuilt_sst_path,
        SalvagedSstableReport& out_action,
        const SSTableOptions& sstable_options = {});

    /**
     * @brief Execute an end-to-end automated disaster recovery workflow on `data_dir`.
     */
    [[nodiscard]] static Status recover_database(
        const std::filesystem::path& data_dir,
        const DisasterRecoveryOptions& options,
        DisasterRecoveryReport& out_report);
};

[[nodiscard]] std::string format_recovery_report(const DisasterRecoveryReport& report);

// ============================================================================
// Stateful Seeded Chaos Fuzzer & Reference Oracle
// ============================================================================

/**
 * @brief Configuration for multi-round stateful Chaos Fuzzer verification.
 */
struct ChaosFuzzerConfig {
    std::filesystem::path work_dir;
    uint64_t seed{0xD27C4A0512345678ULL};
    size_t num_rounds{8};
    size_t ops_per_round{80};
    uint64_t num_series{6};
    Timestamp max_timestamp{40};

    // Aggressive flush/compaction thresholds so every round exercises real SSTables & levels.
    size_t memtable_bytes{2048};
    size_t l0_compaction_trigger{3};
    bool sync_wal_on_commit{true};

    // Optional vector workload
    bool enable_vectors{false};
    uint32_t vector_dims{16};

    // Fault mix switches
    bool inject_wal_faults{true};
    bool inject_orphan_temps{true};
    bool inject_sstable_faults{false};
    bool inject_vector_faults{false};
    bool inject_uncommitted_txns{true};

    // Run DisasterRecoveryManager before reopening crashed state
    bool use_disaster_recovery{true};
    bool keep_artifacts_on_failure{false};
};

/**
 * @brief Verification telemetry for a single crash-and-recovery chaos round.
 */
struct ChaosRoundReport {
    size_t round_index{0};
    size_t committed_ops{0};
    size_t batches_committed{0};
    size_t txns_committed{0};
    size_t txns_rolled_back{0};
    size_t uncommitted_abandoned{0};
    size_t flushes_executed{0};
    size_t compactions_executed{0};

    std::vector<FaultInjectionRecord> injected_faults;
    uint64_t wal_truncated_bytes{0};
    size_t sstables_salvaged{0};
    size_t sstables_quarantined{0};
    size_t orphan_temps_cleaned{0};

    size_t oracle_keys_verified{0};
    size_t deleted_keys_verified{0};
    size_t uncommitted_leaks{0};
    size_t value_mismatches{0};
    uint64_t recovered_sequence{0};

    bool passed{false};
    std::string failure_detail;
};

/**
 * @brief Aggregate summary across all rounds executed by ChaosFuzzer::run().
 */
struct ChaosFuzzReport {
    uint64_t seed{0};
    size_t rounds_completed{0};
    size_t rounds_passed{0};
    uint64_t total_ops_committed{0};
    uint64_t total_crashes_simulated{0};
    uint64_t total_faults_injected{0};
    uint64_t total_wal_repairs{0};
    uint64_t total_sstables_salvaged{0};
    uint64_t total_sstables_quarantined{0};
    uint64_t total_orphan_temps_cleaned{0};
    uint64_t total_oracle_checks{0};
    uint64_t total_mismatches{0};
    uint64_t total_uncommitted_leaks{0};
    double duration_ms{0.0};
    std::vector<ChaosRoundReport> rounds;

    [[nodiscard]] bool all_passed() const noexcept {
        return rounds_completed > 0 && rounds_passed == rounds_completed &&
               total_mismatches == 0 && total_uncommitted_leaks == 0;
    }
};

/**
 * @brief Stateful multi-round Chaos Fuzzer running randomized CRUD, ACID MVCC
 *        transactions, savepoints, flushes, compactions, simulated power losses,
 *        WAL/SSTable fault injection, automated recovery, and exact oracle checks.
 */
class ChaosFuzzer {
public:
    [[nodiscard]] static Status run(const ChaosFuzzerConfig& config,
                                    ChaosFuzzReport& out_report);
};

[[nodiscard]] std::string format_chaos_report(const ChaosFuzzReport& report);

} // namespace vortex
