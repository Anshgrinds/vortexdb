#include "vortex/block_cache.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

namespace vortex {

namespace {

constexpr size_t kMaxShards = 256;

size_t normalize_shard_count(size_t requested) noexcept {
    if (requested <= 1) {
        return 1;
    }
    if (requested >= kMaxShards) {
        return kMaxShards;
    }
    size_t power = 1;
    while (power < requested && power < kMaxShards) {
        power <<= 1;
    }
    return power;
}

template <typename Node>
class IntrusiveList {
public:
    void push_front(Node* node) noexcept {
        node->prev = nullptr;
        node->next = head_;
        if (head_ != nullptr) {
            head_->prev = node;
        } else {
            tail_ = node;
        }
        head_ = node;
        ++count_;
    }

    void unlink(Node* node) noexcept {
        if (node->prev != nullptr) {
            node->prev->next = node->next;
        } else {
            head_ = node->next;
        }
        if (node->next != nullptr) {
            node->next->prev = node->prev;
        } else {
            tail_ = node->prev;
        }
        node->prev = nullptr;
        node->next = nullptr;
        --count_;
    }

    void move_to_front(Node* node) noexcept {
        if (node == head_) {
            return;
        }
        unlink(node);
        push_front(node);
    }

    void reset() noexcept {
        head_ = nullptr;
        tail_ = nullptr;
        count_ = 0;
    }

    [[nodiscard]] Node* front() const noexcept { return head_; }
    [[nodiscard]] Node* back() const noexcept { return tail_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }

private:
    Node* head_{nullptr};
    Node* tail_{nullptr};
    size_t count_{0};
};

} // namespace

// -----------------------------------------------------------------------------
// CachedBlock
// -----------------------------------------------------------------------------

std::shared_ptr<const CachedBlock> CachedBlock::create_raw(std::string bytes) {
    auto block = std::make_shared<CachedBlock>();
    block->payload = std::move(bytes);
    block->has_reader = false;
    return block;
}

Status CachedBlock::create_block(std::string bytes,
                                 std::shared_ptr<const CachedBlock>& out_block) noexcept {
    try {
        auto block = std::make_shared<CachedBlock>();
        block->payload = std::move(bytes);
        Status s = block->reader.init(block->payload);
        if (!s.ok()) {
            return s;
        }
        block->has_reader = true;
        out_block = std::move(block);
        return Status::OK();
    } catch (const std::bad_alloc&) {
        return Status::OutOfMemory("Failed to allocate CachedBlock");
    }
}

// -----------------------------------------------------------------------------
// BlockCache::Shard
// -----------------------------------------------------------------------------

struct alignas(CACHE_LINE_SIZE) BlockCache::Shard {
    enum class QueueKind : uint8_t {
        A1in = 0, // 2Q probation FIFO queue
        Am = 1    // Protected / Main LRU queue
    };

    struct Entry {
        BlockCacheKey key{};
        std::shared_ptr<const CachedBlock> value;
        size_t charge{0};
        QueueKind queue{QueueKind::Am};
        Entry* prev{nullptr};
        Entry* next{nullptr};
    };

    struct GhostEntry {
        BlockCacheKey key{};
        size_t charge{0};
        GhostEntry* prev{nullptr};
        GhostEntry* next{nullptr};
    };

    Shard(size_t capacity_bytes,
          EvictionPolicy policy,
          double probation_ratio,
          double ghost_ratio)
        : capacity_bytes_(capacity_bytes),
          policy_(policy) {
        if (capacity_bytes_ > 0 && policy_ == EvictionPolicy::TwoQ) {
            const double p_ratio = std::clamp(probation_ratio, 0.05, 0.75);
            const double g_ratio = std::clamp(ghost_ratio, 0.0, 2.0);
            a1in_target_bytes_ = std::max<size_t>(
                1, static_cast<size_t>(std::floor(static_cast<double>(capacity_bytes_) * p_ratio)));
            a1in_target_bytes_ = std::min(a1in_target_bytes_, capacity_bytes_);
            ghost_limit_bytes_ = static_cast<size_t>(
                std::floor(static_cast<double>(capacity_bytes_) * g_ratio));
        }
    }

    std::shared_ptr<const CachedBlock> get(const BlockCacheKey& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            ++misses_;
            return nullptr;
        }

        Entry* entry = it->second.get();
        ++hits_;

        if (policy_ == EvictionPolicy::LRU) {
            ++protected_hits_;
            am_.move_to_front(entry);
        } else {
            if (entry->queue == QueueKind::A1in) {
                ++probation_hits_;
                // Promote warm block from A1in probation into Am protected LRU
                a1in_.unlink(entry);
                a1in_bytes_ -= entry->charge;
                entry->queue = QueueKind::Am;
                am_.push_front(entry);
                am_bytes_ += entry->charge;
                ++promotions_;
            } else {
                ++protected_hits_;
                am_.move_to_front(entry);
            }
        }

        return entry->value;
    }

    bool insert(const BlockCacheKey& key,
                std::shared_ptr<const CachedBlock> block,
                size_t charge) {
        std::vector<std::shared_ptr<const CachedBlock>> to_release;
        bool stored = false;

        {
            std::lock_guard<std::mutex> lock(mutex_);

            if (capacity_bytes_ == 0 || charge > capacity_bytes_) {
                // Remove any stale cached copy for this key so callers never observe outdated data
                auto existing_it = entries_.find(key);
                if (existing_it != entries_.end()) {
                    remove_resident_locked(existing_it, to_release);
                }
                ++oversized_rejections_;
                stored = false;
            } else {
                auto existing_it = entries_.find(key);
                if (existing_it != entries_.end()) {
                    Entry* entry = existing_it->second.get();
                    to_release.push_back(std::move(entry->value));
                    entry->value = std::move(block);

                    if (entry->queue == QueueKind::A1in) {
                        a1in_bytes_ -= entry->charge;
                        a1in_.unlink(entry);
                        entry->charge = charge;
                        if (policy_ == EvictionPolicy::TwoQ) {
                            // Overwriting a resident probation entry promotes it to Am
                            entry->queue = QueueKind::Am;
                            am_.push_front(entry);
                            am_bytes_ += charge;
                            ++promotions_;
                        } else {
                            am_.push_front(entry);
                            am_bytes_ += charge;
                        }
                    } else {
                        am_bytes_ -= entry->charge;
                        entry->charge = charge;
                        am_bytes_ += charge;
                        am_.move_to_front(entry);
                    }

                    ++insertions_;
                    evict_to_budget_locked(entry, to_release);
                    stored = true;
                } else {
                    auto node = std::make_unique<Entry>();
                    node->key = key;
                    node->value = std::move(block);
                    node->charge = charge;

                    QueueKind target_queue = QueueKind::Am;
                    if (policy_ == EvictionPolicy::TwoQ) {
                        auto ghost_it = ghosts_.find(key);
                        if (ghost_it != ghosts_.end()) {
                            // Ghost hit in A1out -> promote directly into Am protected LRU
                            remove_ghost_locked(ghost_it);
                            target_queue = QueueKind::Am;
                            ++ghost_hits_;
                            ++promotions_;
                        } else {
                            target_queue = QueueKind::A1in;
                        }
                    }

                    node->queue = target_queue;
                    Entry* raw_node = node.get();
                    entries_.emplace(key, std::move(node));

                    if (target_queue == QueueKind::A1in) {
                        a1in_.push_front(raw_node);
                        a1in_bytes_ += charge;
                    } else {
                        am_.push_front(raw_node);
                        am_bytes_ += charge;
                    }

                    ++insertions_;
                    evict_to_budget_locked(raw_node, to_release);
                    stored = true;
                }
            }
        }

        return stored;
    }

    bool contains(const BlockCacheKey& key) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return entries_.find(key) != entries_.end();
    }

    bool erase(const BlockCacheKey& key) {
        std::vector<std::shared_ptr<const CachedBlock>> to_release;
        bool removed = false;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = entries_.find(key);
            if (it != entries_.end()) {
                remove_resident_locked(it, to_release);
                removed = true;
            }
            auto git = ghosts_.find(key);
            if (git != ghosts_.end()) {
                remove_ghost_locked(git);
            }
        }

        return removed;
    }

    size_t evict_table(uint64_t table_id) {
        std::vector<std::shared_ptr<const CachedBlock>> to_release;
        size_t removed = 0;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = entries_.begin(); it != entries_.end();) {
                if (it->first.table_id == table_id) {
                    Entry* entry = it->second.get();
                    if (entry->queue == QueueKind::A1in) {
                        a1in_.unlink(entry);
                        a1in_bytes_ -= entry->charge;
                    } else {
                        am_.unlink(entry);
                        am_bytes_ -= entry->charge;
                    }
                    to_release.push_back(std::move(entry->value));
                    it = entries_.erase(it);
                    ++removed;
                } else {
                    ++it;
                }
            }

            for (auto git = ghosts_.begin(); git != ghosts_.end();) {
                if (git->first.table_id == table_id) {
                    GhostEntry* ghost = git->second.get();
                    a1out_.unlink(ghost);
                    ghost_bytes_ -= ghost->charge;
                    git = ghosts_.erase(git);
                } else {
                    ++git;
                }
            }
        }

        return removed;
    }

    void clear() {
        std::vector<std::shared_ptr<const CachedBlock>> to_release;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            to_release.reserve(entries_.size());
            for (auto& kv : entries_) {
                to_release.push_back(std::move(kv.second->value));
            }
            a1in_.reset();
            am_.reset();
            a1out_.reset();
            entries_.clear();
            ghosts_.clear();
            a1in_bytes_ = 0;
            am_bytes_ = 0;
            ghost_bytes_ = 0;
        }
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        hits_ = 0;
        misses_ = 0;
        probation_hits_ = 0;
        protected_hits_ = 0;
        ghost_hits_ = 0;
        insertions_ = 0;
        evictions_ = 0;
        promotions_ = 0;
        oversized_rejections_ = 0;
    }

    size_t usage_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return a1in_bytes_ + am_bytes_;
    }

    void accumulate_stats(BlockCacheStats& out) const {
        std::lock_guard<std::mutex> lock(mutex_);
        out.hits += hits_;
        out.misses += misses_;
        out.probation_hits += probation_hits_;
        out.protected_hits += protected_hits_;
        out.ghost_hits += ghost_hits_;
        out.insertions += insertions_;
        out.evictions += evictions_;
        out.promotions += promotions_;
        out.oversized_rejections += oversized_rejections_;
        out.usage_bytes += (a1in_bytes_ + am_bytes_);
        out.entry_count += entries_.size();
        out.ghost_count += ghosts_.size();
    }

private:
    using EntryMap = std::unordered_map<BlockCacheKey, std::unique_ptr<Entry>, BlockCacheKeyHash>;
    using GhostMap = std::unordered_map<BlockCacheKey, std::unique_ptr<GhostEntry>, BlockCacheKeyHash>;

    void remove_resident_locked(EntryMap::iterator it,
                                std::vector<std::shared_ptr<const CachedBlock>>& to_release) {
        Entry* entry = it->second.get();
        if (entry->queue == QueueKind::A1in) {
            a1in_.unlink(entry);
            a1in_bytes_ -= entry->charge;
        } else {
            am_.unlink(entry);
            am_bytes_ -= entry->charge;
        }
        to_release.push_back(std::move(entry->value));
        entries_.erase(it);
    }

    void remove_ghost_locked(GhostMap::iterator it) {
        GhostEntry* ghost = it->second.get();
        a1out_.unlink(ghost);
        ghost_bytes_ -= ghost->charge;
        ghosts_.erase(it);
    }

    void push_ghost_locked(const BlockCacheKey& key, size_t charge) {
        if (ghost_limit_bytes_ == 0 || charge > ghost_limit_bytes_) {
            return;
        }

        auto existing = ghosts_.find(key);
        if (existing != ghosts_.end()) {
            remove_ghost_locked(existing);
        }

        auto ghost = std::make_unique<GhostEntry>();
        ghost->key = key;
        ghost->charge = charge;
        GhostEntry* raw_ghost = ghost.get();
        ghosts_.emplace(key, std::move(ghost));
        a1out_.push_front(raw_ghost);
        ghost_bytes_ += charge;

        while (ghost_bytes_ > ghost_limit_bytes_ && !a1out_.empty()) {
            GhostEntry* victim = a1out_.back();
            if (victim == raw_ghost) {
                break;
            }
            auto vit = ghosts_.find(victim->key);
            if (vit != ghosts_.end()) {
                remove_ghost_locked(vit);
            } else {
                a1out_.unlink(victim);
                break;
            }
        }
    }

    void evict_to_budget_locked(const Entry* protect_node,
                                std::vector<std::shared_ptr<const CachedBlock>>& to_release) {
        while ((a1in_bytes_ + am_bytes_) > capacity_bytes_) {
            if (policy_ == EvictionPolicy::LRU) {
                Entry* victim = am_.back();
                if (victim == nullptr || victim == protect_node) {
                    break;
                }
                const BlockCacheKey vkey = victim->key;
                auto vit = entries_.find(vkey);
                if (vit != entries_.end()) {
                    remove_resident_locked(vit, to_release);
                    ++evictions_;
                } else {
                    break;
                }
            } else {
                const bool can_evict_a1in = !a1in_.empty() && a1in_.back() != protect_node;
                const bool can_evict_am = !am_.empty() && am_.back() != protect_node;

                if (can_evict_a1in && (a1in_bytes_ > a1in_target_bytes_ || !can_evict_am)) {
                    Entry* victim = a1in_.back();
                    const BlockCacheKey vkey = victim->key;
                    const size_t vcharge = victim->charge;
                    auto vit = entries_.find(vkey);
                    if (vit != entries_.end()) {
                        remove_resident_locked(vit, to_release);
                        ++evictions_;
                        push_ghost_locked(vkey, vcharge);
                    } else {
                        break;
                    }
                } else if (can_evict_am) {
                    Entry* victim = am_.back();
                    const BlockCacheKey vkey = victim->key;
                    auto vit = entries_.find(vkey);
                    if (vit != entries_.end()) {
                        remove_resident_locked(vit, to_release);
                        ++evictions_;
                    } else {
                        break;
                    }
                } else if (can_evict_a1in) {
                    Entry* victim = a1in_.back();
                    const BlockCacheKey vkey = victim->key;
                    const size_t vcharge = victim->charge;
                    auto vit = entries_.find(vkey);
                    if (vit != entries_.end()) {
                        remove_resident_locked(vit, to_release);
                        ++evictions_;
                        push_ghost_locked(vkey, vcharge);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    mutable std::mutex mutex_;
    size_t capacity_bytes_{0};
    EvictionPolicy policy_{EvictionPolicy::TwoQ};
    size_t a1in_target_bytes_{0};
    size_t ghost_limit_bytes_{0};

    EntryMap entries_;
    GhostMap ghosts_;
    IntrusiveList<Entry> a1in_;
    IntrusiveList<Entry> am_;
    IntrusiveList<GhostEntry> a1out_;

    size_t a1in_bytes_{0};
    size_t am_bytes_{0};
    size_t ghost_bytes_{0};

    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t probation_hits_{0};
    uint64_t protected_hits_{0};
    uint64_t ghost_hits_{0};
    uint64_t insertions_{0};
    uint64_t evictions_{0};
    uint64_t promotions_{0};
    uint64_t oversized_rejections_{0};
};

// -----------------------------------------------------------------------------
// BlockCache
// -----------------------------------------------------------------------------

BlockCache::BlockCache(BlockCacheOptions options)
    : capacity_bytes_(options.capacity_bytes),
      policy_(options.policy) {
    const size_t shard_count = normalize_shard_count(options.num_shards);
    shard_mask_ = shard_count - 1;

    shards_.reserve(shard_count);
    const size_t base_cap = capacity_bytes_ / shard_count;
    const size_t remainder = capacity_bytes_ % shard_count;

    for (size_t i = 0; i < shard_count; ++i) {
        const size_t shard_cap = base_cap + (i < remainder ? 1 : 0);
        shards_.push_back(std::make_unique<Shard>(
            shard_cap, policy_, options.probation_ratio, options.ghost_ratio));
    }
}

BlockCache::~BlockCache() = default;

BlockCache::Shard& BlockCache::shard_for(const BlockCacheKey& key) const noexcept {
    const uint64_t h = BlockCacheKeyHash::hash64(key);
    // Use upper hash bits for shard routing so lower bits remain uniformly
    // distributed for per-shard power-of-two hash tables.
    return *shards_[static_cast<size_t>(h >> 32) & shard_mask_];
}

std::shared_ptr<const CachedBlock> BlockCache::get(const BlockCacheKey& key) {
    return shard_for(key).get(key);
}

bool BlockCache::insert(const BlockCacheKey& key,
                        std::shared_ptr<const CachedBlock> block,
                        size_t charge_bytes) {
    if (!block) {
        return false;
    }
    const size_t charge = (charge_bytes > 0)
                              ? charge_bytes
                              : std::max<size_t>(1, block->size_bytes());
    return shard_for(key).insert(key, std::move(block), charge);
}

bool BlockCache::contains(const BlockCacheKey& key) const {
    return shard_for(key).contains(key);
}

bool BlockCache::erase(const BlockCacheKey& key) {
    return shard_for(key).erase(key);
}

size_t BlockCache::evict_table(uint64_t table_id) {
    size_t total = 0;
    for (const auto& shard : shards_) {
        total += shard->evict_table(table_id);
    }
    return total;
}

void BlockCache::clear() {
    for (const auto& shard : shards_) {
        shard->clear();
    }
}

void BlockCache::reset_stats() {
    for (const auto& shard : shards_) {
        shard->reset_stats();
    }
}

size_t BlockCache::usage_bytes() const {
    size_t total = 0;
    for (const auto& shard : shards_) {
        total += shard->usage_bytes();
    }
    return total;
}

BlockCacheStats BlockCache::stats() const {
    BlockCacheStats out;
    out.capacity_bytes = capacity_bytes_;
    out.num_shards = shards_.size();
    for (const auto& shard : shards_) {
        shard->accumulate_stats(out);
    }
    return out;
}

} // namespace vortex
