#include "vortex/memtable.hpp"
#include <algorithm>
#include <cstring>
#include <limits>

namespace vortex {

struct SkipListMemTable::Node {
    MemTableKey key;
    EntryType type{EntryType::Put};
    uint32_t value_size{0};
    const char* value_data{nullptr};
    // Flexible array of atomic forward pointers; allocated with extra space for (height - 1) pointers.
    std::atomic<Node*> next[1];

    Node* get_next(int level) const noexcept {
        return next[level].load(std::memory_order_acquire);
    }

    void set_next(int level, Node* x) noexcept {
        next[level].store(x, std::memory_order_release);
    }

    Node* no_barrier_next(int level) const noexcept {
        return next[level].load(std::memory_order_relaxed);
    }

    void no_barrier_set_next(int level, Node* x) noexcept {
        next[level].store(x, std::memory_order_relaxed);
    }
};

SkipListMemTable::SkipListMemTable(size_t arena_chunk_size, uint64_t seed)
    : arena_(arena_chunk_size)
    , rng_state_(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {
    head_ = allocate_node(MemTableKey{}, EntryType::Put, std::string_view{}, kMaxHeight);
    for (int i = 0; i < kMaxHeight; ++i) {
        head_->no_barrier_set_next(i, nullptr);
    }
    memory_usage_.store(arena_.bytes_used(), std::memory_order_release);
}

SkipListMemTable::Node* SkipListMemTable::allocate_node(
    const MemTableKey& key, EntryType type, std::string_view value, int height) {
    const size_t node_bytes =
        sizeof(Node) + sizeof(std::atomic<Node*>) * static_cast<size_t>(height - 1);
    void* mem = arena_.allocate(node_bytes, alignof(Node));
    Node* node = new (mem) Node();
    node->key = key;
    node->type = type;
    node->value_size = static_cast<uint32_t>(value.size());

    if (!value.empty()) {
        char* buf = static_cast<char*>(arena_.allocate(value.size(), 1));
        std::memcpy(buf, value.data(), value.size());
        node->value_data = buf;
    } else {
        node->value_data = nullptr;
    }

    for (int i = 0; i < height; ++i) {
        new (&node->next[i]) std::atomic<Node*>(nullptr);
    }
    return node;
}

int SkipListMemTable::random_height() noexcept {
    int height = 1;
    while (height < kMaxHeight) {
        // xorshift64*
        rng_state_ ^= rng_state_ >> 12;
        rng_state_ ^= rng_state_ << 25;
        rng_state_ ^= rng_state_ >> 27;
        const uint64_t r = rng_state_ * 0x2545F4914F6CDD1DULL;
        if ((r % static_cast<uint64_t>(kBranching)) != 0) {
            break;
        }
        ++height;
    }
    return height;
}

bool SkipListMemTable::key_is_after_node(const MemTableKey& key, const Node* n) const noexcept {
    return (n != nullptr) && (MemTableKey::compare(n->key, key) < 0);
}

SkipListMemTable::Node* SkipListMemTable::find_greater_or_equal(
    const MemTableKey& key, Node** prev) const noexcept {
    Node* x = head_;
    int level = max_height_.load(std::memory_order_acquire) - 1;
    while (true) {
        Node* next = x->get_next(level);
        if (key_is_after_node(key, next)) {
            x = next;
        } else {
            if (prev != nullptr) {
                prev[level] = x;
            }
            if (level == 0) {
                return next;
            }
            --level;
        }
    }
}

Status SkipListMemTable::insert_entry(const MemTableKey& key, EntryType type, std::string_view value) {
    if (value.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::InvalidArgument("Value exceeds 4GB maximum MemTable entry size");
    }

    Node* prev[kMaxHeight] = {};
    Node* existing = find_greater_or_equal(key, prev);

    // If exact (series_id, timestamp, sequence) already exists, update in-place is not needed
    // for immutable-value lock-free reads; reject duplicate exact sequence.
    if (existing != nullptr && MemTableKey::compare(existing->key, key) == 0) {
        return Status::AlreadyExists("Duplicate MemTableKey with identical sequence");
    }

    const int height = random_height();
    const int cur_max = max_height_.load(std::memory_order_relaxed);
    if (height > cur_max) {
        for (int i = cur_max; i < height; ++i) {
            prev[i] = head_;
        }
        max_height_.store(height, std::memory_order_release);
    }

    Node* node = allocate_node(key, type, value, height);
    for (int i = 0; i < height; ++i) {
        node->no_barrier_set_next(i, prev[i]->no_barrier_next(i));
        prev[i]->set_next(i, node);
    }

    entry_count_.fetch_add(1, std::memory_order_release);
    memory_usage_.store(arena_.bytes_used(), std::memory_order_release);

    uint64_t cur_min = min_sequence_.load(std::memory_order_relaxed);
    while (key.sequence < cur_min &&
           !min_sequence_.compare_exchange_weak(cur_min, key.sequence, std::memory_order_release)) {
    }
    uint64_t cur_max_seq = max_sequence_.load(std::memory_order_relaxed);
    while (key.sequence > cur_max_seq &&
           !max_sequence_.compare_exchange_weak(cur_max_seq, key.sequence, std::memory_order_release)) {
    }

    return Status::OK();
}

Status SkipListMemTable::put(uint64_t series_id, Timestamp ts, std::string_view value, uint64_t sequence) {
    return insert_entry(MemTableKey{series_id, ts, sequence}, EntryType::Put, value);
}

Status SkipListMemTable::remove(uint64_t series_id, Timestamp ts, uint64_t sequence) {
    return insert_entry(MemTableKey{series_id, ts, sequence}, EntryType::Delete, std::string_view{});
}

bool SkipListMemTable::get(uint64_t series_id, Timestamp ts, std::string& out_value,
                           bool* is_deleted) const {
    return get_at(series_id, ts, std::numeric_limits<uint64_t>::max(), out_value, is_deleted,
                  nullptr);
}

bool SkipListMemTable::get_at(uint64_t series_id, Timestamp ts, uint64_t snapshot_sequence,
                              std::string& out_value, bool* is_deleted,
                              uint64_t* out_sequence) const {
    if (is_deleted != nullptr) {
        *is_deleted = false;
    }
    if (out_sequence != nullptr) {
        *out_sequence = 0;
    }
    // Because MemTableKey orders sequence DESC, seeking with snapshot_sequence lands
    // directly on the newest entry with sequence <= snapshot_sequence for (series_id, ts).
    const MemTableKey lookup_key{series_id, ts, snapshot_sequence};
    const Node* node = find_greater_or_equal(lookup_key, nullptr);
    if (node == nullptr) {
        return false;
    }
    if (node->key.series_id != series_id || node->key.timestamp != ts) {
        return false;
    }
    if (out_sequence != nullptr) {
        *out_sequence = node->key.sequence;
    }
    if (node->type == EntryType::Delete) {
        if (is_deleted != nullptr) {
            *is_deleted = true;
        }
        out_value.clear();
        return true;
    }
    out_value.assign(node->value_data, node->value_size);
    return true;
}

bool SkipListMemTable::contains(uint64_t series_id, Timestamp ts) const {
    const MemTableKey lookup_key{series_id, ts, std::numeric_limits<uint64_t>::max()};
    const Node* node = find_greater_or_equal(lookup_key, nullptr);
    if (node == nullptr) {
        return false;
    }
    return node->key.series_id == series_id &&
           node->key.timestamp == ts &&
           node->type == EntryType::Put;
}

// ============================================================================
// Iterator Implementation
// ============================================================================

SkipListMemTable::Iterator::Iterator(const SkipListMemTable* table) noexcept
    : table_(table) {}

void SkipListMemTable::Iterator::seek_to_first() noexcept {
    current_ = (table_ != nullptr) ? table_->head_->get_next(0) : nullptr;
}

void SkipListMemTable::Iterator::seek(const MemTableKey& target) noexcept {
    current_ = (table_ != nullptr) ? table_->find_greater_or_equal(target, nullptr) : nullptr;
}

void SkipListMemTable::Iterator::next() noexcept {
    if (current_ != nullptr) {
        current_ = current_->get_next(0);
    }
}

const MemTableKey& SkipListMemTable::Iterator::key() const noexcept {
    return current_->key;
}

std::string_view SkipListMemTable::Iterator::value() const noexcept {
    if (current_->value_data == nullptr || current_->value_size == 0) {
        return std::string_view{};
    }
    return std::string_view{current_->value_data, current_->value_size};
}

EntryType SkipListMemTable::Iterator::entry_type() const noexcept {
    return current_->type;
}

} // namespace vortex
