#pragma once

#include "server-common.h"
#include "server-task.h"

#include <filesystem>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;
    int32_t last_user_end = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
        last_user_end = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
            last_user_end,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
    int32_t mkkv_n_tokens = 0; // physical externally injected KV cells owned by this slot
    bool is_mkkv_injected = false; // true when preemption terminates the request instead of replaying
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // another conversation takes the slot: its state is saved only if at least this many tokens would be lost
    int32_t n_save_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};

// Returns true if halving a failing decode view [off, off + cur_view) to [off, off + cur_view / 2)
// would split an active speculative verification group across the retry boundary.
// Groups wholly before or wholly after boundary = off + cur_view / 2 are safe.
inline bool server_spec_retry_would_split_group(
        const std::vector<int32_t> & spec_i_batch,
        int32_t off,
        int32_t cur_view) {
    if (spec_i_batch.empty()) {
        return false;
    }
    int32_t g_beg = spec_i_batch[0];
    int32_t g_end = spec_i_batch[0];
    for (int32_t idx : spec_i_batch) {
        if (idx < g_beg) {
            g_beg = idx;
        }
        if (idx > g_end) {
            g_end = idx;
        }
    }
    if (g_end < off || g_beg >= off + cur_view) {
        return false; // group does not overlap the failing view
    }
    const int32_t halved = cur_view / 2;
    if (halved <= 0) {
        return true;
    }
    const int32_t boundary = off + halved;
    return g_beg < boundary && g_end >= boundary;
}

enum server_spec_view_status {
    SERVER_SPEC_VIEW_EMPTY  = 0, // no speculative indices
    SERVER_SPEC_VIEW_INSIDE = 1, // every index lies inside [off, off + n_batch_tokens)
    SERVER_SPEC_VIEW_DEFER  = 2, // every index lies at or after off + n_batch_tokens (belongs to a later sub-batch)
    SERVER_SPEC_VIEW_SPLIT  = 3, // indices straddle a sub-batch boundary
    SERVER_SPEC_VIEW_STALE  = 4, // every index lies before off (missed an earlier sub-batch)
};

// Classify a slot's speculative verification indices relative to the decoded sub-batch view [off, off + n_batch_tokens).
inline server_spec_view_status server_spec_classify_view(
        const std::vector<int32_t> & spec_i_batch,
        int32_t off,
        int32_t n_batch_tokens) {
    if (spec_i_batch.empty()) {
        return SERVER_SPEC_VIEW_EMPTY;
    }
    const int32_t view_end = off + n_batch_tokens;
    size_t n_before = 0;
    size_t n_inside = 0;
    size_t n_after  = 0;
    for (int32_t idx : spec_i_batch) {
        if (idx < off) {
            ++n_before;
        } else if (idx < view_end) {
            ++n_inside;
        } else {
            ++n_after;
        }
    }
    if (n_inside == spec_i_batch.size()) {
        return SERVER_SPEC_VIEW_INSIDE;
    }
    if (n_after == spec_i_batch.size()) {
        return SERVER_SPEC_VIEW_DEFER;
    }
    if (n_before == spec_i_batch.size()) {
        return SERVER_SPEC_VIEW_STALE;
    }
    return SERVER_SPEC_VIEW_SPLIT;
}

// Convert absolute batch verification indices to view-relative indices for sampling/logits lookup.
inline void server_spec_to_view_relative(std::vector<int32_t> & spec_i_batch, int32_t off) {
    for (int32_t & idx : spec_i_batch) {
        idx -= off;
    }
}

// Starvation-free round-robin generation slot admission under a bounded batch budget.
// Rotates starting from rr_cursor; if any ready generating slot is deferred (due to batch
// incompatibility or gen_batch_cap), advances rr_cursor to the first deferred slot so it is
// visited first on the next iteration. Any single slot whose mandatory base_entries exceeds
// gen_batch_cap is rejected and appended to out_oversized (never admitted, avoiding batch overflow).
template <typename CanBatchFn>
inline std::vector<size_t> server_sched_admit_generating(
        size_t n_slots,
        size_t & rr_cursor,
        int32_t gen_batch_cap,
        const std::vector<int32_t> & base_entries,
        CanBatchFn && can_batch_with,
        int32_t & out_reserved,
        std::vector<size_t> * out_oversized = nullptr) {
    std::vector<size_t> admitted;
    out_reserved = 0;
    if (out_oversized) {
        out_oversized->clear();
    }
    if (n_slots == 0) {
        return admitted;
    }

    const size_t start = rr_cursor % n_slots;
    bool has_deferred = false;
    size_t first_deferred = 0;

    for (size_t k = 0; k < n_slots; ++k) {
        const size_t idx = (start + k) % n_slots;
        if (idx >= base_entries.size() || base_entries[idx] <= 0) {
            continue;
        }
        if (base_entries[idx] > gen_batch_cap) {
            if (out_oversized) {
                out_oversized->push_back(idx);
            }
            continue;
        }
        if (!admitted.empty() && !can_batch_with(admitted.front(), idx)) {
            if (!has_deferred) {
                has_deferred = true;
                first_deferred = idx;
            }
            continue;
        }
        if (out_reserved + base_entries[idx] > gen_batch_cap) {
            if (!has_deferred) {
                has_deferred = true;
                first_deferred = idx;
            }
            continue;
        }
        admitted.push_back(idx);
        out_reserved += base_entries[idx];
    }

    if (has_deferred) {
        rr_cursor = first_deferred;
    }
    return admitted;
}
