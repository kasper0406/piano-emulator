/* pe_shim.h — the render block's state, in C, because it has to be POD.
 *
 * The AUv3's `internalRenderBlock` runs on the audio thread under the same
 * contract `piano_emulator.h` states for `pe_render`: no allocation, no locks,
 * no syscalls. Swift gives us no way to *say* that, and two Swift constructs
 * quietly break it — ARC traffic on a captured class reference is unbounded
 * retain/release on the audio thread, and a Swift `Atomic` (Synchronization,
 * macOS 15+) would raise the deployment target for six words of shared state.
 *
 * So the state the render block touches is a plain C struct, allocated once in
 * `allocateRenderResources()` and reached through a raw pointer the block
 * captures **by value**. Every field is read and written through the accessors
 * below rather than through Swift's view of the struct, for two reasons: a C
 * `_Atomic` field has no Swift spelling at all, and taking `&state.pointee.x`
 * in Swift is an inout access whose address Swift is not required to make the
 * real one. Passing the whole `pe_render_state *` to a `static inline` accessor
 * has neither problem and compiles to the single instruction it names.
 *
 * Nothing here is compiled into a library: every function is `static inline`.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PE_SHIM_H
#define PE_SHIM_H

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "../../../ffi/include/piano_emulator.h"

/* Parameter slots, in `AUParameterTree` address order. */
#define PE_PARAM_SUSTAIN 0
#define PE_PARAM_SOSTENUTO 1
#define PE_PARAM_UNA_CORDA 2
#define PE_PARAM_OUTPUT_TRIM 3
#define PE_PARAM_COUNT 4

/* Pre-allocated scratch capacity for timestamped events collected per AU
 * render callback before calling `pe_render_events`. Matches the FFI
 * scheduler's pre-allocated capacity (4096 events); if a single host buffer
 * ever delivers more than this many events, the render block flushes in
 * block-aligned chunks without allocating. */
#define PE_MAX_BLOCK_EVENTS 4096

/* Events the plugin's own keyboard can have waiting for the next render. A power
 * of two; the same capacity as the engine's own queue. */
#define PE_POSTED_EVENTS 1024

/* One of them, with the `post_epoch` it was posted under. Atomic, because a
 * reset frees slots the audio thread may be reading: it then finds the tail
 * moved and discards what it read. */
typedef struct {
    _Atomic uint64_t epoch;
    _Atomic uint32_t kind;
    _Atomic uint32_t key;
    _Atomic uint32_t vel;
    _Atomic uint32_t value;
} pe_posted_event;

/* Everything the render block reads or writes.
 *
 * Ownership, field by field:
 *
 *   engine            main -> audio. Published with a release store when the
 *                     preset changes; the audio thread loads it once per
 *                     render call. An engine is never destroyed while render
 *                     resources are allocated — the replaced ones are held and
 *                     freed in `deallocateRenderResources` — so the pointer
 *                     the audio thread loads is always live and never reused
 *                     during a live session.
 *   reset_generation  any -> audio. Incremented by `reset()`, possibly while a
 *                     render is running; the next render calls `pe_reset` and
 *                     re-applies all current parameters, as it does for a new
 *                     engine (`applied_engine`).
 *   post_epoch        any -> audio. Incremented after every reset request and
 *                     every change of engine, and read by a render before
 *                     either: a posted event of a later epoch than the render
 *                     read is not for the engine that render has.
 *   params            any -> audio. Float bits, written by the parameter
 *                     tree's value observer, which a host may call from any
 *                     thread.
 *   posted*           UI -> audio. A single-producer ring: `posted_head` is
 *                     the producer's; `posted_tail` is moved by the audio
 *                     thread as it takes events and by a reset as it drops
 *                     them.
 *   voices,
 *   peak_*            audio -> any. Metering, read by a UI at its own leisure;
 *                     a stale read is a wrong pixel and nothing else, so these
 *                     are relaxed.
 *   applied           audio -> any. Atomic float bits of the last parameter
 *                     values pushed into the engine, so `appliedParameters`
 *                     can inspect them without a C data race.
 *   applied_engine,
 *   applied_reset_generation,
 *   event_scratch     audio only (aside from `deallocateRenderResources`
 *                     settling both when no render is in flight).
 */
typedef struct {
    _Atomic(void *) engine;
    _Atomic uint64_t reset_generation;
    _Atomic uint64_t post_epoch;
    _Atomic uint32_t params[PE_PARAM_COUNT];
    _Atomic uint32_t voices;
    _Atomic uint32_t peak_left;
    _Atomic uint32_t peak_right;
    /* Engine pointer and reset generation the `applied[]` cache belongs to. */
    void *applied_engine;
    uint64_t applied_reset_generation;
    /* Last parameter values pushed into the engine (atomic float bits), so a
     * render call only emits an event for a parameter that actually moved and
     * test/UI reads of `appliedParameters` never race the render thread. */
    _Atomic uint32_t applied[PE_PARAM_COUNT];
    /* Pre-allocated per-block event scratch for `pe_render_events`. */
    pe_timed_event_t event_scratch[PE_MAX_BLOCK_EVENTS];
    /* Scratch output, used only when the host hands us a null buffer list. */
    float *scratch_left;
    float *scratch_right;
    uint32_t scratch_frames;
    _Atomic uint32_t posted_head;
    _Atomic uint32_t posted_tail;
    pe_posted_event posted[PE_POSTED_EVENTS];
} pe_render_state;

/* A float carried through an atomic word. `memcpy` and not a union cast,
 * because the union cast is the one spelling of this that is undefined. */
static inline float pe_bits_to_float(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline uint32_t pe_float_to_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

static inline void pe_state_init(pe_render_state *s) {
    memset(s, 0, sizeof *s);
    atomic_store_explicit(&s->engine, (void *)0, memory_order_release);
    /* The two generations start equal: a new engine is not reset. */
    atomic_store_explicit(&s->reset_generation, 0, memory_order_release);
    atomic_store_explicit(&s->post_epoch, 0, memory_order_release);
    s->applied_engine = (void *)0;
    s->applied_reset_generation = 0;
    for (int i = 0; i < PE_PARAM_COUNT; i++) {
        atomic_store_explicit(&s->params[i], pe_float_to_bits(0.0f),
                              memory_order_relaxed);
        atomic_store_explicit(&s->applied[i], pe_float_to_bits(NAN),
                              memory_order_relaxed);
    }
    /* The trim starts at unity, not at zero: it is a gain, and its parameter
     * is in dB where zero is unity. Both halves say the same thing. */
    atomic_store_explicit(&s->params[PE_PARAM_OUTPUT_TRIM],
                          pe_float_to_bits(0.0f), memory_order_relaxed);
}

static inline void *pe_state_engine(const pe_render_state *s) {
    return atomic_load_explicit(&s->engine, memory_order_acquire);
}

/* Never beside `pe_state_post`. */
static inline void pe_state_set_engine(pe_render_state *s, void *engine) {
    atomic_store_explicit(&s->engine, engine, memory_order_release);
    atomic_fetch_add_explicit(&s->post_epoch, 1, memory_order_release);
}

static inline uint64_t pe_state_post_epoch(const pe_render_state *s) {
    return atomic_load_explicit(&s->post_epoch, memory_order_acquire);
}

static inline uint64_t pe_state_reset_generation(const pe_render_state *s) {
    return atomic_load_explicit(&s->reset_generation, memory_order_acquire);
}

/* One producer at a time, and never beside `pe_state_request_reset` or
 * `pe_state_set_engine`. False if the ring is full. */
static inline bool pe_state_post(pe_render_state *s, pe_event_t event) {
    uint32_t head = atomic_load_explicit(&s->posted_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&s->posted_tail, memory_order_acquire);
    if (head - tail == PE_POSTED_EVENTS) return false;
    pe_posted_event *slot = &s->posted[head % PE_POSTED_EVENTS];
    atomic_store_explicit(&slot->epoch, pe_state_post_epoch(s),
                          memory_order_relaxed);
    atomic_store_explicit(&slot->kind, event.kind, memory_order_relaxed);
    atomic_store_explicit(&slot->key, event.key, memory_order_relaxed);
    atomic_store_explicit(&slot->vel, event.vel, memory_order_relaxed);
    atomic_store_explicit(&slot->value, pe_float_to_bits(event.value),
                          memory_order_relaxed);
    atomic_store_explicit(&s->posted_head, head + 1, memory_order_release);
    return true;
}

/* Audio thread: the next posted event. `epoch` was read before the engine and
 * the reset generation; one posted after a change this render may not have seen
 * waits for the next. */
static inline bool pe_state_take_posted(pe_render_state *s, uint64_t epoch,
                                        pe_event_t *event) {
    uint32_t tail = atomic_load_explicit(&s->posted_tail, memory_order_acquire);
    for (;;) {
        if (tail == atomic_load_explicit(&s->posted_head, memory_order_acquire))
            return false;
        const pe_posted_event *slot = &s->posted[tail % PE_POSTED_EVENTS];
        uint64_t posted_under =
            atomic_load_explicit(&slot->epoch, memory_order_relaxed);
        event->kind = atomic_load_explicit(&slot->kind, memory_order_relaxed);
        event->key = atomic_load_explicit(&slot->key, memory_order_relaxed);
        event->vel = atomic_load_explicit(&slot->vel, memory_order_relaxed);
        event->value = pe_bits_to_float(
            atomic_load_explicit(&slot->value, memory_order_relaxed));
        if (posted_under > epoch) return false;
        /* Fails, and reloads `tail`, only if a reset dropped the slot. */
        if (atomic_compare_exchange_strong_explicit(
                &s->posted_tail, &tail, tail + 1, memory_order_acq_rel,
                memory_order_acquire))
            return true;
    }
}

/* Drops what is posted and not yet taken. Never beside `pe_state_post`. */
static inline void pe_state_drop_posted(pe_render_state *s) {
    atomic_store_explicit(
        &s->posted_tail,
        atomic_load_explicit(&s->posted_head, memory_order_relaxed),
        memory_order_release);
}

/* Asks the next render to reset the engine. */
static inline void pe_state_request_reset(pe_render_state *s) {
    pe_state_drop_posted(s);
    atomic_fetch_add_explicit(&s->reset_generation, 1, memory_order_release);
    atomic_fetch_add_explicit(&s->post_epoch, 1, memory_order_release);
}

static inline void *pe_state_applied_engine(const pe_render_state *s) {
    return s->applied_engine;
}

static inline void pe_state_set_applied_engine(pe_render_state *s,
                                               void *engine) {
    s->applied_engine = engine;
}

static inline uint64_t
pe_state_applied_reset_generation(const pe_render_state *s) {
    return s->applied_reset_generation;
}

static inline void pe_state_set_applied_reset_generation(pe_render_state *s,
                                                         uint64_t generation) {
    s->applied_reset_generation = generation;
}

static inline float pe_state_param(const pe_render_state *s, int index) {
    return pe_bits_to_float(
        atomic_load_explicit(&s->params[index], memory_order_relaxed));
}

static inline void pe_state_set_param(pe_render_state *s, int index,
                                      float value) {
    atomic_store_explicit(&s->params[index], pe_float_to_bits(value),
                          memory_order_relaxed);
}

static inline float pe_state_applied(const pe_render_state *s, int index) {
    return pe_bits_to_float(
        atomic_load_explicit(&s->applied[index], memory_order_relaxed));
}

static inline void pe_state_set_applied(pe_render_state *s, int index,
                                        float value) {
    atomic_store_explicit(&s->applied[index], pe_float_to_bits(value),
                          memory_order_relaxed);
}

static inline pe_timed_event_t *pe_state_event_scratch(pe_render_state *s) {
    return s->event_scratch;
}

static inline void pe_state_publish_meter(pe_render_state *s, uint32_t voices,
                                          float peak_left, float peak_right) {
    atomic_store_explicit(&s->voices, voices, memory_order_relaxed);
    atomic_store_explicit(&s->peak_left, pe_float_to_bits(peak_left),
                          memory_order_relaxed);
    atomic_store_explicit(&s->peak_right, pe_float_to_bits(peak_right),
                          memory_order_relaxed);
}

static inline uint32_t pe_state_voices(const pe_render_state *s) {
    return atomic_load_explicit(&s->voices, memory_order_relaxed);
}

static inline float pe_state_peak_left(const pe_render_state *s) {
    return pe_bits_to_float(
        atomic_load_explicit(&s->peak_left, memory_order_relaxed));
}

static inline float pe_state_peak_right(const pe_render_state *s) {
    return pe_bits_to_float(
        atomic_load_explicit(&s->peak_right, memory_order_relaxed));
}

static inline void pe_state_set_scratch(pe_render_state *s, float *left,
                                        float *right, uint32_t frames) {
    s->scratch_left = left;
    s->scratch_right = right;
    s->scratch_frames = frames;
}

static inline float *pe_state_scratch_left(const pe_render_state *s) {
    return s->scratch_left;
}

static inline float *pe_state_scratch_right(const pe_render_state *s) {
    return s->scratch_right;
}

static inline uint32_t pe_state_scratch_frames(const pe_render_state *s) {
    return s->scratch_frames;
}

#endif /* PE_SHIM_H */
