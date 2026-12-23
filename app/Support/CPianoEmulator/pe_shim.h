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

/* One of them. Atomic, because after a reset its slot can be written again while
 * a render that has not seen the reset reads it; `pe_live_take` finds out. */
typedef struct {
    _Atomic uint32_t kind;
    _Atomic uint32_t key;
    _Atomic uint32_t vel;
    _Atomic uint32_t value;
} pe_posted_event;

/* A published engine with the events waiting for it. They are made, retired and
 * freed together, so an event can only reach the engine it was posted to.
 *
 *   head     UI -> audio. The next slot to fill.
 *   tail     audio -> UI. The next slot to play.
 *   reset    any -> audio. How many resets have been asked for (high half) and
 *            `head` at the last of them (low half): what was posted before it
 *            is dropped, what came after plays on.
 *   applied_reset,
 *   started  audio only.
 */
typedef struct {
    struct pe_engine *engine;
    _Atomic uint32_t head;
    _Atomic uint32_t tail;
    _Atomic uint64_t reset;
    uint64_t applied_reset;
    bool started;
    pe_posted_event posted[PE_POSTED_EVENTS];
} pe_live_engine;

/* Everything the render block reads or writes.
 *
 * Ownership, field by field:
 *
 *   live              main -> audio. Published with a release store when the
 *                     preset changes; the audio thread loads it once per
 *                     render call. An engine is never destroyed while render
 *                     resources are allocated — the replaced ones are held and
 *                     freed in `deallocateRenderResources` — so the pointer
 *                     the audio thread loads is always live.
 *   params            any -> audio. Float bits, written by the parameter
 *                     tree's value observer, which a host may call from any
 *                     thread.
 *   voices,
 *   peak_*            audio -> any. Metering, read by a UI at its own leisure;
 *                     a stale read is a wrong pixel and nothing else, so these
 *                     are relaxed.
 *   applied           audio -> any. Atomic float bits of the last parameter
 *                     values pushed into the engine, so `appliedParameters`
 *                     can inspect them without a C data race.
 *   event_scratch     audio only.
 */
typedef struct {
    _Atomic(pe_live_engine *) live;
    _Atomic uint32_t params[PE_PARAM_COUNT];
    _Atomic uint32_t voices;
    _Atomic uint32_t peak_left;
    _Atomic uint32_t peak_right;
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

static inline pe_live_engine *pe_state_live(const pe_render_state *s) {
    return atomic_load_explicit(&s->live, memory_order_acquire);
}

static inline void pe_state_set_live(pe_render_state *s, pe_live_engine *live) {
    atomic_store_explicit(&s->live, live, memory_order_release);
}

static inline void pe_live_init(pe_live_engine *e, struct pe_engine *engine) {
    memset(e, 0, sizeof *e);
    e->engine = engine;
}

/* One producer at a time, and never beside `pe_live_request_reset`. False if
 * the queue is full. */
static inline bool pe_live_post(pe_live_engine *e, pe_event_t event) {
    uint32_t head = atomic_load_explicit(&e->head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&e->tail, memory_order_acquire);
    uint32_t reset_at =
        (uint32_t)atomic_load_explicit(&e->reset, memory_order_relaxed);
    if (head - tail >= PE_POSTED_EVENTS && head - reset_at >= PE_POSTED_EVENTS)
        return false;
    pe_posted_event *slot = &e->posted[head % PE_POSTED_EVENTS];
    atomic_store_explicit(&slot->kind, event.kind, memory_order_release);
    atomic_store_explicit(&slot->key, event.key, memory_order_release);
    atomic_store_explicit(&slot->vel, event.vel, memory_order_release);
    atomic_store_explicit(&slot->value, pe_float_to_bits(event.value),
                          memory_order_release);
    atomic_store_explicit(&e->head, head + 1, memory_order_release);
    return true;
}

/* Asks the next render to reset the engine. */
static inline void pe_live_request_reset(pe_live_engine *e) {
    uint64_t count =
        (atomic_load_explicit(&e->reset, memory_order_relaxed) >> 32) + 1;
    uint32_t head = atomic_load_explicit(&e->head, memory_order_relaxed);
    atomic_store_explicit(&e->reset, count << 32 | head, memory_order_release);
}

/* Audio thread, first thing in a render: carries out a reset that was asked
 * for. True if the engine is new or was reset, and wants its pedals back.
 * `*end` is where this render's posted events stop; it is read before the reset,
 * so nothing posted after a reset this render has not seen is among them. */
static inline bool pe_live_begin(pe_live_engine *e, uint32_t *end) {
    *end = atomic_load_explicit(&e->head, memory_order_acquire);
    uint64_t reset = atomic_load_explicit(&e->reset, memory_order_acquire);
    bool fresh = !e->started;
    e->started = true;
    if (reset == e->applied_reset) return fresh;
    e->applied_reset = reset;
    pe_reset(e->engine);
    uint32_t tail = atomic_load_explicit(&e->tail, memory_order_relaxed);
    if ((int32_t)((uint32_t)reset - tail) > 0)
        atomic_store_explicit(&e->tail, (uint32_t)reset, memory_order_release);
    return true;
}

/* Audio thread: the next posted event before `end`. */
static inline bool pe_live_take(pe_live_engine *e, uint32_t end,
                                pe_event_t *event) {
    uint32_t tail = atomic_load_explicit(&e->tail, memory_order_relaxed);
    if ((int32_t)(end - tail) <= 0) return false;
    pe_posted_event *slot = &e->posted[tail % PE_POSTED_EVENTS];
    event->kind = atomic_load_explicit(&slot->kind, memory_order_acquire);
    event->key = atomic_load_explicit(&slot->key, memory_order_acquire);
    event->vel = atomic_load_explicit(&slot->vel, memory_order_acquire);
    event->value = pe_bits_to_float(
        atomic_load_explicit(&slot->value, memory_order_acquire));
    /* A reset since `pe_live_begin` dropped it, and may have reused its slot. */
    if (atomic_load_explicit(&e->reset, memory_order_acquire) != e->applied_reset)
        return false;
    atomic_store_explicit(&e->tail, tail + 1, memory_order_release);
    return true;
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
