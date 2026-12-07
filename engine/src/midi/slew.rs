//! Sustain-pedal slew limiter and worker ticker.
//!
//! Platform-independent so the rate limiter and its queue-saturation retry
//! semantics are compiled and tested on every OS, and reused by `midi::live`
//! on macOS.

use crate::types::{Event, PedalEvent, BLOCK, SAMPLE_RATE};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Event delivery sink returning `true` if the event was accepted (e.g. pushed
/// into the engine's SPSC queue) or `false` if the sink was saturated and
/// delivery should be retried on the next tick.
pub(crate) type FallibleEventSink = Arc<dyn Fn(Event) -> bool + Send + Sync + 'static>;

/// A rate limiter on the sustain pedal, in position units per second.
///
/// It is a *rate* limiter and not a smoother: a small step still lands quickly,
/// a full stamp takes [`Slew::TRAVEL_S`], and the value always arrives exactly
/// on the target rather than approaching it. That matters because the pedal's
/// end points are physical — fully up is dampers on strings — and an
/// exponential smoother would never quite get there.
#[derive(Clone, Copy, Debug)]
pub struct Slew {
    current: f32,
    target: f32,
}

impl Slew {
    /// Seconds for the pedal to travel its whole range.
    ///
    /// `DISTRIBUTION.md`'s "~15 ms". It is long enough that the 128 positions of
    /// a 7-bit CC 64 stop being a staircase — one step is 118 µs of travel,
    /// well inside the damper's own 10 ms ramp — and short enough that a real
    /// stamp is not softened: a pianist's fastest pedal is about 60 ms.
    pub const TRAVEL_S: f32 = 0.015;

    /// The interval the pedal is re-sent at while it is moving.
    ///
    /// One engine block. Sending faster cannot help: `DECISIONS.md` 55 applies
    /// an event at the start of the next block, so two positions inside one
    /// block are one position with the first thrown away.
    pub const TICK: Duration =
        Duration::from_nanos((BLOCK as f64 / SAMPLE_RATE as f64 * 1.0e9) as u64);

    pub fn new(initial: f32) -> Slew {
        Slew {
            current: initial,
            target: initial,
        }
    }

    pub fn position(&self) -> f32 {
        self.current
    }

    pub fn set_target(&mut self, target: f32) {
        self.target = target.clamp(0.0, 1.0);
    }

    /// True when the pedal has arrived and there is nothing left to send.
    pub fn settled(&self) -> bool {
        self.current == self.target
    }

    /// Advances by `dt` seconds. Returns the new position if it moved.
    pub fn advance(&mut self, dt: f32) -> Option<f32> {
        if self.settled() || !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let step = dt / Self::TRAVEL_S;
        let delta = self.target - self.current;
        self.current = if delta.abs() <= step {
            self.target
        } else {
            self.current + step * delta.signum()
        };
        Some(self.current)
    }
}

/// Time and wait source for [`PedalSlew`], abstracted so tests can drive time
/// deterministically (e.g. simulating an idle gap before a pedal move).
pub(crate) trait SlewClock: Send + 'static {
    type Instant: Copy;

    fn now(&self) -> Self::Instant;

    fn elapsed(&self, since: Self::Instant, now: Self::Instant) -> Duration;

    fn wait<'a>(
        &self,
        condvar: &Condvar,
        guard: MutexGuard<'a, SlewState>,
    ) -> MutexGuard<'a, SlewState> {
        condvar.wait(guard).unwrap_or_else(|e| e.into_inner())
    }

    fn wait_tick<'a>(
        &self,
        condvar: &Condvar,
        guard: MutexGuard<'a, SlewState>,
        tick: Duration,
    ) -> MutexGuard<'a, SlewState> {
        match condvar.wait_timeout(guard, tick) {
            Ok((g, _)) => g,
            Err(poisoned) => poisoned.into_inner().0,
        }
    }
}

struct SystemClock;

impl SlewClock for SystemClock {
    type Instant = Instant;

    fn now(&self) -> Instant {
        Instant::now()
    }

    fn elapsed(&self, since: Instant, now: Instant) -> Duration {
        now.saturating_duration_since(since)
    }
}

/// The slew's ticker: one thread, asleep until the pedal moves (or until a
/// rejected final endpoint has been delivered).
#[allow(dead_code)]
pub(crate) struct PedalSlew {
    shared: Arc<(Mutex<SlewState>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

pub(crate) struct SlewState {
    slew: Slew,
    stopping: bool,
}

#[allow(dead_code)]
impl PedalSlew {
    pub(crate) fn start(sink: FallibleEventSink) -> PedalSlew {
        Self::start_with_clock(sink, SystemClock)
    }

    pub(crate) fn start_with_clock<C: SlewClock>(
        sink: FallibleEventSink,
        clock: C,
    ) -> PedalSlew {
        let shared = Arc::new((
            Mutex::new(SlewState {
                slew: Slew::new(0.0),
                stopping: false,
            }),
            Condvar::new(),
        ));
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("pedal-slew".to_string())
            .spawn(move || {
                let (lock, condvar) = &*worker;
                let mut last = clock.now();
                let mut just_settled = false;
                let mut pending_endpoint: Option<f32> = None;
                loop {
                    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if just_settled && pending_endpoint.is_none() && !state.slew.settled() {
                        // A new target arrived while `sink` was running after
                        // the previous ramp finished; re-anchor the clock so
                        // time spent in `sink` does not eat into the new ramp.
                        last = clock.now();
                    }
                    let (position, is_endpoint) = loop {
                        if state.stopping {
                            return;
                        }
                        let is_idle = state.slew.settled() && pending_endpoint.is_none();
                        state = if is_idle {
                            // Nothing to do until a pedal message arrives.
                            clock.wait(condvar, state)
                        } else {
                            let wait = if pending_endpoint.is_some() {
                                let since = clock.elapsed(last, clock.now());
                                Slew::TICK.saturating_sub(since).max(Duration::from_nanos(1))
                            } else {
                                Slew::TICK
                            };
                            clock.wait_tick(condvar, state, wait)
                        };
                        if state.stopping {
                            return;
                        }
                        if is_idle {
                            // Re-anchor the clock when leaving idle so the time
                            // spent asleep does not count toward travel time.
                            if !state.slew.settled() {
                                last = clock.now();
                            }
                            continue;
                        }
                        let now = clock.now();
                        let elapsed = clock.elapsed(last, now);
                        if let Some(ep) = pending_endpoint {
                            // Deliver the rejected endpoint before advancing
                            // any subsequent gesture so a fast re-pedal cannot
                            // skip the fully seated/lifted position between
                            // gestures.
                            if elapsed >= Slew::TICK {
                                last = now;
                                break (ep, true);
                            }
                            continue;
                        }
                        if !state.slew.settled() {
                            last = now;
                            if let Some(position) = state.slew.advance(elapsed.as_secs_f32()) {
                                let settled = state.slew.settled();
                                break (position, settled);
                            }
                        }
                    };
                    // Release the mutex before invoking `sink` so callbacks
                    // cannot deadlock on re-entrant `set_target` calls or hold
                    // up the Core MIDI receive thread.
                    drop(state);
                    let delivered = sink(Event::Pedal(PedalEvent::Sustain(position)));
                    if delivered {
                        pending_endpoint = None;
                        just_settled = is_endpoint;
                    } else if is_endpoint {
                        pending_endpoint = Some(position);
                        just_settled = true;
                    } else {
                        just_settled = false;
                    }
                }
            })
            .expect("spawning the pedal slew thread");
        PedalSlew {
            shared,
            thread: Some(thread),
        }
    }

    /// Called from the Core MIDI callback thread. Takes a lock and notifies;
    /// allocates nothing.
    pub(crate) fn set_target(&self, position: f32) {
        let (lock, condvar) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.slew.set_target(position);
        }
        condvar.notify_one();
    }
}

impl Drop for PedalSlew {
    fn drop(&mut self) {
        let (lock, condvar) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.stopping = true;
        }
        condvar.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    /// A full stamp takes the stated travel time, and lands exactly on the
    /// target rather than approaching it.
    #[test]
    fn the_pedal_takes_the_stated_time_to_travel_its_whole_range() {
        let mut slew = Slew::new(0.0);
        slew.set_target(1.0);
        let dt = Slew::TICK.as_secs_f32();
        let mut elapsed = 0.0;
        let mut positions = Vec::new();
        while let Some(p) = slew.advance(dt) {
            elapsed += dt;
            positions.push(p);
        }
        assert_eq!(slew.position(), 1.0, "the pedal never quite arrived");
        assert!(
            (elapsed - Slew::TRAVEL_S).abs() <= dt,
            "full travel took {elapsed} s, not {} s",
            Slew::TRAVEL_S
        );
        // Enough intermediate positions that the 7-bit staircase is gone: one
        // CC step is 1/127 of the range and the slew emits several inside it.
        assert!(
            positions.len() >= 5,
            "only {} positions in a full stamp",
            positions.len()
        );
        assert!(positions.windows(2).all(|w| w[1] > w[0]));
    }

    /// A rate limiter, not a smoother: a small move costs proportionally less
    /// time, so a light pedal touch is not delayed by the same 15 ms.
    #[test]
    fn a_small_move_is_not_slowed_to_a_full_travel() {
        let mut slew = Slew::new(0.5);
        slew.set_target(0.6);
        let dt = 0.001;
        let mut ticks = 0;
        while slew.advance(dt).is_some() {
            ticks += 1;
        }
        assert_eq!(slew.position(), 0.6);
        assert!(
            (ticks as f32 * dt - 0.1 * Slew::TRAVEL_S).abs() <= dt,
            "a tenth of the travel took {ticks} ms"
        );
    }

    /// A target that moves mid-travel is followed, in both directions, without
    /// overshoot — a pianist reversing the pedal is normal playing.
    #[test]
    fn a_reversal_mid_travel_is_followed_without_overshoot() {
        let mut slew = Slew::new(0.0);
        slew.set_target(1.0);
        let dt = Slew::TICK.as_secs_f32();
        slew.advance(dt);
        slew.advance(dt);
        let midway = slew.position();
        assert!(midway > 0.0 && midway < 1.0);
        slew.set_target(0.0);
        let mut positions = Vec::new();
        while let Some(p) = slew.advance(dt) {
            positions.push(p);
        }
        assert_eq!(slew.position(), 0.0);
        assert!(positions.windows(2).all(|w| w[1] < w[0]));
        assert!(positions.iter().all(|&p| (0.0..=midway).contains(&p)));
    }

    /// A settled pedal produces nothing at all, so an idle instrument puts no
    /// events on the queue.
    #[test]
    fn a_settled_pedal_is_silent_on_the_queue() {
        let mut slew = Slew::new(0.25);
        assert!(slew.settled());
        assert_eq!(slew.advance(1.0), None);
        slew.set_target(0.25);
        assert_eq!(slew.advance(1.0), None);
        slew.set_target(1.0);
        assert_eq!(slew.advance(0.0), None);
        assert_eq!(slew.advance(-0.01), None);
        assert_eq!(slew.advance(f32::NAN), None);
    }

    #[derive(Clone)]
    struct FakeClock {
        now_ns: Arc<AtomicU64>,
        idle: Arc<(Mutex<bool>, Condvar)>,
    }

    impl FakeClock {
        fn new() -> Self {
            FakeClock {
                now_ns: Arc::new(AtomicU64::new(0)),
                idle: Arc::new((Mutex::new(false), Condvar::new())),
            }
        }

        fn advance(&self, delta: Duration) {
            self.now_ns.fetch_add(delta.as_nanos() as u64, Ordering::SeqCst);
        }

        fn wait_until_idle(&self) {
            let (lock, cv) = &*self.idle;
            let mut waiting = lock.lock().unwrap();
            while !*waiting {
                waiting = cv.wait(waiting).unwrap();
            }
        }
    }

    impl SlewClock for FakeClock {
        type Instant = u64;

        fn now(&self) -> u64 {
            self.now_ns.load(Ordering::SeqCst)
        }

        fn elapsed(&self, since: u64, now: u64) -> Duration {
            Duration::from_nanos(now.saturating_sub(since))
        }

        fn wait<'a>(
            &self,
            condvar: &Condvar,
            guard: MutexGuard<'a, SlewState>,
        ) -> MutexGuard<'a, SlewState> {
            {
                let (lock, cv) = &*self.idle;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
            let result = condvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            {
                let (lock, _) = &*self.idle;
                *lock.lock().unwrap() = false;
            }
            result
        }

        fn wait_tick<'a>(
            &self,
            _condvar: &Condvar,
            guard: MutexGuard<'a, SlewState>,
            tick: Duration,
        ) -> MutexGuard<'a, SlewState> {
            self.advance(tick);
            guard
        }
    }

    /// After an idle period longer than `Slew::TRAVEL_S` (50 ms here), a full
    /// pedal stamp must still slew across multiple intermediate positions
    /// rather than jumping straight to 1.0 in one step.
    #[test]
    fn the_slew_is_honoured_after_a_fifty_millisecond_idle() {
        let clock = FakeClock::new();
        let (tx, rx) = std::sync::mpsc::channel();
        let slew = PedalSlew::start_with_clock(
            Arc::new(move |event| {
                if let Event::Pedal(PedalEvent::Sustain(p)) = event {
                    let _ = tx.send(p);
                }
                true
            }),
            clock.clone(),
        );

        // Wait until the worker is asleep on `condvar.wait`, then let 50 ms
        // elapse before stamping the pedal.
        clock.wait_until_idle();
        clock.advance(Duration::from_millis(50));
        slew.set_target(1.0);

        let mut positions = Vec::new();
        loop {
            let p = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("slew never finished");
            positions.push(p);
            if p == 1.0 {
                break;
            }
        }
        drop(slew);

        assert!(
            positions.len() >= 5,
            "slew was bypassed after 50 ms idle: got {positions:?}"
        );
        assert!(
            positions[0] < 0.5,
            "first step jumped too far after idle: {positions:?}"
        );
        assert!(positions.windows(2).all(|w| w[1] > w[0]), "{positions:?}");
        assert_eq!(*positions.last().unwrap(), 1.0);
    }

    /// `EventSink` runs with the slew mutex released: a callback that
    /// re-entrantly calls `set_target` (or contends on another lock) must not
    /// deadlock on the non-reentrant `Mutex`.
    #[test]
    fn event_sink_runs_without_holding_the_slew_mutex() {
        let clock = FakeClock::new();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle: Arc<Mutex<Option<Arc<PedalSlew>>>> = Arc::new(Mutex::new(None));
        let reversed = Arc::new(AtomicBool::new(false));

        let sink_handle = Arc::clone(&handle);
        let sink_reversed = Arc::clone(&reversed);
        let slew = Arc::new(PedalSlew::start_with_clock(
            Arc::new(move |event| {
                if let Event::Pedal(PedalEvent::Sustain(p)) = event {
                    // On the very first step, re-entrantly reverse the target
                    // from inside the sink callback. Holding the slew mutex
                    // across `sink` would deadlock here immediately.
                    if !sink_reversed.swap(true, Ordering::SeqCst) {
                        if let Some(s) = sink_handle.lock().unwrap().as_ref() {
                            s.set_target(0.0);
                        }
                    }
                    let _ = tx.send(p);
                }
                true
            }),
            clock.clone(),
        ));
        *handle.lock().unwrap() = Some(Arc::clone(&slew));

        clock.wait_until_idle();
        slew.set_target(1.0);

        let mut positions = Vec::new();
        loop {
            let p = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("deadlocked or stalled during re-entrant sink callback");
            positions.push(p);
            if positions.len() >= 2 && p == 0.0 {
                break;
            }
        }
        *handle.lock().unwrap() = None;
        drop(slew);

        assert!(positions[0] > 0.0 && positions[0] < 1.0, "{positions:?}");
        assert_eq!(*positions.last().unwrap(), 0.0, "{positions:?}");
    }

    /// When the event queue is saturated right as the slew reaches pedal-up
    /// (`0.0`), the worker must NOT mark itself settled and sleep: it must
    /// retain the final endpoint and retry delivery on subsequent ticks until
    /// the queue accepts it.
    #[test]
    fn pedal_slew_retries_final_endpoint_under_queue_saturation() {
        let clock = FakeClock::new();
        let (tx, rx) = std::sync::mpsc::channel();
        let fail_zero_remaining = Arc::new(AtomicUsize::new(3));
        let zero_attempts = Arc::new(AtomicUsize::new(0));

        let fail_flag = Arc::clone(&fail_zero_remaining);
        let attempts_flag = Arc::clone(&zero_attempts);
        let slew = PedalSlew::start_with_clock(
            Arc::new(move |event| {
                if let Event::Pedal(PedalEvent::Sustain(p)) = event {
                    if p == 0.0 {
                        attempts_flag.fetch_add(1, Ordering::SeqCst);
                        let rem = fail_flag.load(Ordering::SeqCst);
                        if rem > 0 {
                            fail_flag.fetch_sub(1, Ordering::SeqCst);
                            return false;
                        }
                    }
                    let _ = tx.send(p);
                }
                true
            }),
            clock.clone(),
        );

        // Press sustain all the way down first.
        clock.wait_until_idle();
        slew.set_target(1.0);
        loop {
            let p = rx.recv_timeout(Duration::from_secs(2)).expect("pedal down");
            if p == 1.0 {
                break;
            }
        }
        clock.wait_until_idle();

        // Release pedal to 0.0: the first 3 attempts to deliver 0.0 fail
        // (simulating a saturated SPSC queue), and the 4th succeeds.
        slew.set_target(0.0);
        loop {
            let p = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("slew lost final pedal-up endpoint after queue saturation");
            if p == 0.0 {
                break;
            }
        }
        clock.wait_until_idle();
        drop(slew);

        assert_eq!(
            zero_attempts.load(Ordering::SeqCst),
            4,
            "expected 3 failed attempts + 1 successful retry for endpoint 0.0"
        );
    }

    /// End-to-end test against a real [`crate::midi::EventInput`] SPSC ring:
    /// filling the queue while `PedalSlew` reaches `0.0` must not lose the
    /// final pedal-up once the audio thread drains the queue.
    #[test]
    fn pedal_slew_delivers_endpoint_after_real_event_queue_drains() {
        use crate::engine::{Engine, EVENT_QUEUE_CAPACITY};
        use crate::midi::EventInput;
        use crate::preset::Preset;

        let (mut engine, sender) = Engine::new(&Preset::default());
        let input = EventInput::new(sender);
        let clock = FakeClock::new();
        let sink_input = input.clone();
        let attempted_zero = Arc::new(AtomicUsize::new(0));
        let attempted_flag = Arc::clone(&attempted_zero);

        let slew = PedalSlew::start_with_clock(
            Arc::new(move |event| {
                if matches!(event, Event::Pedal(PedalEvent::Sustain(p)) if p == 0.0) {
                    attempted_flag.fetch_add(1, Ordering::SeqCst);
                }
                sink_input.send(event)
            }),
            clock.clone(),
        );

        // Move sustain to 1.0 and drain into engine.
        clock.wait_until_idle();
        slew.set_target(1.0);
        let (mut l, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
        for _ in 0..200 {
            engine.process(&mut l, &mut r);
            if engine.pedals().sustain() == 1.0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(engine.pedals().sustain(), 1.0);
        clock.wait_until_idle();

        // Saturate the SPSC queue completely before releasing the pedal to 0.0.
        for _ in 0..EVENT_QUEUE_CAPACITY {
            assert!(input.send(Event::Pedal(PedalEvent::UnaCorda(false))));
        }
        assert!(
            !input.send(Event::Pedal(PedalEvent::UnaCorda(false))),
            "queue should be full"
        );

        slew.set_target(0.0);
        // Wait until the worker has tried (and failed) to push Sustain(0.0).
        let deadline = Instant::now() + Duration::from_secs(2);
        while attempted_zero.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            attempted_zero.load(Ordering::SeqCst) >= 1,
            "slew never reached endpoint 0.0 while queue was full"
        );

        // Drain the engine queue; the worker must retry and deliver Sustain(0.0).
        let deadline = Instant::now() + Duration::from_secs(2);
        while engine.pedals().sustain() != 0.0 && Instant::now() < deadline {
            engine.process(&mut l, &mut r);
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(slew);

        assert_eq!(
            engine.pedals().sustain(),
            0.0,
            "engine missed final Sustain(0.0) after queue drained"
        );
    }

    /// A quick re-pedal arriving right after the queue rejected `Sustain(0.0)`
    /// must still deliver `0.0` before advancing toward the new target so the
    /// engine does not skip the damper-seated boundary between gestures.
    #[test]
    fn quick_repedal_after_rejected_endpoint_still_delivers_endpoint_first() {
        let clock = FakeClock::new();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle: Arc<Mutex<Option<Arc<PedalSlew>>>> = Arc::new(Mutex::new(None));
        let rejected_once = Arc::new(AtomicBool::new(false));

        let sink_handle = Arc::clone(&handle);
        let sink_rejected = Arc::clone(&rejected_once);
        let slew = Arc::new(PedalSlew::start_with_clock(
            Arc::new(move |event| {
                if let Event::Pedal(PedalEvent::Sustain(p)) = event {
                    if p == 0.0 && !sink_rejected.swap(true, Ordering::SeqCst) {
                        // Reject the first 0.0 AND immediately re-pedal to 1.0
                        // before the retry tick fires.
                        if let Some(s) = sink_handle.lock().unwrap().as_ref() {
                            s.set_target(1.0);
                        }
                        return false;
                    }
                    let _ = tx.send(p);
                }
                true
            }),
            clock.clone(),
        ));
        *handle.lock().unwrap() = Some(Arc::clone(&slew));

        // Stamp down to 1.0 first.
        clock.wait_until_idle();
        slew.set_target(1.0);
        loop {
            let p = rx.recv_timeout(Duration::from_secs(2)).expect("down");
            if p == 1.0 {
                break;
            }
        }
        clock.wait_until_idle();

        // Release to 0.0 -> first 0.0 rejected + re-pedals to 1.0.
        slew.set_target(0.0);
        let mut saw_zero = false;
        loop {
            let p = rx.recv_timeout(Duration::from_secs(2)).expect("re-pedal");
            if p == 0.0 {
                saw_zero = true;
            } else if saw_zero && p == 1.0 {
                break;
            }
        }
        *handle.lock().unwrap() = None;
        drop(slew);

        assert!(saw_zero, "rejected 0.0 endpoint was lost during quick re-pedal");
    }
}
