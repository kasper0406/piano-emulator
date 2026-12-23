//  AudioHost.swift — the standalone app hosting its own AUv3.
//
//  `DISTRIBUTION.md` §Architecture: "The standalone app should host its own
//  AUv3 through `AVAudioEngine` rather than linking the engine a second way.
//  One code path gets exercised twice, and any bug that only shows up under AU
//  semantics shows up in our own app first."
//
//  That is what this does, and it is worth being exact about *which* path is
//  running, because there are two and they are not equally good:
//
//  1. **The appex.** `AVAudioUnitComponentManager` finds the instrument because
//     PluginKit registered the extension inside this very app bundle, and
//     `AVAudioUnit.instantiate` loads it — out of process, exactly as Logic
//     would. This is the path the milestone is about, and the one the window
//     reports when it is live.
//  2. **In process.** PluginKit has not registered the appex — a fresh build
//     that has never been launched from `/Applications`, or a machine where
//     registration has not caught up — so the app registers the *same*
//     `AUAudioUnit` subclass under the *same* component description with
//     `AUAudioUnit.registerSubclass` and instantiates that instead.
//
//  The fallback is not a second implementation: `AVAudioEngine`, `AVAudioUnit`,
//  the parameter tree, the preset list and the render block are identical, and
//  only the provider differs. It exists because App Review 4.2.3(i) asks the
//  app to work on its own, and "the plugin is not registered yet" is not an
//  acceptable reason for a piano to be silent. Which one is live is on screen.
//
//  SPDX-License-Identifier: MIT

import AVFoundation
import AudioToolbox
import CPianoEmulator
import CoreMIDI
import Foundation
import SwiftUI
import os

@MainActor
public final class AudioHost: ObservableObject {
    public enum Hosting: String {
        case appex = "AUv3 app extension, out of process"
        case inProcess = "registered in process — the appex is not registered yet"
    }

    @Published public private(set) var controller: PianoController?
    @Published public private(set) var hosting: Hosting?
    @Published public private(set) var statusLine = "starting the audio engine…"
    @Published public private(set) var midiPath = ""
    @Published public private(set) var failure: String?
    @Published public private(set) var midiSources: [String] = []

    private let engine: AVAudioEngine
    private let description: AudioComponentDescription
    /// Everything that changes the engine runs here, in order. Starting it
    /// builds the piano — hundreds of milliseconds — so not on the main thread,
    /// or the window is frozen while the piano is strung.
    private let graphQueue = DispatchQueue(label: "dev.pianoemulator.graph", qos: .userInitiated)
    /// Between `start` and `stop`, whether or not the engine has got there yet.
    private var wanted = false
    /// Counts the stops: a start that one of them overtook is not the next one's.
    private var session = 0
    private var instantiating = false
    private var audioUnit: AVAudioUnit?
    private var configurationObserver: NSObjectProtocol?
    private var sender: AUMIDISender?
    private var midi: MIDIInput?

    private static let log = Logger(subsystem: "dev.pianoemulator.app", category: "AudioHost")

    public init(
        engine: AVAudioEngine = AVAudioEngine(),
        description: AudioComponentDescription = PianoIdentity.componentDescription
    ) {
        self.engine = engine
        self.description = description
    }

    /// Starts the instrument, or does nothing if it is already started. The
    /// audio unit is made once and kept across `stop`.
    public func start() {
        guard !wanted else { return }
        wanted = true
        failure = nil
        // The engine stops itself when the output device changes, or changes
        // its rate, and says so on a thread of its own.
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in
            DispatchQueue.main.async { self?.run() }
        }
        if audioUnit != nil {
            run()
        } else if !instantiating {
            instantiate()
        }
    }

    public func stop() {
        guard wanted else { return }
        wanted = false
        session += 1
        if let configurationObserver {
            NotificationCenter.default.removeObserver(configurationObserver)
        }
        configurationObserver = nil
        midi?.stop()
        midi = nil
        let engine = self.engine
        graphQueue.async { engine.stop() }
    }

    private func instantiate() {
        let existing = AVAudioUnitComponentManager.shared().components(matching: description)
        if existing.isEmpty {
            AUAudioUnit.registerSubclass(
                PianoAudioUnit.self, as: description, name: PianoIdentity.displayName,
                version: PianoIdentity.version)
            hosting = .inProcess
        } else {
            hosting = .appex
        }
        statusLine = "loading the instrument…"

        instantiating = true
        AVAudioUnit.instantiate(with: description, options: []) { [weak self] unit, error in
            DispatchQueue.main.async {
                guard let self else { return }
                self.instantiating = false
                guard let unit else {
                    self.stop()
                    self.failure =
                        error?.localizedDescription ?? "the audio unit could not be instantiated"
                    self.statusLine = "no instrument"
                    return
                }
                self.audioUnit = unit
                self.run()
            }
        }
    }

    /// Brings the engine up at the hardware's present rate, if it is not
    /// already.
    private func run() {
        guard wanted, let unit = audioUnit else { return }
        if controller == nil { statusLine = "stringing the piano…" }
        let engine = self.engine
        let session = self.session
        graphQueue.async { [weak self] in
            let outcome = Result { try AudioHost.connectAndStart(engine, unit) }
            DispatchQueue.main.async {
                guard let self, self.session == session else { return }
                self.didRun(unit, outcome)
            }
        }
    }

    /// Connects the instrument at the output's own rate, so that the only
    /// resampler in the path is the one behind the C ABI, and starts the
    /// engine. Returns the rate the instrument runs at.
    private nonisolated static func connectAndStart(
        _ engine: AVAudioEngine, _ unit: AVAudioUnit
    ) throws -> Double {
        let output = engine.outputNode.outputFormat(forBus: 0)
        // Zero of either is how the output says there is no device.
        guard output.channelCount > 0, output.sampleRate > 0, output.sampleRate.isFinite,
            let format = AVAudioFormat(
                standardFormatWithSampleRate: output.sampleRate, channels: 2)
        else {
            throw NSError(
                domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FormatNotSupported),
                userInfo: [NSLocalizedDescriptionKey: "there is no audio output device"])
        }
        if engine.isRunning, unit.outputFormat(forBus: 0) == format { return format.sampleRate }
        engine.stop()
        if unit.engine == nil { engine.attach(unit) }
        engine.connect(unit, to: engine.mainMixerNode, format: format)
        engine.connect(engine.mainMixerNode, to: engine.outputNode, format: output)
        engine.prepare()
        try engine.start()
        return unit.auAudioUnit.outputBusses[0].format.sampleRate
    }

    private func didRun(_ unit: AVAudioUnit, _ outcome: Result<Double, Error>) {
        switch outcome {
        case .failure(let error):
            failure = error.localizedDescription
            statusLine = "the audio engine did not start"
            return
        case .success(let rate):
            failure = nil
            statusLine = String(
                format: "%.0f Hz — %@", rate,
                rate == Double(PE_ENGINE_SAMPLE_RATE)
                    ? "the boundary resampler is bypassed: this is the offline render, sample for sample"
                    : "boundary-resampled from the engine's own 48 kHz")
        }
        if midi == nil {
            // What was down when `stop` was called has nobody holding it.
            controller?.panic()
        } else {
            sender?.resendPedals()
        }
        if controller == nil {
            let sender = AUMIDISender(unit: unit)
            self.sender = sender
            let controller = PianoController(audioUnit: unit.auAudioUnit)
            controller.noteSink = sender
            self.controller = controller
            midiPath = sender.pathDescription
        }
        if midi == nil, let sender { startMIDI(into: sender) }
    }

    private func startMIDI(into sender: AUMIDISender) {
        let midi = MIDIInput(held: sender.held)
        midi.onEventList = { [weak sender] list in sender?.send(eventList: list) }
        midi.onRelease = { [weak sender] in sender?.send(status: $0, d1: $1, d2: $2) }
        midi.onSourcesChanged = { [weak self] names in self?.midiSources = names }
        midi.start()
        self.midi = midi
    }
}

/// Everything the app has to say to the audio unit that is not a parameter.
///
/// Three routes, tried in the order that keeps the most resolution: the UMP
/// event-list block (a 16-bit velocity survives it), the byte-oriented block,
/// and `AVAudioUnitMIDIInstrument`, which is what `AVAudioUnit.instantiate`
/// hands back for an `aumu` component and is always there.
///
/// **Not main-actor-isolated on purpose.** `send(eventList:)` is called on Core
/// MIDI's own receive thread and must not hop: every stored property is a `let`
/// written once in `init`, and the three routes are the AU's own thread-safe
/// blocks.
final class AUMIDISender: PianoNoteSink, @unchecked Sendable {
    private let instrument: AVAudioUnitMIDIInstrument?
    private let eventListBlock: AUMIDIEventListBlock?
    private let eventBlock: AUScheduleMIDIEventBlock?

    let pathDescription: String
    /// What the keyboards and the screen hold, which the panic button lets go of.
    let held = HeldBySource()

    init(unit: AVAudioUnit) {
        let auAudioUnit = unit.auAudioUnit
        instrument = unit as? AVAudioUnitMIDIInstrument
        eventListBlock = auAudioUnit.scheduleMIDIEventListBlock
        eventBlock = auAudioUnit.scheduleMIDIEventBlock
        if eventListBlock != nil {
            pathDescription = "MIDI 2.0 event lists"
        } else if eventBlock != nil {
            pathDescription = "MIDI 1.0 event block"
        } else if instrument != nil {
            pathDescription = "MIDI 1.0 through AVAudioUnitMIDIInstrument"
        } else {
            pathDescription = "no MIDI path — this is a bug"
        }
    }

    /// A whole `MIDIEventList` straight from Core MIDI, unopened where it can
    /// be. Called on the Core MIDI receive thread.
    func send(eventList: UnsafePointer<MIDIEventList>) {
        if let eventListBlock {
            _ = eventListBlock(AUEventSampleTimeImmediate, 0, eventList)
            return
        }
        // No event-list block: unpack the UMP into MIDI 1.0 bytes, which is the
        // only shape the older routes take.
        MIDITranslation.parse(eventList) { sendTranslated($0) }
    }

    /// A `pe_event_t` that has already been translated, put back onto the wire
    /// as MIDI 1.0. Lossy for a fine-lane velocity, which is exactly why the
    /// event-list route above is tried first.
    private func sendTranslated(_ event: pe_event_t) {
        switch event.kind {
        case MIDITranslation.Kind.noteOn:
            send(status: 0x90, d1: UInt8(event.key & 0x7F), d2: UInt8(min(event.vel, 127)))
        case MIDITranslation.Kind.noteOff:
            send(status: 0x80, d1: UInt8(event.key & 0x7F), d2: UInt8(min(event.vel, 127)))
        case MIDITranslation.Kind.sustain:
            send(status: 0xB0, d1: 64, d2: UInt8(max(0, min(127, event.value * 127))))
        case MIDITranslation.Kind.sostenuto:
            send(status: 0xB0, d1: 66, d2: event.value != 0 ? 127 : 0)
        case MIDITranslation.Kind.unaCorda:
            send(status: 0xB0, d1: 67, d2: event.value != 0 ? 127 : 0)
        case MIDITranslation.Kind.allNotesOff:
            send(status: 0xB0, d1: 123, d2: 0)
        case MIDITranslation.Kind.allSoundOff:
            send(status: 0xB0, d1: 120, d2: 0)
        default:
            break
        }
    }

    func send(status: UInt8, d1: UInt8, d2: UInt8) {
        if let eventListBlock {
            AUMIDISender.withEventList(status, d1, d2) {
                _ = eventListBlock(AUEventSampleTimeImmediate, 0, $0)
            }
            return
        }
        if let eventBlock {
            var bytes: (UInt8, UInt8, UInt8) = (status, d1, d2)
            withUnsafeBytes(of: &bytes) { raw in
                eventBlock(
                    AUEventSampleTimeImmediate, 0, 3,
                    raw.baseAddress!.assumingMemoryBound(to: UInt8.self))
            }
            return
        }
        instrument?.sendMIDIEvent(status, data1: d1, data2: d2)
    }

    /// One MIDI 1.0 channel-voice message as a single-word UMP on group 0:
    /// `[mt=2][group=0][status|channel][d1][d2]`.
    private static func withEventList(
        _ status: UInt8, _ d1: UInt8, _ d2: UInt8, _ body: (UnsafePointer<MIDIEventList>) -> Void
    ) {
        var list = MIDIEventList()
        var word: UInt32 = (0x2 << 28) | (UInt32(status) << 16) | (UInt32(d1) << 8) | UInt32(d2)
        withUnsafeMutablePointer(to: &list) {
            let packet = MIDIEventListInit($0, ._1_0)
            _ = MIDIEventListAdd($0, MemoryLayout<MIDIEventList>.size, packet, 0, 1, &word)
            body($0)
        }
    }

    /// What is played on screen goes the way of a keyboard's MIDI, so that the
    /// piano hears it in the order `held` has it. The pedals too: a parameter
    /// moved in the same render as a MIDI pedal is applied before it, whichever
    /// came last.
    private func playOnScreen(_ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        AUMIDISender.withEventList(status, d1, d2) {
            held.receive($0, from: HeldBySource.panel, forward: send(eventList:))
        }
    }

    func noteOn(key: UInt8, velocity: UInt8) { playOnScreen(0x90, key, velocity) }

    func noteOff(key: UInt8, velocity: UInt8) { playOnScreen(0x80, key, velocity) }

    func movePedal(_ controller: UInt8, to position: Float) -> Bool {
        if position.isFinite {
            playOnScreen(0xB0, controller, UInt8((min(max(position, 0), 1) * 127).rounded()))
        }
        return true
    }

    func pedalPosition(_ controller: UInt8) -> Float? { held.position(controller) }

    func resendPedals() { held.resendPedals(send) }

    @discardableResult
    func allNotesOff() -> Bool {
        held.releaseAll {
            send(status: 0xB0, d1: 123, d2: 0)
            send(status: 0xB0, d1: 121, d2: 0)
        }
        return true
    }
}
