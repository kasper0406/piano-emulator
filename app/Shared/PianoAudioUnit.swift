//  PianoAudioUnit.swift — the AUv3, over the C ABI of `ffi/`.
//
//  The whole plugin is this class plus `MIDITranslation`. It owns a `pe_engine`
//  and nothing else: every voicing number is in the preset, every sample comes
//  out of `pe_render`, and the resampler behind the ABI makes a host at 44.1 or
//  96 kHz the engine's problem rather than ours (`DISTRIBUTION.md` M0).
//
//  ## The thread contract, which is the reason this file is written the way it is
//
//  `piano_emulator.h` states one per function. Three of them shape the code:
//
//  - `pe_render` and `pe_event` are **audio thread**, allocation-free,
//    lock-free, syscall-free. So the render block captures a raw
//    `pe_render_state *` (see `pe_shim.h`) and touches no Swift object: no ARC,
//    no dictionaries, no `Array`, no `String`, no lazy `static let`.
//  - `pe_create` and `pe_load_preset_toml` are **main thread** and take
//    hundreds of milliseconds. A preset change therefore builds a *new* engine
//    off the audio thread, holding no lock while it does, and publishes the
//    pointer with a release store; the replaced engine is not destroyed, it is
//    **retired** and freed in `deallocateRenderResources`. Nothing is ever
//    freed under a live render, so there is no lock in the render path and no
//    wait on the main one.
//  - `pe_reset` must not race a render, and a host may call `reset()` while one
//    is running. So `reset()` only asks, and the next render does it.
//  - `pe_post_event` is the standalone's queue and is not used here at all: a
//    host hands an AUv3 its MIDI on the audio thread, in the render block's
//    event list, so this file calls `pe_event` directly.
//
//  ## Event timing
//
//  One scheduler inside `ffi/` owns host time, 48 kHz engine time, and sinc
//  render-ahead. The render block collects the callback's `AURenderEvent`s
//  with their host-frame offsets into `pe_render_state.event_scratch` and hands
//  them to `pe_render_events` before any resampler chunk is pulled: at 48 kHz
//  this honours the exact 128-frame engine block grid (`DECISIONS.md` 55), and
//  at 44.1 / 96 kHz every event sounds a constant time after its timestamp,
//  which `latency` reports. The trim is not an event: it acts at the engine's
//  next block, that much ahead of a note with the same timestamp.
//
//  SPDX-License-Identifier: MIT

import AVFoundation
import AudioToolbox
import CPianoEmulator
import CoreMIDI
import Foundation
import os

public final class PianoAudioUnit: AUAudioUnit {
    // MARK: - state

    /// Everything the render block touches. One allocation; the render block
    /// only ever sees this pointer.
    private var state: UnsafeMutablePointer<pe_render_state> { stateOwner.pointer }

    /// Frees `state` with the stored properties, which is *after* the
    /// superclass's `dealloc`: that calls `deallocateRenderResources` on a unit
    /// released with its render resources still allocated.
    private final class StateOwner {
        let pointer = UnsafeMutablePointer<pe_render_state>.allocate(capacity: 1)
        init() { pe_state_init(pointer) }
        deinit { pointer.deallocate() }
    }
    private let stateOwner = StateOwner()

    /// Guards the control-plane fields below, off the audio thread. Held only
    /// to read or swap them, never while an engine is being built: `post` takes
    /// it on the UI thread. Never acquired by `internalRenderBlock`.
    private let lifecycleLock = NSLock()

    /// Whether render resources are currently allocated and live engines may be
    /// published to the audio thread. Guarded by `lifecycleLock` so a
    /// concurrent `select` can never publish an engine after
    /// `deallocateRenderResources` begins teardown.
    private var resourcesActive = false

    private typealias LiveEngine = UnsafeMutablePointer<pe_live_engine>

    /// The engine the render block is currently using, with the events `post`ed
    /// to it, as the main thread sees it. `nil` between
    /// `deallocateRenderResources` and the next allocate. Guarded by
    /// `lifecycleLock`.
    private var live: LiveEngine?
    private var liveEngine: OpaquePointer? { live?.pointee.engine }

    /// Engines a preset change replaced. They are still reachable by a render
    /// that was in flight at the moment of the swap, so they are freed at
    /// `deallocateRenderResources` and not before. Guarded by `lifecycleLock`.
    private var retiredEngines: [LiveEngine] = []

    private var scratchLeft: UnsafeMutablePointer<Float>?
    private var scratchRight: UnsafeMutablePointer<Float>?

    /// The instrument the host or the user chose: its TOML and factory number,
    /// which `fullState` saves, and the preset it was chosen as. A state can
    /// carry the number of a factory preset this version does not have. The AU
    /// has an instrument from the moment it exists. Guarded by `lifecycleLock`,
    /// as are the four below.
    private var selected: Choice

    /// `AUAudioUnitPreset` is mutable and a host can hold the ones it is given,
    /// so only the number and the name are kept.
    private struct PresetID {
        let number: Int
        let name: String
        var object: AUAudioUnitPreset {
            let preset = AUAudioUnitPreset()
            preset.number = number
            preset.name = name
            return preset
        }
    }
    private typealias Choice = (text: String, preset: PresetID?, factoryNumber: Int?)

    /// The last choice an engine accepted, which is what plays while the one
    /// asked for is refused.
    private var playable: Choice

    /// Why `selected` (or `unreadState`) is not what is playing.
    private var refusal: String?

    /// A state this version cannot read, kept whole.
    private var unreadState: [String: Any]?

    /// Counts selections, refused ones too, and deallocations. A build that
    /// finishes under a different count than it started under is thrown away.
    private var revision: UInt64 = 0

    /// Held through the whole of an allocation or a deallocation, so that one
    /// waits for the other. Taken before `lifecycleLock`, and by nothing the UI
    /// calls: it is held while an engine is built.
    private let renderResourcesLock = NSLock()

    private static let factoryIDs = PresetLibrary.presets.enumerated().map {
        PresetID(number: $0, name: $1.name)
    }
    private let outputBus: AUAudioUnitBus
    private var _inputBusses: AUAudioUnitBusArray!
    private var _outputBusses: AUAudioUnitBusArray!

    private static let log = Logger(subsystem: "dev.pianoemulator.au", category: "PianoAudioUnit")

    // MARK: - state serialization

    /// Bumped when the *meaning* of a key changes. A state carrying a higher
    /// number is refused rather than half-read (`DISTRIBUTION.md` §Presets and
    /// state), and handed back unchanged by `fullState` (`DECISIONS.md` 615).
    ///
    /// The preset text inside has its own strictness: a field this version does
    /// not know is refused by the engine, and that needs no bump here.
    public static let stateSchemaVersion = 1

    public enum StateKey {
        public static let schemaVersion = "pianoEmulator.schemaVersion"
        public static let abiVersion = "pianoEmulator.abiVersion"
        public static let presetTOML = "pianoEmulator.presetTOML"
        public static let factoryPresetNumber = "pianoEmulator.factoryPresetNumber"
    }

    // MARK: - construction

    public override init(
        componentDescription: AudioComponentDescription,
        options: AudioComponentInstantiationOptions = []
    ) throws {
        guard pe_abi_version() == PE_ABI_VERSION else {
            throw NSError(
                domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FailedInitialization),
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "the linked piano-emulator library and this header disagree about the ABI"
                ])
        }

        // 48 kHz is only the *default* the bus advertises; the host sets its own
        // rate on the bus before `allocateRenderResources`, and the boundary
        // resampler behind `pe_create` takes it from there.
        guard
            let format = AVAudioFormat(
                standardFormatWithSampleRate: Double(PE_ENGINE_SAMPLE_RATE), channels: 2)
        else {
            throw NSError(
                domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FormatNotSupported))
        }
        outputBus = try AUAudioUnitBus(format: format)
        outputBus.maximumChannelCount = 2

        // The bundle is the source of the instrument. If a build has somehow
        // shipped without its presets the AU still works — `pe_create` starts on
        // the library's own built-in default, which `presets/default.toml`
        // round-trips to float for float (`DECISIONS.md` 383) — so the fallback
        // is an empty string meaning "leave the built-in alone".
        playable = (
            PresetLibrary.toml(forPresetNumber: 0) ?? "", PianoAudioUnit.factoryIDs.first, 0
        )
        selected = playable

        try super.init(componentDescription: componentDescription, options: options)

        _inputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [])
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
        maximumFramesToRender = 512
        buildParameterTree()
    }

    deinit {
        if renderResourcesAllocated { deallocateRenderResources() }
    }

    // MARK: - busses and capabilities

    public override var inputBusses: AUAudioUnitBusArray { _inputBusses }
    public override var outputBusses: AUAudioUnitBusArray { _outputBusses }

    /// No inputs, two outputs. An instrument.
    public override var channelCapabilities: [NSNumber]? { [0, 2] }

    public override var canProcessInPlace: Bool { false }

    /// How long the strings ring once the MIDI stops, for a host that decides
    /// from this when to stop calling us. After 30 s a fortissimo bass chord
    /// with the pedal held is 50 dB below its attack on every factory preset
    /// (`DECISIONS.md` 617).
    public override var tailTime: TimeInterval { 30 }

    /// Zero at 48 kHz, where the engine writes the host's buffer directly; at
    /// other rates, the constant delay of a timed event behind the boundary
    /// resampler (`DECISIONS.md` 606). Zero until there is an engine to ask.
    public override var latency: TimeInterval {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        guard let liveEngine else { return 0 }
        return Double(pe_latency_frames(liveEngine)) / pe_host_sample_rate(liveEngine)
    }

    /// Parse UMP from day one (`DISTRIBUTION.md` §MIDI 2.0). Core MIDI does the
    /// 1.0 ↔ 2.0 translation, so advertising 2.0 costs nothing and the 16-bit
    /// velocities of a controller that sends them survive the trip — and the
    /// byte-oriented `AURenderEventMIDI` path is still implemented below, for
    /// hosts that deliver it.
    public override var audioUnitMIDIProtocol: MIDIProtocolID { ._2_0 }

    /// The host may store user presets for us; the base class does it through
    /// `fullState`, which carries the whole preset text.
    public override var supportsUserPresets: Bool { true }

    // MARK: - parameters

    private func buildParameterTree() {
        let sustain = AUParameterTree.createParameter(
            withIdentifier: "sustain", name: "Sustain", address: AUParameterAddress(PE_PARAM_SUSTAIN),
            min: 0, max: 1, unit: .generic, unitName: nil,
            flags: [.flag_IsReadable, .flag_IsWritable], valueStrings: nil,
            dependentParameters: nil)
        let sostenuto = AUParameterTree.createParameter(
            withIdentifier: "sostenuto", name: "Sostenuto",
            address: AUParameterAddress(PE_PARAM_SOSTENUTO),
            min: 0, max: 1, unit: .boolean, unitName: nil,
            flags: [.flag_IsReadable, .flag_IsWritable], valueStrings: nil,
            dependentParameters: nil)
        let unaCorda = AUParameterTree.createParameter(
            withIdentifier: "unaCorda", name: "Una Corda",
            address: AUParameterAddress(PE_PARAM_UNA_CORDA),
            min: 0, max: 1, unit: .boolean, unitName: nil,
            flags: [.flag_IsReadable, .flag_IsWritable], valueStrings: nil,
            dependentParameters: nil)
        let outputTrim = AUParameterTree.createParameter(
            withIdentifier: "outputTrim", name: "Output Trim",
            address: AUParameterAddress(PE_PARAM_OUTPUT_TRIM),
            min: -24, max: 12, unit: .decibels, unitName: nil,
            flags: [.flag_IsReadable, .flag_IsWritable], valueStrings: nil,
            dependentParameters: nil)

        sustain.value = 0
        sostenuto.value = 0
        unaCorda.value = 0
        outputTrim.value = 0

        // Two meters. They are parameters because that is the one channel an
        // AUv3 has that crosses the XPC boundary on demand: the standalone app
        // hosting its own appex reads the same two numbers a DAW would, and the
        // plugin's own view reads them the same way in process.
        let voices = AUParameterTree.createParameter(
            withIdentifier: "activeVoices", name: "Active Voices",
            address: PianoParameter.voices,
            min: 0, max: 88, unit: .generic, unitName: nil,
            flags: [.flag_IsReadable, .flag_MeterReadOnly], valueStrings: nil,
            dependentParameters: nil)
        let peak = AUParameterTree.createParameter(
            withIdentifier: "peakLevel", name: "Peak Level", address: PianoParameter.peak,
            min: -120, max: 6, unit: .decibels, unitName: nil,
            flags: [.flag_IsReadable, .flag_MeterReadOnly], valueStrings: nil,
            dependentParameters: nil)

        let tree = AUParameterTree.createTree(withChildren: [
            sustain, sostenuto, unaCorda, outputTrim, voices, peak,
        ])

        // The observers capture the raw state pointer and nothing else: a host
        // may call them from any thread, including the audio one, and a
        // captured `self` would put ARC traffic there.
        let stateRef = state
        tree.implementorValueObserver = { parameter, value in
            guard parameter.address < AUParameterAddress(PE_PARAM_COUNT) else { return }
            pe_state_set_param(stateRef, Int32(parameter.address), value)
        }
        tree.implementorValueProvider = { parameter in
            switch parameter.address {
            case PianoParameter.voices:
                return AUValue(pe_state_voices(stateRef))
            case PianoParameter.peak:
                let peak = max(pe_state_peak_left(stateRef), pe_state_peak_right(stateRef))
                return peak > 0 ? 20 * log10f(peak) : -120
            default:
                guard parameter.address < AUParameterAddress(PE_PARAM_COUNT) else { return 0 }
                return pe_state_param(stateRef, Int32(parameter.address))
            }
        }
        tree.implementorStringFromValueCallback = { parameter, valuePointer in
            let value = valuePointer?.pointee ?? parameter.value
            switch parameter.address {
            case PianoParameter.sustain:
                return String(format: "%.0f %%", value * 100)
            case PianoParameter.sostenuto, PianoParameter.unaCorda:
                return value >= 0.5 ? "Down" : "Up"
            case PianoParameter.voices:
                return String(format: "%.0f", value)
            default:
                return String(format: "%+.1f dB", value)
            }
        }

        parameterTree = tree
        // Push the initial values through the observer so the render block's
        // first comparison has something true to compare against.
        for parameter in tree.allParameters where parameter.address < AUParameterAddress(PE_PARAM_COUNT) {
            pe_state_set_param(state, Int32(parameter.address), parameter.value)
        }
    }

    // MARK: - presets

    public override var factoryPresets: [AUAudioUnitPreset]? {
        PianoAudioUnit.factoryIDs.map(\.object)
    }

    /// The preset that is playing, or being built. `nil` when the instrument
    /// came from a state that names none, and when the one that was asked for
    /// was refused (`presetError`): neither its name nor the previous one's
    /// would be true of both the sound and the saved state.
    public override var currentPreset: AUAudioUnitPreset? {
        get {
            lifecycleLock.lock()
            defer { lifecycleLock.unlock() }
            return refusal == nil ? selected.preset?.object : nil
        }
        set {
            guard let newValue else {
                changingPreset {
                    // What was refused is kept as it is, and names none already.
                    guard refusal == nil else { return }
                    selected.preset = nil
                    selected.factoryNumber = nil
                }
                return
            }
            let number = newValue.number
            if number >= 0 {
                // By number: the name is ours, whatever the host calls it.
                guard let toml = PresetLibrary.toml(forPresetNumber: number) else {
                    PianoAudioUnit.log.error("factory preset \(number) is not in the bundle")
                    return
                }
                select((toml, PianoAudioUnit.factoryIDs[number], number))
            } else {
                let preset = PresetID(number: number, name: newValue.name)
                // A user preset: the base class hands its saved `fullState`
                // back through `presetState`.
                do {
                    restore(try presetState(for: newValue), as: preset)
                } catch {
                    PianoAudioUnit.log.error(
                        "user preset \(preset.name) is unreadable: \(error.localizedDescription)")
                }
            }
        }
    }

    /// Why the instrument that was asked for is not the one playing, or `nil`.
    /// `fullState` keeps returning what was asked for until another preset is
    /// chosen, so saving the project does not lose it. Observable.
    @objc public dynamic var presetError: String? {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        return refusal
    }

    /// Makes a change to the fields `currentPreset` and `presetError` are
    /// computed from, under the lock, and tells their observers outside it.
    private func changingPreset(_ change: () -> Void) {
        presetWillChange()
        lifecycleLock.lock()
        change()
        lifecycleLock.unlock()
        presetDidChange()
    }

    /// An observer may call anything here, so never under a lock.
    private func presetWillChange() {
        willChangeValue(forKey: "currentPreset")
        willChangeValue(forKey: "presetError")
    }

    private func presetDidChange() {
        didChangeValue(forKey: "presetError")
        didChangeValue(forKey: "currentPreset")
    }

    // MARK: - state

    public override var fullState: [String: Any]? {
        get {
            lifecycleLock.lock()
            let (unread, chosen) = (unreadState, selected)
            lifecycleLock.unlock()
            if let unread { return unread }
            var result = super.fullState ?? [:]
            result[StateKey.schemaVersion] = PianoAudioUnit.stateSchemaVersion
            result[StateKey.abiVersion] = Int(PE_ABI_VERSION)
            result[StateKey.presetTOML] = chosen.text
            result[StateKey.factoryPresetNumber] = chosen.factoryNumber
            return result
        }
        set {
            guard let newValue else { return }
            restore(newValue, as: nil)
        }
    }

    public override var fullStateForDocument: [String: Any]? {
        get { fullState }
        set { fullState = newValue }
    }

    private func restore(_ saved: [String: Any], as userPreset: PresetID?) {
        if let version = saved[StateKey.schemaVersion] as? Int,
            version > PianoAudioUnit.stateSchemaVersion
        {
            refuse(saved, "it was saved by a newer version of this plugin (schema \(version))")
            return
        }
        let number = saved[StateKey.factoryPresetNumber] as? Int
        var text = saved[StateKey.presetTOML] as? String ?? ""
        // A state without the text still names its instrument by number.
        if text.isEmpty, let number {
            text = PresetLibrary.toml(forPresetNumber: number) ?? ""
            if text.isEmpty {
                refuse(saved, "it asks for factory preset \(number), which this version does not have")
                return
            }
        }
        // The parameters first, then the instrument: setting the preset
        // rebuilds the engine, and the pedal positions are pushed into
        // whichever engine the render block picks up next.
        super.fullState = saved
        guard !text.isEmpty else { return }
        let factory = number.flatMap { number in
            PianoAudioUnit.factoryIDs.first { $0.number == number }
        }
        select((text, userPreset ?? factory, userPreset == nil ? number : nil))
    }

    /// Keeps a state that cannot be read, whole, and says why. A selection still
    /// being built is dropped for it: what has been playing plays on.
    private func refuse(_ saved: [String: Any], _ reason: String) {
        PianoAudioUnit.log.error("state refused: \(reason, privacy: .public)")
        changingPreset {
            unreadState = saved
            refusal = reason
            selected = playable
            revision += 1
        }
    }

    /// Makes `choice` the instrument. With render resources allocated this builds
    /// its engine here, on the caller's thread and holding no lock, and
    /// publishes it; the replaced engine is retired, never freed here (see the
    /// file comment). Without them `allocateRenderResources` builds it.
    private func select(_ choice: Choice) {
        var building: (revision: UInt64, rate: Double, maxFrames: UInt32)?
        changingPreset {
            selected = choice
            refusal = nil
            unreadState = nil
            revision += 1
            if resourcesActive, let engine = liveEngine {
                building = (revision, pe_host_sample_rate(engine), UInt32(pe_max_frames(engine)))
            }
        }
        guard let building else { return }
        let built = makeEngine(choice, rate: building.rate, maxFrames: building.maxFrames)
        var unused = built?.engine
        changingPreset {
            // A later selection, or a new allocation, has its own build.
            guard revision == building.revision else { return }
            guard let built, built.refusal == nil else {
                if unreadState == nil {
                    refusal = built?.refusal ?? "the piano engine could not be built"
                }
                return
            }
            unused = nil
            publish(built)
        }
        if let unused { pe_destroy(unused) }
    }

    /// Puts a finished engine in front of the audio thread. Under `lifecycleLock`.
    private func publish(_ built: Built) {
        if let live { retiredEngines.append(live) }
        let next = LiveEngine.allocate(capacity: 1)
        pe_live_init(next, built.engine)
        live = next
        if built.refusal == nil {
            selected.text = built.text
            // The text is what plays, and a state's need not be the preset it
            // is numbered as: earlier versions could save the built-in piano
            // under the number of a preset they had refused, and a preset can
            // have been voiced anew since.
            if let number = selected.preset?.number, number >= 0, !built.isFactoryPreset {
                (selected.preset, selected.factoryNumber) = (nil, nil)
            }
            playable = selected
        }
        // A state we cannot read stays refused whatever is playing meanwhile.
        if unreadState == nil { refusal = built.refusal }
        pe_state_set_live(state, next)
    }

    /// `text` is what the engine plays as it writes it itself (`pe_save_state`),
    /// every default filled in.
    private typealias Built = (
        engine: OpaquePointer, refusal: String?, text: String, isFactoryPreset: Bool
    )

    /// Builds an engine playing `choice`, or `fallback` if that is refused, with
    /// the reason.
    ///
    /// `pe_create` has already built the built-in instrument by the time the
    /// preset is loaded, so this costs two builds; the C ABI has no entry point
    /// that takes both.
    private func makeEngine(
        _ choice: Choice, fallback: String = "", rate: Double, maxFrames: UInt32
    ) -> Built? {
        guard let engine = pe_create(rate, maxFrames) else {
            PianoAudioUnit.log.error("pe_create refused \(rate) Hz / \(maxFrames) frames")
            return nil
        }
        // The factory preset first, to compare with. A state saved from it holds
        // the same text the engine writes now, and there is nothing more to load.
        var refusal: String?
        var factoryText: String?
        let shipped = choice.preset.flatMap { PresetLibrary.toml(forPresetNumber: $0.number) }
        if let shipped {
            refusal = load(shipped, into: engine)
            if refusal == nil { factoryText = savedState(of: engine) }
        }
        if choice.text != shipped, choice.text != factoryText {
            refusal = load(choice.text, into: engine)
        }
        if let refusal {
            PianoAudioUnit.log.error("the preset was refused: \(refusal, privacy: .public)")
            // A refused load leaves the engine on the built-in instrument, and
            // so does a refused fallback.
            _ = load(fallback, into: engine)
        }
        let text = savedState(of: engine)
        return (engine, refusal, text, text == factoryText)
    }

    /// Loads a preset into an engine nobody else has yet; the reason if it is
    /// refused. An empty text leaves the built-in instrument.
    private func load(_ toml: String, into engine: OpaquePointer) -> String? {
        guard !toml.isEmpty else { return nil }
        var bytes = Array(toml.utf8)
        // `pe_status` cannot be named from Swift either (see
        // `MIDITranslation.Kind`), so the comparison is on the raw value.
        let status = bytes.withUnsafeMutableBufferPointer { buffer -> Int32 in
            buffer.baseAddress!.withMemoryRebound(to: CChar.self, capacity: buffer.count) {
                pe_load_preset_toml(engine, $0, buffer.count)
            }
        }
        return status == PE_OK.rawValue ? nil : String(cString: pe_last_error(engine))
    }

    private func savedState(of engine: OpaquePointer) -> String {
        var buffer = [UInt8](repeating: 0, count: pe_save_state(engine, nil, 0))
        let written = buffer.withUnsafeMutableBufferPointer {
            pe_save_state(engine, $0.baseAddress, $0.count)
        }
        return String(decoding: buffer.prefix(written), as: UTF8.self)
    }

    // MARK: - render resources

    /// Two channels or nothing. `channelCapabilities` already says `[0, 2]`, but
    /// a bus with `maximumChannelCount = 2` will *accept* one channel unless the
    /// AU says otherwise, and `auval` notices: "Can Initialize Unit to
    /// un-supported num channels: InputChan:0, OutputChan:1". The instrument's
    /// output is a virtual-mic pair in mid/side form (`PHYSICS.md` §8) — the
    /// mono fold-down is a *property* of the pair, not a second output format —
    /// so a mono bus is refused here rather than silently half-rendered.
    public override func shouldChange(to format: AVAudioFormat, for bus: AUAudioUnitBus) -> Bool {
        guard format.channelCount == 2 else { return false }
        return super.shouldChange(to: format, for: bus)
    }

    public override func allocateRenderResources() throws {
        guard outputBus.format.channelCount == 2 else {
            throw NSError(
                domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FormatNotSupported),
                userInfo: [
                    NSLocalizedDescriptionKey: "the piano's output is a stereo microphone pair"
                ])
        }
        presetWillChange()
        defer { presetDidChange() }
        renderResourcesLock.lock()
        defer { renderResourcesLock.unlock() }  // runs before the notifications
        try super.allocateRenderResources()

        let frames = Int(maximumFramesToRender)
        // Built without `lifecycleLock`; a selection made meanwhile starts it
        // again.
        var published = false
        while !published {
            lifecycleLock.lock()
            let (wanted, fallback, started) = (selected, playable.text, revision)
            lifecycleLock.unlock()
            guard
                let built = makeEngine(
                    wanted, fallback: fallback,
                    rate: outputBus.format.sampleRate, maxFrames: maximumFramesToRender)
            else {
                super.deallocateRenderResources()
                throw NSError(
                    domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FailedInitialization),
                    userInfo: [NSLocalizedDescriptionKey: "the piano engine could not be built"])
            }
            lifecycleLock.lock()
            if revision == started {
                allocateScratch(frames: frames)
                pe_state_publish_meter(state, 0, 0, 0)
                publish(built)
                resourcesActive = true
                published = true
            }
            lifecycleLock.unlock()
            if !published { pe_destroy(built.engine) }
        }
    }

    private func allocateScratch(frames: Int) {
        let left = UnsafeMutablePointer<Float>.allocate(capacity: frames)
        let right = UnsafeMutablePointer<Float>.allocate(capacity: frames)
        left.initialize(repeating: 0, count: frames)
        right.initialize(repeating: 0, count: frames)
        scratchLeft?.deallocate()
        scratchRight?.deallocate()
        scratchLeft = left
        scratchRight = right
        pe_state_set_scratch(state, left, right, UInt32(frames))
    }

    public override func deallocateRenderResources() {
        renderResourcesLock.lock()
        defer { renderResourcesLock.unlock() }
        // Flip `resourcesActive = false` and clear the published engine under
        // `lifecycleLock` BEFORE calling `super.deallocateRenderResources()` so
        // a concurrent `select` cannot publish a new engine after
        // teardown begins (which would otherwise leave `state->live` pointing
        // to destroyed memory).
        lifecycleLock.lock()
        resourcesActive = false
        revision += 1
        pe_state_set_live(state, nil)
        lifecycleLock.unlock()

        super.deallocateRenderResources()

        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        // Safe: render resources are deallocated and no render is in flight.
        if let live { retiredEngines.append(live) }
        live = nil
        for retired in retiredEngines {
            pe_destroy(retired.pointee.engine)
            retired.deallocate()
        }
        retiredEngines.removeAll()
        pe_state_set_scratch(state, nil, nil, 0)
        scratchLeft?.deallocate()
        scratchRight?.deallocate()
        scratchLeft = nil
        scratchRight = nil
    }

    public override func reset() {
        super.reset()
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        // The next render resets the engine, before its own events and before
        // anything `post`ed from here on, and restores the current parameter
        // values silently: `reset()` clears DSP state, not AU parameters.
        guard let live else { return }
        pe_live_request_reset(live)
        pe_state_publish_meter(state, 0, 0, 0)
    }

    // MARK: - the in-process note path

    /// Queues an event for the next render.
    ///
    /// **This is not the host's path** — a host hands an AUv3 its MIDI in the
    /// render block's event list, which `internalRenderBlock` reads. It is the
    /// path the plugin's *own* view uses for its on-screen keyboard, which runs
    /// in this process and would otherwise have no way in. Not through the
    /// engine's own queue, which `pe_reset` empties: a note played after a
    /// `reset()` the render thread has not got to yet would go with it.
    @discardableResult
    public func post(_ event: pe_event_t) -> Bool {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        guard let live, PianoAudioUnit.isPlayable(event) else { return false }
        return pe_live_post(live, event)
    }

    /// What `pe_post_event` would take. The rest must not use up the ring.
    private static func isPlayable(_ event: pe_event_t) -> Bool {
        switch event.kind {
        case MIDITranslation.Kind.noteOn, MIDITranslation.Kind.noteOff,
            MIDITranslation.Kind.keyDown:
            return event.key <= UInt32(UInt8.max)
        case MIDITranslation.Kind.sustain, MIDITranslation.Kind.sostenuto,
            MIDITranslation.Kind.unaCorda:
            return event.value.isFinite
        case MIDITranslation.Kind.allOff, MIDITranslation.Kind.allNotesOff,
            MIDITranslation.Kind.allSoundOff:
            return true
        default:
            return false
        }
    }

    // MARK: - metering, for a UI that wants one

    public var activeVoices: Int { Int(pe_state_voices(state)) }

    /// The parameter values the render block last pushed into the engine, in
    /// `PE_PARAM_*` order (read atomically via `pe_state_applied`).
    ///
    /// For tests: reading it while a render is in flight is race-free and
    /// observes either the previous or current block's values.
    /// It is here because the parameter *tree*'s value is not evidence — a
    /// change that arrives in the render event list never passes through the
    /// tree — and "the event reached the engine" is the thing worth asserting.
    public var appliedParameters: [Float] {
        (0..<PE_PARAM_COUNT).map { pe_state_applied(state, $0) }
    }
    public var peakLevels: (left: Float, right: Float) {
        (pe_state_peak_left(state), pe_state_peak_right(state))
    }
    /// True when the host runs at the engine's own rate and the output is
    /// bit-for-bit what the offline renderer writes.
    public var resamplerBypassed: Bool {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        guard let liveEngine else { return false }
        return pe_is_bypassed(liveEngine)
    }
    public var engineHostSampleRate: Double {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        guard let liveEngine else { return outputBus.format.sampleRate }
        return pe_host_sample_rate(liveEngine)
    }

    // MARK: - the render block

    public override var internalRenderBlock: AUInternalRenderBlock {
        let state = self.state
        // Read once, on the main thread: the render block must not touch a
        // lazy `static let`, and the offset of a C struct field is a constant.
        let eventListOffset = MemoryLayout<AUMIDIEventList>.offset(of: \.eventList)!
        let packetWordsOffset = MemoryLayout<MIDIEventPacket>.offset(of: \.words)!

        return {
            actionFlags, timestamp, frameCount, outputBusNumber, outputData, events, pullInput in
            _ = actionFlags
            _ = outputBusNumber
            _ = pullInput
            return PianoAudioUnit.render(
                state: state,
                timestamp: timestamp,
                frameCount: frameCount,
                outputData: outputData,
                events: events,
                eventListOffset: eventListOffset,
                packetWordsOffset: packetWordsOffset)
        }
    }

    /// The whole audio thread. Everything it calls is `@inline(__always)` or a
    /// C function; nothing it touches allocates.
    private static func render(
        state: UnsafeMutablePointer<pe_render_state>,
        timestamp: UnsafePointer<AudioTimeStamp>,
        frameCount: AUAudioFrameCount,
        outputData: UnsafeMutablePointer<AudioBufferList>,
        events: UnsafePointer<AURenderEvent>?,
        eventListOffset: Int,
        packetWordsOffset: Int
    ) -> AUAudioUnitStatus {
        let buffers = UnsafeMutableAudioBufferListPointer(outputData)
        guard buffers.count >= 2 else { return kAudioUnitErr_FormatNotSupported }

        let byteCount = UInt32(frameCount) * UInt32(MemoryLayout<Float>.size)
        var left: UnsafeMutablePointer<Float>
        var right: UnsafeMutablePointer<Float>
        if let l = buffers[0].mData, let r = buffers[1].mData {
            left = l.assumingMemoryBound(to: Float.self)
            right = r.assumingMemoryBound(to: Float.self)
        } else {
            // A host may hand us a null buffer list and expect us to point it
            // at our own memory. That is what the scratch is for.
            guard let l = pe_state_scratch_left(state), let r = pe_state_scratch_right(state),
                frameCount <= pe_state_scratch_frames(state)
            else {
                return kAudioUnitErr_TooManyFramesToProcess
            }
            left = l
            right = r
            buffers[0].mData = UnsafeMutableRawPointer(l)
            buffers[1].mData = UnsafeMutableRawPointer(r)
        }
        buffers[0].mNumberChannels = 1
        buffers[1].mNumberChannels = 1
        buffers[0].mDataByteSize = byteCount
        buffers[1].mDataByteSize = byteCount

        guard let live = pe_state_live(state), let engine = live.pointee.engine else {
            left.update(repeating: 0, count: Int(frameCount))
            right.update(repeating: 0, count: Int(frameCount))
            return noErr
        }
        guard let scratch = pe_state_event_scratch(state) else {
            return kAudioUnitErr_FailedInitialization
        }

        // A reset is carried out here: `pe_reset` neither allocates nor locks,
        // and must not run beside a render. After it, and on a new engine, held
        // pedals are restored silently (`pe_set_pedals_silent`) rather than by
        // synthesizing a spurious pedal-down thump.
        var postedEnd: UInt32 = 0
        if pe_live_begin(live, &postedEnd) {
            let rawSustain = pe_state_param(state, PE_PARAM_SUSTAIN)
            let rawSostenuto = pe_state_param(state, PE_PARAM_SOSTENUTO)
            let rawUnaCorda = pe_state_param(state, PE_PARAM_UNA_CORDA)
            let rawTrim = pe_state_param(state, PE_PARAM_OUTPUT_TRIM)
            let sustain = rawSustain.isFinite ? rawSustain : 0
            let sostenuto = rawSostenuto.isFinite ? rawSostenuto : 0
            let unaCorda = rawUnaCorda.isFinite ? rawUnaCorda : 0
            pe_set_pedals_silent(engine, sustain, sostenuto, unaCorda)
            pe_state_set_applied(state, PE_PARAM_SUSTAIN, sustain)
            pe_state_set_applied(state, PE_PARAM_SOSTENUTO, sostenuto)
            pe_state_set_applied(state, PE_PARAM_UNA_CORDA, unaCorda)
            if rawTrim.isFinite {
                _ = pe_set_output_level(engine, rawTrim)
                pe_state_set_applied(state, PE_PARAM_OUTPUT_TRIM, rawTrim)
            } else {
                pe_state_set_applied(state, PE_PARAM_OUTPUT_TRIM, 0)
            }
        }

        let now = AUEventSampleTime(timestamp.pointee.mSampleTime)

        var eventCount = 0
        // Pedal and trim positions the host moved between render calls (or
        // replayed into a freshly allocated / swapped / reset engine).
        applyParameterChanges(
            state: state, engine: engine, scratch: scratch, eventCount: &eventCount)

        var rendered: AUAudioFrameCount = 0
        var maxQueuedOffset: AUAudioFrameCount = 0
        var cursor: UnsafePointer<AURenderEvent>? = events

        while true {
            let event = cursor
            var offset: AUAudioFrameCount = 0
            if let event {
                offset = eventOffset(
                    event.pointee.head.eventSampleTime, now: now, frameCount: frameCount)
            }
            if event == nil || offset > 0 {
                playKeyboard(
                    live: live, end: postedEnd, state: state, engine: engine, left: left,
                    right: right, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
                    scratch: scratch, eventCount: &eventCount)
            }
            guard let event else { break }
            let head = event.pointee.head
            collect(
                event: event, head: head, offset: offset, live: live, postedEnd: postedEnd,
                state: state, engine: engine, left: left, right: right, rendered: &rendered,
                maxQueuedOffset: &maxQueuedOffset,
                scratch: scratch, eventCount: &eventCount, eventListOffset: eventListOffset,
                packetWordsOffset: packetWordsOffset)
            cursor = UnsafePointer(head.next)
        }

        if rendered < frameCount || eventCount > 0 {
            pe_render_events(
                engine, left + Int(rendered), right + Int(rendered),
                frameCount - rendered, scratch, eventCount)
        }

        // The meter. The trim is already in these samples: it is the engine's
        // master output level (`pe_set_output_level`, `DECISIONS.md` 533),
        // applied ahead of the safety limiter, so a positive trim on a loud
        // chord is caught by the limiter instead of leaving full scale. It is
        // still the host's fader and not the piano's — the calibrated level
        // (`OUTPUT_GAIN`, the limiter budget) is upstream of it and unmoved.
        var peakLeft: Float = 0
        var peakRight: Float = 0
        for index in 0..<Int(frameCount) {
            let al = abs(left[index])
            let ar = abs(right[index])
            if al > peakLeft { peakLeft = al }
            if ar > peakRight { peakRight = ar }
        }
        pe_state_publish_meter(state, pe_active_voices(engine), peakLeft, peakRight)
        return noErr
    }

    @inline(__always)
    private static func eventOffset(
        _ eventSampleTime: AUEventSampleTime, now: AUEventSampleTime,
        frameCount: AUAudioFrameCount
    ) -> AUAudioFrameCount {
        // `AUEventSampleTimeImmediate` is hugely negative, so "before now"
        // covers it without a special case.
        guard eventSampleTime > now else { return 0 }
        let delta = eventSampleTime - now
        return delta >= AUEventSampleTime(frameCount) ? frameCount : AUAudioFrameCount(delta)
    }

    @inline(__always)
    private static func recordMidiPedalState(
        _ peEvent: pe_event_t,
        state: UnsafeMutablePointer<pe_render_state>
    ) {
        // Mirror MIDI-delivered pedal controllers (CC64/66/67 and AllOff) into
        // the atomic parameter/applied slots so silent pedal restoration after
        // a live preset replacement or reset preserves MIDI-held pedals.
        switch peEvent.kind {
        case MIDITranslation.Kind.sustain:
            let v = min(max(peEvent.value, 0), 1)
            pe_state_set_param(state, PE_PARAM_SUSTAIN, v)
            pe_state_set_applied(state, PE_PARAM_SUSTAIN, v)
        case MIDITranslation.Kind.sostenuto:
            let v: Float = peEvent.value >= 0.5 ? 1 : 0
            pe_state_set_param(state, PE_PARAM_SOSTENUTO, v)
            pe_state_set_applied(state, PE_PARAM_SOSTENUTO, v)
        case MIDITranslation.Kind.unaCorda:
            let v: Float = peEvent.value >= 0.5 ? 1 : 0
            pe_state_set_param(state, PE_PARAM_UNA_CORDA, v)
            pe_state_set_applied(state, PE_PARAM_UNA_CORDA, v)
        case MIDITranslation.Kind.allOff:
            pe_state_set_param(state, PE_PARAM_SUSTAIN, 0)
            pe_state_set_applied(state, PE_PARAM_SUSTAIN, 0)
            pe_state_set_param(state, PE_PARAM_SOSTENUTO, 0)
            pe_state_set_applied(state, PE_PARAM_SOSTENUTO, 0)
            pe_state_set_param(state, PE_PARAM_UNA_CORDA, 0)
            pe_state_set_applied(state, PE_PARAM_UNA_CORDA, 0)
        default:
            break
        }
    }

    @inline(__always)
    private static func appendEvent(
        _ peEvent: pe_event_t,
        offset: AUAudioFrameCount,
        rendered: inout AUAudioFrameCount,
        maxQueuedOffset: inout AUAudioFrameCount,
        engine: OpaquePointer,
        left: UnsafeMutablePointer<Float>,
        right: UnsafeMutablePointer<Float>,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int
    ) {
        if eventCount >= Int(PE_MAX_BLOCK_EVENTS) {
            let flushEnd = offset > rendered ? offset : rendered
            let flushFrames = flushEnd - rendered
            if offset >= maxQueuedOffset {
                // Chronological fast path (guaranteed for conforming AU hosts):
                // every queued event has offset <= flushEnd, so flush them all.
                pe_render_events(
                    engine, left + Int(rendered), right + Int(rendered),
                    flushFrames, scratch, eventCount)
                rendered = flushEnd
                maxQueuedOffset = rendered
                eventCount = 0
            } else {
                // Out-of-order burst: flush only events with local offset <=
                // flushFrames so later events (e.g. CC120 at 127) stay in
                // scratch and cannot execute ahead of an earlier incoming note.
                var dueCount = 0
                for i in 0..<eventCount {
                    if scratch[i].frame_offset <= UInt32(flushFrames) {
                        if dueCount != i {
                            let tmp = scratch[dueCount]
                            scratch[dueCount] = scratch[i]
                            scratch[i] = tmp
                        }
                        dueCount += 1
                    }
                }
                if dueCount > 0 {
                    pe_render_events(
                        engine, left + Int(rendered), right + Int(rendered),
                        flushFrames, scratch, dueCount)
                    rendered = flushEnd
                    let kept = eventCount - dueCount
                    var newMax = rendered
                    for i in 0..<kept {
                        var ev = scratch[dueCount + i]
                        ev.frame_offset =
                            ev.frame_offset > UInt32(flushFrames)
                            ? ev.frame_offset - UInt32(flushFrames) : 0
                        let absOff = rendered + AUAudioFrameCount(ev.frame_offset)
                        if absOff > newMax { newMax = absOff }
                        scratch[i] = ev
                    }
                    eventCount = kept
                    maxQueuedOffset = newMax
                } else {
                    // Every queued event is strictly after `offset`: render
                    // silence up to `flushEnd` and deliver this earlier event
                    // directly without disturbing the later queued events.
                    pe_render_events(
                        engine, left + Int(rendered), right + Int(rendered),
                        flushFrames, nil, 0)
                    rendered = flushEnd
                    var newMax = rendered
                    for i in 0..<eventCount {
                        scratch[i].frame_offset =
                            scratch[i].frame_offset > UInt32(flushFrames)
                            ? scratch[i].frame_offset - UInt32(flushFrames) : 0
                        let absOff = rendered + AUAudioFrameCount(scratch[i].frame_offset)
                        if absOff > newMax { newMax = absOff }
                    }
                    maxQueuedOffset = newMax
                    var immediate = pe_timed_event_t(frame_offset: 0, event: peEvent)
                    pe_render_events(engine, nil, nil, 0, &immediate, 1)
                    return
                }
            }
        }
        let localOffset = offset > rendered ? offset - rendered : 0
        if offset > maxQueuedOffset {
            maxQueuedOffset = offset
        }
        scratch[eventCount] = pe_timed_event_t(
            frame_offset: UInt32(localOffset), event: peEvent)
        eventCount += 1
    }

    @inline(__always)
    private static func applyParameterChanges(
        state: UnsafeMutablePointer<pe_render_state>,
        engine: OpaquePointer,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int
    ) {
        // The trim goes to the engine on every render, not only when it
        // changes: it is one atomic store, the engine acts only on a new value,
        // and an engine swapped in by a preset change gets it on its first
        // render whatever the applied cache says.
        _ = pe_set_output_level(engine, pe_state_param(state, PE_PARAM_OUTPUT_TRIM))
        for index in 0..<PE_PARAM_COUNT {
            let value = pe_state_param(state, index)
            guard value.isFinite, value != pe_state_applied(state, index) else { continue }
            pe_state_set_applied(state, index, value)
            if let event = pedalEvent(index: index, value: value) {
                scratch[eventCount] = pe_timed_event_t(frame_offset: 0, event: event)
                eventCount += 1
            }
        }
    }

    @inline(__always)
    private static func pedalEvent(index: Int32, value: Float) -> pe_event_t? {
        switch index {
        case PE_PARAM_SUSTAIN:
            return pe_event_t(
                kind: MIDITranslation.Kind.sustain, key: 0, vel: 0,
                value: min(max(value, 0), 1))
        case PE_PARAM_SOSTENUTO:
            return pe_event_t(
                kind: MIDITranslation.Kind.sostenuto, key: 0, vel: 0, value: value >= 0.5 ? 1 : 0)
        case PE_PARAM_UNA_CORDA:
            return pe_event_t(
                kind: MIDITranslation.Kind.unaCorda, key: 0, vel: 0, value: value >= 0.5 ? 1 : 0)
        default:
            // The trim is not an engine event: it is the engine's output level,
            // set above.
            return nil
        }
    }

    @inline(__always)
    private static func collectParameterEvent(
        _ parameter: AUParameterEvent,
        offset: AUAudioFrameCount,
        state: UnsafeMutablePointer<pe_render_state>,
        engine: OpaquePointer,
        left: UnsafeMutablePointer<Float>,
        right: UnsafeMutablePointer<Float>,
        rendered: inout AUAudioFrameCount,
        maxQueuedOffset: inout AUAudioFrameCount,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int
    ) {
        // The address is compared *before* it is narrowed. A host reaching us
        // through the AUv2 bridge schedules parameter events under the hashed
        // `AudioUnitParameterID` rather than under the tree's address, and
        // `Int32(someUInt64)` traps on those — which is precisely what
        // `auval`'s render tests found, and what the
        // `an_address_no_parameter_has_is_ignored_rather_than_fatal` case in
        // the harness now pins.
        guard parameter.parameterAddress < AUParameterAddress(PE_PARAM_COUNT),
            parameter.value.isFinite
        else { return }
        let index = Int32(parameter.parameterAddress)
        let previous = pe_state_applied(state, index)
        pe_state_set_param(state, index, parameter.value)
        pe_state_set_applied(state, index, parameter.value)
        if let pedal = pedalEvent(index: index, value: parameter.value) {
            appendEvent(
                pedal, offset: offset, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
                engine: engine, left: left, right: right, scratch: scratch,
                eventCount: &eventCount)
        } else if index == PE_PARAM_OUTPUT_TRIM, parameter.value != previous {
            // Schedule output-trim changes on the engine timeline so a
            // mid-block trim event never forces a partial render that splits a
            // 128-frame engine block at 48 kHz.
            let trimEvent = pe_event_t(
                kind: MIDITranslation.Kind.outputLevel, key: 0, vel: 0, value: parameter.value)
            appendEvent(
                trimEvent, offset: offset, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
                engine: engine, left: left, right: right, scratch: scratch,
                eventCount: &eventCount)
        }
    }

    /// Plays what the plugin's own keyboard has posted; nothing, if that is done
    /// already. It comes after the pedals the host moved and its events for the
    /// first frame, so a key that went down before sostenuto, but in the same
    /// render, is not caught by it. Only a host's panic comes after the keys.
    @inline(__always)
    private static func playKeyboard(
        live: UnsafeMutablePointer<pe_live_engine>,
        end: UInt32,
        state: UnsafeMutablePointer<pe_render_state>,
        engine: OpaquePointer,
        left: UnsafeMutablePointer<Float>,
        right: UnsafeMutablePointer<Float>,
        rendered: inout AUAudioFrameCount,
        maxQueuedOffset: inout AUAudioFrameCount,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int
    ) {
        var posted = pe_event_t()
        while pe_live_take(live, end, &posted) {
            recordMidiPedalState(posted, state: state)
            appendEvent(
                posted, offset: 0, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
                engine: engine, left: left, right: right, scratch: scratch,
                eventCount: &eventCount)
        }
    }

    @inline(__always)
    private static func collectMIDI(
        _ peEvent: pe_event_t,
        offset: AUAudioFrameCount,
        live: UnsafeMutablePointer<pe_live_engine>,
        postedEnd: UInt32,
        state: UnsafeMutablePointer<pe_render_state>,
        engine: OpaquePointer,
        left: UnsafeMutablePointer<Float>,
        right: UnsafeMutablePointer<Float>,
        rendered: inout AUAudioFrameCount,
        maxQueuedOffset: inout AUAudioFrameCount,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int
    ) {
        if peEvent.kind == MIDITranslation.Kind.allNotesOff
            || peEvent.kind == MIDITranslation.Kind.allSoundOff
        {
            playKeyboard(
                live: live, end: postedEnd, state: state, engine: engine, left: left, right: right,
                rendered: &rendered, maxQueuedOffset: &maxQueuedOffset, scratch: scratch,
                eventCount: &eventCount)
        }
        recordMidiPedalState(peEvent, state: state)
        appendEvent(
            peEvent, offset: offset, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
            engine: engine, left: left, right: right, scratch: scratch, eventCount: &eventCount)
    }

    @inline(__always)
    private static func collect(
        event: UnsafePointer<AURenderEvent>,
        head: AURenderEventHeader,
        offset: AUAudioFrameCount,
        live: UnsafeMutablePointer<pe_live_engine>,
        postedEnd: UInt32,
        state: UnsafeMutablePointer<pe_render_state>,
        engine: OpaquePointer,
        left: UnsafeMutablePointer<Float>,
        right: UnsafeMutablePointer<Float>,
        rendered: inout AUAudioFrameCount,
        maxQueuedOffset: inout AUAudioFrameCount,
        scratch: UnsafeMutablePointer<pe_timed_event_t>,
        eventCount: inout Int,
        eventListOffset: Int,
        packetWordsOffset: Int
    ) {
        switch head.eventType {
        case .parameter:
            collectParameterEvent(
                event.pointee.parameter, offset: offset, state: state, engine: engine,
                left: left, right: right, rendered: &rendered, maxQueuedOffset: &maxQueuedOffset,
                scratch: scratch, eventCount: &eventCount)

        case .parameterRamp:
            // None of our parameters advertise `.flag_CanRamp` because the
            // engine owns its physical damper ramp and 20 ms output-trim
            // smoother. Per Apple's AUParameter scheduling contract, a nonzero
            // ramp duration on a non-rampable parameter leaves it unchanged; a
            // zero-duration ramp is a step change.
            if event.pointee.parameter.rampDurationSampleFrames == 0 {
                collectParameterEvent(
                    event.pointee.parameter, offset: offset, state: state, engine: engine,
                    left: left, right: right, rendered: &rendered,
                    maxQueuedOffset: &maxQueuedOffset, scratch: scratch,
                    eventCount: &eventCount)
            }

        case .MIDI:
            let midi = event.pointee.MIDI
            guard midi.length >= 2 else { return }
            MIDITranslation.fromMIDI1(
                statusByte: midi.data.0, d1: midi.data.1,
                d2: midi.length >= 3 ? midi.data.2 : 0
            ) {
                collectMIDI(
                    $0, offset: offset, live: live, postedEnd: postedEnd, state: state,
                    engine: engine, left: left, right: right, rendered: &rendered,
                    maxQueuedOffset: &maxQueuedOffset, scratch: scratch, eventCount: &eventCount)
            }

        case .midiEventList:
            let listPointer = UnsafeRawPointer(event)
                .advanced(by: eventListOffset)
                .assumingMemoryBound(to: MIDIEventList.self)
            for packet in listPointer.unsafeSequence() {
                let words = UnsafeRawPointer(packet)
                    .advanced(by: packetWordsOffset)
                    .assumingMemoryBound(to: UInt32.self)
                MIDITranslation.parseUMP(words, count: Int(packet.pointee.wordCount)) {
                    collectMIDI(
                        $0, offset: offset, live: live, postedEnd: postedEnd, state: state,
                        engine: engine, left: left, right: right, rendered: &rendered,
                        maxQueuedOffset: &maxQueuedOffset, scratch: scratch,
                        eventCount: &eventCount)
                }
            }

        default:
            // Sysex and anything a later SDK adds: ignored, exactly as the
            // engine's own reader ignores them.
            break
        }
    }
}
