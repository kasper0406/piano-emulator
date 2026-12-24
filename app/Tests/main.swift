//  main.swift — regression tests for what a host does to the plugin and what a
//  machine does to the app: state it cannot read, resets under a render, a
//  device that changes rate, a keyboard that is unplugged.
//
//  `app/test.sh` builds and runs this with `swiftc` alone: no Xcode project, no
//  registered component, no audio device. Every test runs in a process of its
//  own, so that one that crashes is one failure.
//
//  usage: app-tests [test-name]
//
//  SPDX-License-Identifier: MIT

import AVFoundation
import AudioToolbox
import CPianoEmulator
import Combine
import CoreMIDI
import Foundation

setvbuf(stdout, nil, _IONBF, 0)

var failures = 0
func check(_ condition: Bool, _ message: String) {
    print(condition ? "    ok    \(message)" : "    FAIL  \(message)")
    if !condition { failures += 1 }
}

func db(_ x: Float) -> Float { 20 * log10f(max(x, 1e-9)) }

typealias Key = PianoAudioUnit.StateKey

func makeUnit() throws -> PianoAudioUnit {
    try PianoAudioUnit(componentDescription: PianoIdentity.componentDescription)
}

/// The plugin's render block, driven the way a host drives it.
final class Player {
    let unit: PianoAudioUnit
    let frames: Int
    private let block: AUInternalRenderBlock
    let buffer: AVAudioPCMBuffer
    private let events = UnsafeMutablePointer<AURenderEvent>.allocate(capacity: 8)
    private var pending: [AURenderEvent] = []
    private var time = 0.0

    init(_ unit: PianoAudioUnit, rate: Double = 48000, frames: Int = 512) throws {
        self.unit = unit
        self.frames = frames
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        try unit.outputBusses[0].setFormat(format)
        try unit.allocateRenderResources()
        block = unit.internalRenderBlock
        buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
        buffer.frameLength = AVAudioFrameCount(frames)
    }

    func midi(_ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        var event = AURenderEvent()
        event.MIDI.eventSampleTime = AUEventSampleTime(time)
        event.MIDI.eventType = .MIDI
        event.MIDI.length = 3
        event.MIDI.data = (status, d1, d2)
        pending.append(event)
    }

    /// The same as a universal MIDI packet.
    func ump(_ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        var event = AURenderEvent()
        event.MIDIEventsList.eventSampleTime = AUEventSampleTime(time)
        event.MIDIEventsList.eventType = .midiEventList
        withEventList(status, d1, d2) { event.MIDIEventsList.eventList = $0.pointee }
        pending.append(event)
    }

    func parameter(_ address: AUParameterAddress, _ value: Float, offset: Int = 0) {
        var event = AURenderEvent()
        event.parameter.eventSampleTime = AUEventSampleTime(time) + AUEventSampleTime(offset)
        event.parameter.eventType = .parameter
        event.parameter.parameterAddress = address
        event.parameter.value = value
        pending.append(event)
    }

    /// Renders one buffer and returns its peak.
    @discardableResult
    func render() -> Float {
        var stamp = self.stamp
        return render(at: &stamp)
    }

    var stamp: AudioTimeStamp {
        var stamp = AudioTimeStamp()
        stamp.mSampleTime = time
        stamp.mFlags = .sampleTimeValid
        return stamp
    }

    func render(at stamp: UnsafePointer<AudioTimeStamp>) -> Float {
        for (index, event) in pending.enumerated() {
            events[index] = event
            if index > 0 { events[index - 1].head.next = events + index }
        }
        var flags = AudioUnitRenderActionFlags()
        let status = block(
            &flags, stamp, AUAudioFrameCount(frames), 0, buffer.mutableAudioBufferList,
            pending.isEmpty ? nil : UnsafePointer(events), nil)
        precondition(status == noErr, "the render block returned \(status)")
        pending = []
        time += Double(frames)
        var peak: Float = 0
        for channel in 0..<2 {
            for frame in 0..<frames {
                let sample = buffer.floatChannelData![channel][frame]
                // `max` would drop a NaN.
                peak = sample.isFinite ? max(peak, abs(sample)) : .infinity
                if peak == .infinity { return peak }
            }
        }
        return peak
    }

    /// The peak of the next `seconds`.
    @discardableResult
    func render(seconds: Double) -> Float {
        let buffers = Int(seconds * buffer.format.sampleRate / Double(frames))
        return (0..<max(buffers, 1)).reduce(0) { peak, _ in max(peak, render()) }
    }
}

func presetName(_ state: [String: Any]?) -> String {
    let text = state?[Key.presetTOML] as? String ?? ""
    return text.split(separator: "\n").first { $0.hasPrefix("name") }.map(String.init) ?? "none"
}

/// Turns the main run loop until `condition` holds.
@discardableResult
func wait(_ seconds: Double = 60, until condition: () -> Bool) -> Bool {
    let deadline = Date().addingTimeInterval(seconds)
    while !condition() {
        guard Date() < deadline else { return false }
        RunLoop.main.run(until: Date().addingTimeInterval(0.01))
    }
    return true
}

// MARK: - the audio unit

func released_while_allocated() throws {
    for allocated in [true, false] {
        try autoreleasepool {
            let unit = try makeUnit()
            if allocated {
                try Player(unit).render()
                unit.currentPreset = unit.factoryPresets?[2]
            }
        }
    }
    check(true, "a unit released with its render resources allocated goes away quietly")
}

func a_refused_preset_is_kept() throws {
    let saver = try makeUnit()
    saver.currentPreset = saver.factoryPresets?[1]
    var saved = saver.fullState!
    let original = "field_from_the_future = 1.0\n" + (saved[Key.presetTOML] as! String)
    saved[Key.presetTOML] = original
    // From a version with more factory presets, too.
    saved[Key.factoryPresetNumber] = 40

    for live in [true, false] {
        print("    -- restored \(live ? "while playing" : "before the first allocation")")
        let unit = try makeUnit()
        let player: Player
        if live {
            player = try Player(unit)
            unit.currentPreset = unit.factoryPresets?[2]
            player.midi(0x90, 60, 100)
            player.render(seconds: 0.1)
            unit.fullState = saved
            check(player.render() > 0.001, "the note that was sounding still sounds")
        } else {
            unit.fullState = saved
            player = try Player(unit)
        }
        for round in ["restored", "allocated again"] {
            check(
                unit.fullState?[Key.presetTOML] as? String == original,
                "\(round): the state still carries the text it was given")
            check(
                unit.fullState?[Key.factoryPresetNumber] as? Int == 40,
                "\(round): and the preset number")
            check(unit.currentPreset == nil, "\(round): no preset is named as the one playing")
            check(
                unit.presetError?.contains("field_from_the_future") == true,
                "\(round): the error names the field: \(unit.presetError ?? "nil")")
            unit.deallocateRenderResources()
            try unit.allocateRenderResources()
        }
        player.midi(0x90, 60, 100)
        check(player.render(seconds: 0.2) > 0.001, "a piano plays meanwhile")
        unit.currentPreset = nil
        check(
            unit.fullState?[Key.factoryPresetNumber] as? Int == 40 && unit.presetError != nil,
            "choosing none, as it already says, changes nothing")

        unit.currentPreset = unit.factoryPresets?[0]
        check(
            unit.presetError == nil && unit.currentPreset?.number == 0
                && presetName(unit.fullState) == "name = \"default\"",
            "choosing another preset replaces it")
    }
}

func the_text_outranks_the_preset_number() throws {
    let unit = try makeUnit()
    unit.currentPreset = unit.factoryPresets?[2]
    var state = unit.fullState!
    state[Key.factoryPresetNumber] = 1
    unit.fullState = state
    try unit.allocateRenderResources()
    check(
        presetName(unit.fullState) == "name = \"felt-intimate\"" && unit.currentPreset == nil
            && unit.fullState?[Key.factoryPresetNumber] == nil,
        "felt-intimate saved as number 1 is not called \(unit.currentPreset?.name ?? "anything")")
    // Any spelling of the name the engine takes.
    state[Key.presetTOML] = (state[Key.presetTOML] as! String)
        .replacingOccurrences(of: "name = \"felt-intimate\"", with: "\"name\" = 'felt-intimate' # x")
    unit.fullState = state
    check(unit.currentPreset == nil, "however the text spells it")
    state[Key.factoryPresetNumber] = 2
    unit.fullState = state
    check(unit.currentPreset?.number == 2, "and saved as number 2 it is preset 2")
    // Of a version with more of them.
    state[Key.factoryPresetNumber] = 40
    unit.fullState = state
    check(
        unit.presetError == nil && presetName(unit.fullState) == "name = \"felt-intimate\""
            && unit.fullState?[Key.factoryPresetNumber] == nil,
        "and saved as number 40 it plays, and is not saved as 40 again")

    // The name in the text is not the instrument either.
    state[Key.presetTOML] = (state[Key.presetTOML] as! String)
        .replacingOccurrences(of: "\"name\" = 'felt-intimate' # x", with: "name = \"salamander-c5\"")
    state[Key.factoryPresetNumber] = 1
    unit.fullState = state
    check(
        presetName(unit.fullState) == "name = \"salamander-c5\"" && unit.currentPreset == nil,
        "felt-intimate calling itself salamander-c5 is not \(unit.currentPreset?.name ?? "anything")")
    unit.currentPreset = unit.factoryPresets?[1]
    let saved = unit.fullState!
    unit.currentPreset = unit.factoryPresets?[2]
    unit.fullState = saved
    check(unit.currentPreset?.number == 1, "the real one, saved and restored, is")
}

func a_session_with_the_old_soundboards_fields_opens() throws {
    let saver = try makeUnit()
    saver.currentPreset = saver.factoryPresets?[2]
    var saved = saver.fullState!
    let now = saved[Key.presetTOML] as! String
    // As the versions before `DECISIONS.md` 675 saved it.
    let before = now
        .replacingOccurrences(
            of: "\n[soundboard]\n",
            with: "\n[soundboard]\nboard_mix = 1.0\nboard_level = 1.44\nfdn_t60_lf = 0.45\n"
                + "fdn_t60_hf = 0.12\nfdn_hf_hz = 8000.0\n")
        .replacingOccurrences(
            of: "[soundboard.open_plate]\n",
            with: "[soundboard.early_reflections]\ndispersion = 0.6\nmix = 0.46\n"
                + "hf_hz = 4400.0\nlid_scale = 1.0\n\n[soundboard.open_plate]\n")
        .replacingOccurrences(
            of: "[voicing.strike_direction]\n",
            with: "[voicing.strike_direction]\nshare_tilt = 0.0\n")
        .replacingOccurrences(
            of: "[voicing.mics]\n",
            with: "[voicing.mics]\ndiffuse_coherence = 2.0\n")
    check(
        ["board_mix", "lid_scale", "share_tilt", "diffuse_coherence"].allSatisfy { before.contains($0 + " = ") },
        "the old fields are in the text")
    saved[Key.presetTOML] = before
    let unit = try makeUnit()
    unit.fullState = saved
    let player = try Player(unit)
    check(
        unit.presetError == nil && unit.currentPreset?.number == 2,
        "it is preset 2 still: \(unit.presetError ?? "no error")")
    player.midi(0x90, 60, 100)
    check(player.render(seconds: 0.2) > 0.001, "and it plays")

    // One that played the old soundboard itself.
    saved[Key.presetTOML] = before.replacingOccurrences(of: "board_mix = 1.0", with: "board_mix = 0.35")
    unit.fullState = saved
    check(
        unit.presetError?.contains("board_mix") == true
            && unit.fullState?[Key.presetTOML] as? String == saved[Key.presetTOML] as? String,
        "a mix no preset can set is refused and kept: \(unit.presetError ?? "nil")")
}

func a_number_without_a_preset_is_kept() throws {
    for allocated in [false, true] {
        let unit = try makeUnit()
        if allocated { try unit.allocateRenderResources() }
        unit.fullState = [Key.schemaVersion: 1, Key.factoryPresetNumber: 40]
        if !allocated { try unit.allocateRenderResources() }
        check(
            unit.fullState?[Key.factoryPresetNumber] as? Int == 40
                && unit.fullState?[Key.presetTOML] == nil,
            "number 40 is still what the state asks for")
        check(
            unit.currentPreset == nil && unit.presetError?.contains("40") == true,
            "and reported: \(unit.presetError ?? "nil")")
        unit.currentPreset = unit.factoryPresets?[0]
        check(
            unit.presetError == nil && unit.fullState?[Key.factoryPresetNumber] as? Int == 0,
            "choosing another preset replaces it")
    }
}

/// What was posted to the piano that was replaced goes with it.
func the_new_piano_starts_with_an_empty_queue() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    let press = MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 60, vel: 100)
    let release = MIDITranslation.event(MIDITranslation.Kind.noteOff, key: 60, vel: 64)
    unit.post(press)
    unit.currentPreset = unit.factoryPresets?[2]
    let old = player.render(seconds: 0.5)
    check(old == 0, "a key pressed on the old piano is not heard on the new: \(db(old)) dBFS")

    var queued = 0
    while queued < 1023, unit.post(press) { queued += 1 }
    unit.currentPreset = unit.factoryPresets?[0]
    check(
        queued == 1023 && unit.post(press) && unit.post(release),
        "a key pressed on the new piano is let go of, however many waited for the old")
    check(player.render(seconds: 0.2) > 0.001, "it sounds")
    player.render(seconds: 1.4)
    let late = player.render(seconds: 0.2)
    check(late < 0.001, "and is damped: \(db(late)) dBFS")
}

/// Stops a render in the middle: the time stamp it is given is in a page that
/// cannot be read until `during` has run. The render block reads the time after
/// it has its engine and before it plays what was posted. A signal handler may
/// call little else than `read` and `write`, hence the pipes; a fault anywhere
/// but in that page is a real one and ends the process.
var stampPage: UInt = 0
var stampPageEnd: UInt = 0
var renderStopped: (read: Int32, write: Int32) = (-1, -1)
var renderMayGoOn: (read: Int32, write: Int32) = (-1, -1)
func makePipe() -> (read: Int32, write: Int32) {
    var ends: [Int32] = [-1, -1]
    precondition(pipe(&ends) == 0)
    return (ends[0], ends[1])
}
func interrupt(_ player: Player, during: () -> Void) -> Float {
    let size = Int(getpagesize())
    let page = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)!
    defer { munmap(page, size) }
    let stamp = page.bindMemory(to: AudioTimeStamp.self, capacity: 1)
    stamp.pointee = player.stamp
    (stampPage, stampPageEnd) = (UInt(bitPattern: page), UInt(bitPattern: page) + UInt(size))
    (renderStopped, renderMayGoOn) = (makePipe(), makePipe())
    defer {
        for end in [renderStopped, renderMayGoOn] {
            close(end.read)
            close(end.write)
        }
    }
    var action = sigaction()
    action.sa_flags = SA_SIGINFO
    action.__sigaction_u.__sa_sigaction = { number, info, _ in
        let address = UInt(bitPattern: info!.pointee.si_addr)
        guard address >= stampPage, address < stampPageEnd else {
            // It faults again on return.
            signal(number, SIG_DFL)
            return
        }
        var byte: UInt8 = 0
        write(renderStopped.write, &byte, 1)
        read(renderMayGoOn.read, &byte, 1)
    }
    let previous = [SIGBUS, SIGSEGV].map { number in
        var old = sigaction()
        sigaction(number, &action, &old)
        return (number, old)
    }
    defer {
        for (number, old) in previous {
            var old = old
            sigaction(number, &old, nil)
        }
    }
    mprotect(page, size, PROT_NONE)
    var peak: Float = 0
    let done = DispatchSemaphore(value: 0)
    Thread {
        peak = player.render(at: stamp)
        done.signal()
    }.start()
    var byte: UInt8 = 0
    read(renderStopped.read, &byte, 1)
    during()
    mprotect(page, size, PROT_READ)
    write(renderMayGoOn.write, &byte, 1)
    done.wait()
    return peak
}

/// A preset is replaced, or the piano reset, and a key pressed, while a render
/// is under way.
func a_render_leaves_what_comes_after_it() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    player.render()
    let press = MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 60, vel: 100)
    let changes: [(String, () -> Void)] = [
        ("a new preset", { unit.currentPreset = unit.factoryPresets?[2] }),
        ("a reset", { unit.reset() }),
        ("a reset of a full queue", {
            while unit.post(press) {}
            unit.reset()
        }),
    ]
    for (name, change) in changes {
        unit.reset()
        player.render()
        let under = interrupt(player) {
            change()
            check(unit.post(press), "\(name): the key is taken")
        }
        check(under == 0, "\(name): the render under way does not play it: \(db(under)) dBFS")
        let next = player.render(seconds: 0.3)
        check(next > 0.001, "\(name): the next one does: \(db(next)) dBFS")
    }
}

/// A state that cannot be read arrives while a preset is being built.
func a_refused_state_stops_the_build_before_it() throws {
    let unreadable: [(String, [String: Any])] = [
        ("a newer schema", [Key.schemaVersion: 2]),
        ("a number without a preset", [Key.schemaVersion: 1, Key.factoryPresetNumber: 40]),
        ("a text no engine takes", [Key.schemaVersion: 1, Key.presetTOML: "nonsense = 1\n"]),
    ]
    for (name, state) in unreadable {
        let unit = try makeUnit()
        let player = try Player(unit)
        unit.currentPreset = unit.factoryPresets?[4]
        player.midi(0x90, 48, 110)
        player.render(seconds: 0.2)
        // The first notification comes before the build it announces.
        var nested = false
        let observation = unit.observe(\.presetError) { unit, _ in
            guard !nested else { return }
            nested = true
            unit.fullState = state
        }
        unit.currentPreset = unit.factoryPresets?[2]
        observation.invalidate()
        let peak = player.render()
        check(nested && peak > 0.001, "\(name): the note sounding is not cut: \(db(peak)) dBFS")
        check(
            unit.presetError != nil && unit.currentPreset == nil
                && NSDictionary(dictionary: state).allSatisfy {
                    (unit.fullState?[$0.key as! String] as? NSObject) == ($0.value as! NSObject)
                }, "\(name): the state is kept and reported")

        // The same piano after a new allocation: felt-intimate would differ.
        unit.deallocateRenderResources()
        try unit.allocateRenderResources()
        player.midi(0x90, 48, 110)
        let again = player.render(seconds: 0.2)
        let reference = try makeUnit()
        reference.currentPreset = reference.factoryPresets?[4]
        let bright = try Player(reference)
        bright.midi(0x90, 48, 110)
        check(again == bright.render(seconds: 0.2), "\(name): bright-stage is what plays on")
    }
}

/// `AUAudioUnitPreset` is mutable, and the host has ours.
func a_host_cannot_edit_the_presets() throws {
    let unit = try makeUnit()
    let state = unit.fullState!
    unit.currentPreset!.number = -1
    unit.factoryPresets![0].number = 99
    unit.fullState = state
    try unit.allocateRenderResources()
    check(
        unit.currentPreset?.number == 0 && unit.factoryPresets?.map(\.number) == Array(PresetLibrary.presets.indices),
        "the numbers are what they were")

    let edited = unit.factoryPresets![1]
    edited.number = 2
    unit.currentPreset = edited
    check(
        unit.currentPreset?.name == "Felt Intimate"
            && presetName(unit.fullState) == "name = \"felt-intimate\"",
        "number 2 is Felt Intimate, whatever the host calls it: \(unit.currentPreset?.name ?? "nil")")
}

func an_observer_can_tear_down_what_it_hears_was_refused() throws {
    let unit = try makeUnit()
    unit.fullState = [Key.schemaVersion: 1, Key.presetTOML: "nonsense = 1\n"]
    let observation = unit.observe(\.presetError) { unit, _ in
        if unit.presetError != nil, unit.renderResourcesAllocated { unit.deallocateRenderResources() }
    }
    let done = DispatchSemaphore(value: 0)
    DispatchQueue.global().async {
        try? unit.allocateRenderResources()
        done.signal()
    }
    let returned = done.wait(timeout: .now() + 60) == .success
    check(returned, "the allocation returns")
    if returned { check(!unit.renderResourcesAllocated, "torn down") } else { exit(1) }
    observation.invalidate()
}

/// The plugin's own view moves the pedals through their parameters, as the host
/// does, and plays its keys through the queue: the pedals go first.
@MainActor
func the_plugin_view_plays_in_order() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    let sink = PluginNoteSink(audioUnit: unit)
    let controller = PianoController(audioUnit: unit)
    controller.noteSink = sink
    func parameter(_ address: AUParameterAddress) -> AUParameter {
        unit.parameterTree!.parameter(withAddress: address)!
    }
    func left() -> Float {
        player.render(seconds: 1.5)
        return player.render(seconds: 0.1)
    }
    let ways: [(String, () -> Void)] = [
        ("on screen", { controller.sostenuto = true }),
        ("by the host", { parameter(PianoParameter.sostenuto).value = 1 }),
        ("scheduled by the host", { player.parameter(PianoParameter.sostenuto, 1) }),
        ("by CC 66", { player.midi(0xB0, 66, 127) }),
    ]
    for (way, sostenuto) in ways {
        player.render()
        sostenuto()
        controller.noteOn(key: 48, velocity: 100)
        player.render(seconds: 0.2)
        controller.noteOff(key: 48)
        let after = left()
        check(after < 0.001, "sostenuto \(way), then a key: \(db(after)) dBFS after its release")

        controller.panic()
        player.render()
        check(
            !controller.sostenuto && unit.appliedParameters[1] == 0
                && parameter(PianoParameter.sostenuto).value == 0,
            "panic lifts the pedal, here, in the piano and for the host")
        controller.noteOn(key: 48, velocity: 100)
        player.render(seconds: 0.2)
        sostenuto()
        controller.noteOff(key: 48)
        let caught = left()
        check(caught > 0.001, "sostenuto \(way), then a release: \(db(caught)) dBFS")
        controller.panic()
        player.render()
    }

    // A pedal that goes down after the panic button and before the next render.
    for held: Float in [0, 1] {
        controller.sustain = held
        controller.noteOn(key: 48, velocity: 100)
        player.render(seconds: 0.2)
        controller.panic()
        controller.sustain = 1
        let after = player.render(seconds: 0.2)
        check(after < 0.001, "panic with sustain at \(held) silences: \(db(after)) dBFS")
        check(
            unit.appliedParameters[0] == 1 && parameter(PianoParameter.sustain).value == 1,
            "and a pedal put down right after it is down: \(unit.appliedParameters[0])")
        controller.noteOn(key: 48, velocity: 100)
        player.render(seconds: 0.2)
        controller.noteOff(key: 48)
        let caught = left()
        check(caught > 0.001, "and holds a key: \(db(caught)) dBFS")
        controller.panic()
        player.render()
    }

    // The host's panic is for a key played before it, too.
    for cc: UInt8 in [120, 123] {
        for (form, send) in [("bytes", player.midi), ("UMP", player.ump)] {
            controller.noteOn(key: 48, velocity: 100)
            player.render(seconds: 0.2)
            controller.noteOff(key: 48)
            check(left() < 0.001, "a key and its release, before CC \(cc)")
            controller.noteOn(key: 48, velocity: 100)
            send(0xB0, cc, 0)
            let after = left()
            check(after < 0.001, "a key, then CC \(cc) in \(form): \(db(after)) dBFS")
        }
    }

    // No render for as long as it takes to work the slider a lot.
    for step in 0..<3000 { controller.sustain = step % 2 == 0 ? 0.01 : 0 }
    controller.noteOn(key: 48, velocity: 100)
    controller.noteOff(key: 48)
    check(player.render(seconds: 0.1) > 0.001, "after 3000 slider movements a key sounds")
    let quiet = left()
    check(quiet < 0.001, "and its release is not lost: \(db(quiet)) dBFS")

    // The slider moves while a render that lifts the pedal is under way.
    player.midi(0xB0, 64, 0)
    _ = interrupt(player) { controller.sustain = 1 }
    player.render()
    parameter(PianoParameter.sustain).value = 0
    player.render()
    controller.noteOn(key: 48, velocity: 100)
    player.render(seconds: 0.2)
    controller.noteOff(key: 48)
    let lifted = left()
    check(lifted < 0.001, "a pedal the host lifted is up: \(db(lifted)) dBFS")
}

func a_newer_state_is_kept() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    var newer = unit.fullState!
    newer[Key.schemaVersion] = PianoAudioUnit.stateSchemaVersion + 1
    newer["pianoEmulator.somethingNew"] = "kept"
    unit.fullState = newer
    unit.deallocateRenderResources()
    try unit.allocateRenderResources()
    check(
        NSDictionary(dictionary: unit.fullState ?? [:]).isEqual(to: newer),
        "a state of a newer schema is returned whole")
    check(unit.presetError != nil && unit.currentPreset == nil, "and reported")
    player.midi(0x90, 60, 100)
    check(player.render(seconds: 0.2) > 0.001, "a piano plays meanwhile")
    unit.currentPreset = unit.factoryPresets?[2]
    check(
        unit.presetError == nil && presetName(unit.fullState) == "name = \"felt-intimate\"",
        "choosing another preset replaces it")
}

func the_current_preset_is_the_one_playing() throws {
    let unit = try makeUnit()
    unit.fullState = [Key.schemaVersion: 1, Key.factoryPresetNumber: 3]
    check(
        unit.currentPreset?.number == 3
            && presetName(unit.fullState) == "name = \"vintage-honkytonk\"",
        "a state with only a preset number loads that preset")

    unit.currentPreset = unit.factoryPresets?[2]
    let mine = AUAudioUnitPreset()
    mine.number = -1
    mine.name = "Mine"
    // The base class's file, without the file.
    let file = unit.fullState!
    let read: @convention(block) (AUAudioUnit, AUAudioUnitPreset, UnsafeMutableRawPointer?)
        -> NSDictionary = { _, _, _ in file as NSDictionary }
    class_replaceMethod(
        PianoAudioUnit.self, NSSelectorFromString("presetStateFor:error:"),
        imp_implementationWithBlock(read), "@@:@^@")
    unit.currentPreset = unit.factoryPresets?[0]
    unit.currentPreset = mine
    check(
        presetName(unit.fullState) == "name = \"felt-intimate\"", "a user preset brings its text")
    check(
        unit.currentPreset?.number == -1 && unit.currentPreset?.name == mine.name,
        "and is the current preset, not the factory one it was made from "
            + "(\(unit.currentPreset?.name ?? "nil"))")
}

/// A host may call `reset()` from any thread while a render is running. When
/// `pe_reset` ran beside it, this peaked at up to +6 dBFS, past the limiter.
func a_reset_does_not_race_the_render() throws {
    let player = try Player(makeUnit(), rate: 44100)
    let stop = NSLock()
    stop.lock()
    let stopped = DispatchSemaphore(value: 0)
    var resets = 0
    Thread {
        while !stop.try() {
            player.unit.reset()
            resets += 1
            usleep(100)
        }
        stopped.signal()
    }.start()
    var peak: Float = 0
    for block in 0..<6000 {
        player.midi(0x90, UInt8(40 + block % 40), 100)
        peak = max(peak, player.render())
    }
    stop.unlock()
    stopped.wait()
    check(
        resets > 100 && peak < 1,
        String(format: "peak %+.1f dBFS over %d resets", db(peak), resets))
    player.unit.deallocateRenderResources()
}

func a_reset_silences_the_next_render() throws {
    for rate in [48000.0, 44100.0] {
        let player = try Player(makeUnit(), rate: rate, frames: 300)
        player.midi(0xB0, 64, 127)
        player.midi(0x90, 48, 110)
        player.render(seconds: 0.3)
        player.unit.post(MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 72, vel: 110))
        player.unit.reset()
        check(player.unit.activeVoices == 0, "\(Int(rate)) Hz: the voice meter drops at once")
        let peak = player.render(seconds: 0.2)
        check(peak == 0, "\(Int(rate)) Hz: silence from the first sample, peak \(db(peak)) dBFS")
        check(player.unit.appliedParameters[0] == 1, "\(Int(rate)) Hz: the held pedal stays down")
        player.midi(0x90, 48, 110)
        check(player.render(seconds: 0.2) > 0.001, "\(Int(rate)) Hz: and it plays again")
        player.unit.reset()
        player.unit.post(MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 72, vel: 110))
        check(
            player.render(seconds: 0.2) > 0.001,
            "\(Int(rate)) Hz: a key pressed after the reset, before the next render, sounds")
        let press = MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 60, vel: 60)
        let release = MIDITranslation.event(MIDITranslation.Kind.noteOff, key: 60, vel: 64)
        while player.unit.post(press) {}
        player.unit.reset()
        check(
            player.unit.post(press) && player.unit.post(release),
            "\(Int(rate)) Hz: a reset makes room for new events")
        player.render()
        let bad = MIDITranslation.event(MIDITranslation.Kind.sustain, value: .nan)
        let unknown = MIDITranslation.event(MIDITranslation.Kind.outputLevel, value: 0)
        check(
            (0..<1024).allSatisfy { _ in !player.unit.post(bad) && !player.unit.post(unknown) }
                && player.unit.post(release) && player.unit.appliedParameters[0] == 1,
            "\(Int(rate)) Hz: what is not an event is refused and takes no room")
    }
}

/// The plugin's own keyboard posts on the main thread.
func the_keyboard_is_not_blocked_by_a_preset_build() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    let preset = unit.factoryPresets![1]
    let done = DispatchSemaphore(value: 0)
    DispatchQueue.global().async {
        unit.currentPreset = preset
        done.signal()
    }
    // Every post counted here started *and* returned during the build.
    var during = 0
    while done.wait(timeout: .now()) == .timedOut {
        let building = unit.currentPreset?.number == 1
        unit.post(MIDITranslation.event(MIDITranslation.Kind.sustain, value: 0.5))
        player.render()
        if building { during += 1 }
    }
    check(during > 5, "\(during) notes and renders went through while the preset was built")
    player.render()
    check(
        player.unit.appliedParameters[0] == 0.5 && unit.currentPreset?.number == 1,
        "and the new instrument has their pedal")
}

func the_last_of_two_selections_wins() throws {
    let unit = try makeUnit()
    let player = try Player(unit)
    // The first notification comes before the build it announces. Choosing
    // another preset there makes the earlier choice finish last.
    var nested = false
    let observation = unit.observe(\.presetError) { unit, _ in
        guard !nested else { return }
        nested = true
        unit.currentPreset = unit.factoryPresets?[4]
        check(presetName(unit.fullState) == "name = \"bright-stage\"", "the later choice is built first")
    }
    unit.currentPreset = unit.factoryPresets?[1]
    observation.invalidate()
    check(
        nested && unit.currentPreset?.number == 4
            && presetName(unit.fullState) == "name = \"bright-stage\"",
        "and is still there when the earlier one is: \(presetName(unit.fullState))")
    player.midi(0x90, 60, 100)
    check(player.render(seconds: 0.2) > 0.001, "and it plays")
}

func a_deallocation_waits_for_the_allocation() throws {
    let unit = try makeUnit()
    let allocated = DispatchSemaphore(value: 0)
    DispatchQueue.global().async {
        try? unit.allocateRenderResources()
        allocated.signal()
    }
    check(wait { unit.renderResourcesAllocated }, "an allocation is under way")
    unit.deallocateRenderResources()
    allocated.wait()
    check(
        !unit.renderResourcesAllocated
            && !unit.post(MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 60, vel: 90)),
        "and leaves no engine behind")
    try unit.allocateRenderResources()
    check(
        unit.post(MIDITranslation.event(MIDITranslation.Kind.noteOn, key: 60, vel: 90)),
        "the next one works")
}

func cc121_lifts_the_pedals() throws {
    let player = try Player(makeUnit())
    let status: UInt32 = 0xB0
    let words: [(String, [UInt32])] = [
        ("MIDI 1.0 UMP", [0x2 << 28 | status << 16 | 121 << 8]),
        ("MIDI 2.0 UMP", [0x4 << 28 | status << 16 | 121 << 8, 0]),
    ]
    for (name, words) in words {
        var lifted: Set<UInt32> = []
        MIDITranslation.parseUMP(words, count: words.count) {
            if $0.value == 0 { lifted.insert($0.kind) }
        }
        let pedals: Set = [
            MIDITranslation.Kind.sustain, MIDITranslation.Kind.sostenuto,
            MIDITranslation.Kind.unaCorda,
        ]
        check(lifted == pedals, "\(name): CC 121 lifts all three pedals")
    }
    player.midi(0x90, 60, 100)
    for pedal: UInt8 in [64, 66, 67] { player.midi(0xB0, pedal, 127) }
    player.render()
    let down = player.unit.appliedParameters.prefix(3)
    player.midi(0xB0, 121, 0)
    player.render()
    check(
        down.allSatisfy { $0 == 1 } && player.unit.appliedParameters.prefix(3).allSatisfy { $0 == 0 },
        "in the render block: \(Array(down)) → \(player.unit.appliedParameters.prefix(3))")
    check(player.render(seconds: 0.2) > 0.001, "and leaves the held key sounding")
}

/// A note 80 ms in, a whole number of buffers and of engine blocks at each rate:
/// off 48 kHz it starts the reported latency later than at 48, to the 128-frame
/// engine block (2.7 ms) that contains that moment.
func the_latency_is_what_a_note_waits() throws {
    func onset(_ rate: Double, frames: Int) throws -> (seconds: Double, latency: Double) {
        let unit = try makeUnit()
        check(unit.latency == 0, "\(Int(rate)) Hz: no latency before there is an engine")
        let player = try Player(unit, rate: rate, frames: frames)
        for _ in 0..<Int(0.08 * rate) / frames { player.render() }
        player.midi(0x90, 60, 100)
        for block in 0..<20 where player.render() > 0.001 {
            let samples = UnsafeBufferPointer(
                start: player.buffer.floatChannelData![0], count: frames)
            guard let first = samples.firstIndex(where: { abs($0) > 0.001 }) else { continue }
            return (Double(block * frames + first) / rate, unit.latency)
        }
        return (.infinity, unit.latency)
    }
    let direct = try onset(48000, frames: 384)
    check(direct.latency == 0, "48000 Hz: no latency")
    for (rate, frames, latency) in [(44100.0, 441, 250.0), (96000.0, 512, 510.0)] {
        let (seconds, reported) = try onset(rate, frames: frames)
        let early = direct.seconds + reported - seconds
        check(reported == latency / rate, "\(Int(rate)) Hz: \(reported * 1000) ms reported")
        check(
            early > -0.0002 && early < 128 / 48000 + 0.0002,
            String(
                format: "%.0f Hz: the note starts %.2f ms after its 48 kHz self",
                rate, (seconds - direct.seconds) * 1000))
    }
}

/// Every trim move acts, whatever the buffer size, and the last two, 24 frames
/// apart in the event list and then in the parameter tree, act in that order.
func the_trim_moves_in_order() throws {
    for rate in [48000.0, 44100.0] {
        func play(_ frames: Int, trims: Bool = true) throws -> [Float] {
            let unit = try makeUnit()
            let player = try Player(unit, rate: rate, frames: frames)
            player.midi(0x90, 60, 100)
            var out: [Float] = []
            for start in stride(from: 0, to: 8192, by: frames) {
                for (at, trim) in [(1000, Float(-24)), (4072, 0)]
                where trims && (start..<start + frames).contains(at) {
                    player.parameter(PianoParameter.outputTrim, trim, offset: at - start)
                }
                if trims, start == 4096 {
                    unit.parameterTree?.parameter(withAddress: PianoParameter.outputTrim)?.value = -6
                }
                player.render()
                out += UnsafeBufferPointer(start: player.buffer.floatChannelData![0], count: frames)
            }
            return out
        }
        let (small, large) = (try play(128), try play(512))
        let plain = try play(512, trims: false)
        let differs = small.indices.first { small[$0] != large[$0] }
        check(
            differs == nil,
            "\(Int(rate)) Hz: the same samples from buffers of 128 and 512 frames, "
                + "first difference \(differs.map(String.init) ?? "none")")
        for (part, trim) in [(2560..<3968, Float(-24)), (6144..<8192, -6)] {
            let gain = db(large[part].map(abs).max()!) - db(plain[part].map(abs).max()!)
            check(
                abs(gain - trim) < 0.1,
                String(format: "%.0f Hz: %.1f dB from frame %d", rate, gain, part.lowerBound))
        }
    }
}

func the_tail_outlasts_the_strings() throws {
    for preset in PresetLibrary.presets.indices {
        // The slowest partials are not on the same keys in every preset.
        for chord: [UInt8] in [[24, 36, 43, 48], [21, 33, 40, 45], [33, 45]] {
            let unit = try makeUnit()
            unit.currentPreset = unit.factoryPresets?[preset]
            let player = try Player(unit)
            player.midi(0xB0, 64, 127)
            for key in chord { player.midi(0x90, key, 127) }
            let peak = player.render(seconds: 0.5)
            var levels: [String] = []
            var last: Float = 1
            var elapsed = 0.5
            while elapsed < unit.tailTime {
                last = player.render(seconds: 1)
                elapsed += 1
                if Int(elapsed) % 5 == 0 { levels.append(String(format: "%.0f", db(last))) }
            }
            check(
                db(last) < db(peak) - 50,
                "\(PresetLibrary.presets[preset].resource): pedalled ff \(chord) peaks at "
                    + String(format: "%.0f dBFS, every 5 s ", db(peak)) + levels.joined(separator: " "))
        }
    }
}

func the_factory_presets_are_all_there() throws {
    // A saved project holds the number.
    let numbers = [
        "default", "salamander-c5", "felt-intimate", "vintage-honkytonk", "bright-stage",
        "concert-grand-d", "upright-parlour", "warm-grand", "felt-upright", "fortepiano",
        "small-grand",
    ]
    check(
        PresetLibrary.presets.map(\.resource) == numbers, "the numbers mean what they always meant")
    let attribution = try String(
        contentsOf: PresetLibrary.bundle.url(forResource: "ATTRIBUTION", withExtension: "md")!,
        encoding: .utf8)
    for (number, preset) in PresetLibrary.presets.enumerated() {
        let unit = try makeUnit()
        unit.currentPreset = unit.factoryPresets?[number]
        try unit.allocateRenderResources()
        check(
            unit.presetError == nil && unit.currentPreset?.number == number
                && presetName(unit.fullState) == "name = \"\(preset.resource)\"",
            "\(number) \(preset.name) loads")
        let measured = attribution.contains("## `presets/\(preset.resource).toml`")
        check(measured == (preset.credit != nil), "and is credited if its licence is in ATTRIBUTION.md")
    }
}

func every_place_states_one_version() throws {
    // The app registers the unit itself when the extension is not there.
    let folder = Bundle.main.executableURL!.deletingLastPathComponent()
    let plist = try PropertyListSerialization.propertyList(
        from: Data(contentsOf: folder.appendingPathComponent("AUv3-Info.plist")), format: nil)
    let `extension` = (plist as? [String: Any])?["NSExtension"] as? [String: Any]
    let attributes = `extension`?["NSExtensionAttributes"] as? [String: Any]
    let components = attributes?["AudioComponents"] as? [[String: Any]]
    let registered = components?.first?["version"] as? Int
    let version = PianoIdentity.version
    check(
        registered == Int(version),
        "the extension registers version \(registered ?? -1), the app \(version)")

    let name = "\(version >> 16).\(version >> 8 & 0xff).\(version & 0xff)"
    let project = try String(
        contentsOf: folder.appendingPathComponent("project.yml"), encoding: .utf8)
    let stated = project.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { $0.hasPrefix("MARKETING_VERSION:") }
    check(stated == ["MARKETING_VERSION: \"\(name)\""], "and the bundles say \(name): \(stated)")
}

// MARK: - the app

/// One MIDI 1.0 message in an event list.
func withEventList(
    _ status: UInt8, _ d1: UInt8, _ d2: UInt8, _ body: (UnsafePointer<MIDIEventList>) -> Void
) {
    var list = MIDIEventList()
    var word: UInt32 = 0x2 << 28 | UInt32(status) << 16 | UInt32(d1) << 8 | UInt32(d2)
    withUnsafeMutablePointer(to: &list) {
        let packet = MIDIEventListInit($0, ._1_0)
        _ = MIDIEventListAdd($0, MemoryLayout<MIDIEventList>.size, packet, 0, 1, &word)
        body($0)
    }
}

func a_source_that_leaves_lets_go() throws {
    let held = HeldBySource()
    var forwarded = 0
    func send(_ source: MIDIEndpointRef, _ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        withEventList(status, d1, d2) { held.receive($0, from: source) { _ in forwarded += 1 } }
    }
    func remove(_ source: MIDIEndpointRef) -> [String] {
        var sent: [String] = []
        held.remove([source]) { sent.append("\($0) \($1) \($2)") }
        return sent
    }
    held.add(1)
    held.add(2)
    for (status, d1, d2): (UInt8, UInt8, UInt8) in [
        (0x90, 60, 90), (0x90, 62, 90), (0x90, 64, 90), (0x80, 64, 64), (0x90, 65, 90),
        (0x90, 65, 0), (0xB0, 64, 127), (0xB0, 66, 127), (0xB0, 66, 0), (0xB0, 67, 127),
    ] { send(1, status, d1, d2) }
    send(2, 0x90, 62, 90)
    send(2, 0xB0, 67, 127)
    check(forwarded == 12, "every list goes through (\(forwarded))")
    let first = remove(1)
    check(first == ["128 60 64", "176 64 0"], "only what no other source holds: \(first)")
    send(1, 0x90, 70, 90)
    check(forwarded == 12, "and nothing it sent is heard after that")
    let second = remove(2)
    check(second == ["128 62 64", "176 67 0"], "the last source lets go of the rest: \(second)")

    // Half a pedal, with another keyboard's fully down on top of it.
    held.add(1)
    held.add(2)
    send(2, 0xB0, 64, 40)
    send(1, 0xB0, 64, 127)
    let half = remove(1)
    check(half == ["176 64 40"], "sustain goes back to where the other pedal is: \(half)")

    // Three pedals; the last one moved is heard, and stays when another goes.
    held.add(1)
    held.add(3)
    send(1, 0xB0, 64, 127)
    send(2, 0xB0, 64, 32)
    send(3, 0xB0, 64, 1)
    let unheard = remove(2)
    check(unheard == [], "a pedal that is not the one heard changes nothing: \(unheard)")
    _ = remove(3)
    _ = remove(1)

    // Whatever the order they go in, a pedal that was up stays up.
    for order: [MIDIEndpointRef] in [[2, 3], [3, 2]] {
        for source: MIDIEndpointRef in [1, 2, 3] { held.add(source) }
        send(1, 0xB0, 64, 127)
        send(2, 0xB0, 64, 32)
        send(3, 0xB0, 64, 0)
        let sent = order.flatMap(remove)
        check(sent == [], "\(order) go, and the pedal does not move: \(sent)")
        _ = remove(1)
    }
    // Gone together, they are not each other's others.
    for source: MIDIEndpointRef in [1, 2, 3] { held.add(source) }
    send(1, 0xB0, 64, 20)
    send(2, 0xB0, 64, 0)
    send(3, 0xB0, 64, 127)
    send(2, 0x90, 50, 90)
    send(3, 0x90, 50, 90)
    var together: [String] = []
    held.remove([2, 3]) { together.append("\($0) \($1) \($2)") }
    check(together == ["128 50 64", "176 64 20"], "two at once: \(together)")
    _ = remove(1)

    // The pedal on screen is a source too: moved last, it stays where it is.
    held.add(1)
    held.add(2)
    send(1, 0xB0, 64, 127)
    send(2, 0xB0, 64, 32)
    send(HeldBySource.panel, 0xB0, 64, 0)
    let screen = remove(2)
    check(screen == [], "the pedal lifted on screen stays up: \(screen)")
    held.add(2)
    send(HeldBySource.panel, 0xB0, 64, 64)
    send(2, 0xB0, 64, 127)
    let back = remove(2)
    check(back == ["176 64 64"], "or goes back to where it was put: \(back)")
    check(held.sources == [1], "and it is no keyboard: \(held.sources)")
    held.releaseAll {}
    _ = remove(1)

    // The panic button lets go for every source.
    held.add(1)
    held.add(2)
    send(1, 0x90, 48, 90)
    send(1, 0xB0, 64, 127)
    var panicked = false
    held.releaseAll { panicked = true }
    send(2, 0x90, 48, 90)
    send(2, 0xB0, 64, 64)
    let afterPanic = remove(2)
    check(
        panicked && afterPanic == ["128 48 64", "176 64 0"],
        "after the panic button nobody else holds anything: \(afterPanic)")
    _ = remove(1)

    // All Sound Off and All Notes Off let go of every source's keys.
    for panic: UInt8 in [120, 123] {
        held.add(1)
        held.add(2)
        send(1, 0x90, 48, 90)
        send(2, 0xB0, panic, 0)
        send(2, 0x90, 48, 90)
        let after = remove(2)
        check(after == ["128 48 64"], "CC \(panic): nobody else holds the key: \(after)")
        _ = remove(1)
    }

    // Another keyboard's pedal goes down while the first one's is being let go.
    held.add(1)
    held.add(2)
    send(1, 0xB0, 64, 127)
    let log = NSLock()
    var order: [String] = []
    func note(_ text: String) {
        log.lock()
        order.append(text)
        log.unlock()
    }
    let pressed = DispatchSemaphore(value: 0)
    held.remove([1]) { _, _, _ in
        DispatchQueue.global().async {
            withEventList(0xB0, 64, 127) { held.receive($0, from: 2) { _ in note("down") } }
            pressed.signal()
        }
        if pressed.wait(timeout: .now() + 0.3) == .success { pressed.signal() }
        note("up")
    }
    check(pressed.wait(timeout: .now() + 20) == .success, "the other keyboard is heard")
    check(order == ["up", "down"], "a pedal pressed meanwhile stays down: \(order)")
}

/// A MIDI source of our own, as a keyboard would be. `nil` where there is no
/// Core MIDI server, as in a session without a window server.
final class Keyboard {
    private var client = MIDIClientRef()
    private var source = MIDIEndpointRef()

    init?(_ name: String) {
        guard MIDIClientCreateWithBlock(name as CFString, &client, nil) == noErr,
            MIDISourceCreateWithProtocol(client, name as CFString, ._1_0, &source) == noErr
        else {
            print("    SKIP  no Core MIDI here: a real source could not be made")
            return nil
        }
    }

    func send(_ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        withEventList(status, d1, d2) { _ = MIDIReceivedEventList(source, $0) }
    }

    func unplug() {
        MIDIEndpointDispose(source)
        MIDIClientDispose(client)
    }
}

func an_unplugged_keyboard_lets_go() throws {
    guard let staying = Keyboard("app-tests staying"),
        let leaving = Keyboard("app-tests leaving")
    else { return }
    let input = MIDIInput()
    var names: [String] = []
    var received = 0
    var released: [String] = []
    input.onSourcesChanged = { names = $0 }
    input.onEventList = { _ in DispatchQueue.main.async { received += 1 } }
    input.onRelease = { released.append("\($0) \($1) \($2)") }
    input.start()
    check(
        wait { names.contains("app-tests staying") && names.contains("app-tests leaving") },
        "both keyboards are found")
    leaving.send(0x90, 60, 90)
    leaving.send(0x90, 62, 90)
    leaving.send(0x90, 64, 90)
    leaving.send(0x80, 64, 64)
    leaving.send(0xB0, 64, 127)
    leaving.send(0xB0, 67, 127)
    staying.send(0x90, 62, 90)
    staying.send(0xB0, 67, 127)
    check(wait { received == 8 }, "and heard (\(received) lists)")
    leaving.unplug()
    check(wait { !names.contains("app-tests leaving") }, "one goes away")
    check(
        released == ["128 60 64", "176 64 0"],
        "what only it held is released: \(released)")
    released = []
    input.stop()
    check(
        Set(released) == ["128 62 64", "176 67 0"], "and the rest when MIDI stops: \(released)")

    received = 0
    input.start()
    staying.send(0x90, 70, 90)
    check(wait { received == 1 }, "started again, it hears the keyboard again")
    input.stop()
    staying.unplug()
}

/// A component of our own, so that an installed appex is not what answers.
var testComponent: AudioComponentDescription {
    var description = PianoIdentity.componentDescription
    description.componentSubType = 0x5465_7374
    return description
}

/// The peak of the next `seconds` of an engine in manual rendering mode.
func offlinePeak(_ engine: AVAudioEngine, seconds: Double) throws -> Float {
    let format = engine.manualRenderingFormat
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 512)!
    var peak: Float = 0
    for _ in 0..<Int(seconds * format.sampleRate / 512) {
        _ = try engine.renderOffline(512, to: buffer)
        for frame in 0..<512 { peak = max(peak, abs(buffer.floatChannelData![0][frame])) }
    }
    return peak
}

/// The window closes and opens again while the piano is being strung: the start
/// the closing overtook is not the new window's.
@MainActor
func a_window_reopened_early_waits_for_its_own_start() throws {
    let engine = AVAudioEngine()
    try engine.enableManualRenderingMode(
        .offline, format: AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 2)!,
        maximumFrameCount: 512)
    let host = AudioHost(engine: engine, description: testComponent)
    var started = 0
    let watching = host.$statusLine.sink { if $0.contains(" Hz") { started += 1 } }
    host.start()
    check(wait { host.statusLine.hasPrefix("stringing") }, "the piano is being strung")
    host.stop()
    host.start()
    check(wait { host.controller != nil }, "the app starts: \(host.statusLine)")
    wait(2) { started > 1 }
    check(started == 1, "once (\(started))")
    host.controller?.noteOn(key: 60, velocity: 100)
    let level = try offlinePeak(engine, seconds: 0.3)
    check(level > 0.001, "and a key sounds: \(db(level)) dBFS")
    watching.cancel()
    host.stop()
    wait(1) { false }
}

@MainActor
func the_app_follows_the_hardware() throws {
    let engine = AVAudioEngine()
    func output(_ rate: Double) throws {
        engine.stop()
        try engine.enableManualRenderingMode(
            .offline, format: AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!,
            maximumFrameCount: 512)
    }
    func peak(seconds: Double) throws -> Float { try offlinePeak(engine, seconds: seconds) }
    func units() -> [AVAudioUnit] {
        engine.attachedNodes.compactMap { $0 as? AVAudioUnit }
            .filter { $0.auAudioUnit is PianoAudioUnit }
    }
    func rates() -> String {
        let unit = units().first?.auAudioUnit as? PianoAudioUnit
        return "bus \(unit?.outputBusses[0].format.sampleRate ?? 0), "
            + "engine \(unit?.engineHostSampleRate ?? 0)"
    }

    try output(44100)
    let host = AudioHost(engine: engine, description: testComponent)
    host.start()
    host.start()  // a second window
    check(wait { host.controller != nil }, "the app starts: \(host.statusLine)")
    wait(2) { false }
    check(units().count == 1, "started twice, it has one piano (\(units().count))")
    check(rates() == "bus 44100.0, engine 44100.0", "at the hardware's rate: \(rates())")
    check(host.statusLine.hasPrefix("44100 Hz — boundary-resampled"), host.statusLine)

    for rate in [96000.0, 48000.0] {
        try output(rate)
        // Twice, as a device change does.
        for _ in 0..<2 {
            NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        }
        let expected = "bus \(rate), engine \(rate)"
        check(
            wait(20) { engine.isRunning && rates() == expected },
            "the output changes to \(Int(rate)) Hz: \(rates()), running \(engine.isRunning)")
        guard engine.isRunning else { return }
        wait(1) { host.statusLine.hasPrefix("\(Int(rate)) Hz") }
        check(host.statusLine.hasPrefix("\(Int(rate)) Hz"), host.statusLine)
        host.controller?.noteOn(key: 60, velocity: 100)
        let level = try peak(seconds: 0.3)
        check(level > 0.001, String(format: "and a key still sounds (%.0f dBFS)", db(level)))
        check(units().count == 1, "still one piano")
    }

    let keyboard = Keyboard("app-tests pedal")
    if let keyboard {
        check(wait { host.midiSources.contains("app-tests pedal") }, "a keyboard is plugged in")
        keyboard.send(0xB0, 64, 127)
        wait(1) { false }
    } else {
        // The same way in, without the cable.
        AUMIDISender(unit: units()[0]).send(status: 0xB0, d1: 64, d2: 127)
    }
    func sustain() -> Float {
        (units()[0].auAudioUnit as! PianoAudioUnit).appliedParameters[0]
    }
    _ = try peak(seconds: 0.1)
    check(sustain() == 1, "a pedal goes down")

    // The panic button, with a key held on a keyboard.
    let sender = AUMIDISender(unit: units()[0])
    sender.held.add(1)
    withEventList(0x90, 48, 90) { sender.held.receive($0, from: 1, forward: sender.send(eventList:)) }
    sender.allNotesOff()
    var released: [UInt8] = []
    sender.held.remove([1]) { _, key, _ in released.append(key) }
    check(released == [], "the panic button lets go of a keyboard's keys: \(released)")

    // The pedal on screen against two keyboards' pedals, one of which leaves.
    let controller = host.controller!
    let held = (controller.noteSink as! AUMIDISender).held
    func play(_ source: MIDIEndpointRef, _ status: UInt8, _ d1: UInt8, _ d2: UInt8) {
        withEventList(status, d1, d2) {
            held.receive($0, from: source, forward: sender.send(eventList:))
        }
    }
    // A keyboard's pedal goes down once the panic button has let go of
    // everything: the view changes after that.
    held.add(1)
    controller.sustain = 1
    var pressed = false
    let watching = controller.objectWillChange.sink {
        guard !pressed else { return }
        pressed = true
        play(1, 0xB0, 64, 127)
    }
    controller.panic()
    watching.cancel()
    _ = try peak(seconds: 0.1)
    check(
        pressed && sustain() == 1 && held.position(64) == 1,
        "a pedal pressed after the panic button stays down: \(sustain())")
    held.remove([1], release: sender.send)

    for renderBetween in [true, false] {
        let when = renderBetween ? "in a later render" : "in the same render"
        held.add(1)
        held.add(2)
        controller.sustain = 0.3
        play(1, 0xB0, 64, 127)
        play(2, 0xB0, 64, 32)
        if renderBetween { _ = try peak(seconds: 0.1) }
        controller.sustain = 0
        _ = try peak(seconds: 0.1)
        check(sustain() == 0, "\(when): the pedal lifted on screen is up")
        held.remove([2], release: sender.send)
        _ = try peak(seconds: 0.1)
        check(sustain() == 0, "\(when): and stays up when a keyboard leaves")
        held.remove([1], release: sender.send)
    }
    controller.sustain = 2
    controller.sustain = .nan
    _ = try peak(seconds: 0.1)
    check(sustain() == 1, "a pedal goes no further than down: \(sustain())")
    controller.sustain = 0
    controller.sostenuto = true
    controller.unaCorda = true
    _ = try peak(seconds: 0.1)
    check(
        (units()[0].auAudioUnit as! PianoAudioUnit).appliedParameters[0..<3] == [0, 1, 1],
        "the other two pedals work from the screen")
    controller.sostenuto = false
    controller.unaCorda = false

    // A key held on screen and on a keyboard that leaves.
    held.add(1)
    play(1, 0x90, 48, 90)
    controller.noteOn(key: 48, velocity: 90)
    _ = try peak(seconds: 0.1)
    held.remove([1], release: sender.send)
    _ = try peak(seconds: 1.5)
    let stillHeld = try peak(seconds: 0.1)
    controller.noteOff(key: 48)
    _ = try peak(seconds: 1.5)
    let letGo = try peak(seconds: 0.1)
    check(
        stillHeld > 0.001 && letGo < 0.001,
        "a key held on screen sounds until it is let go of there: "
            + "\(db(stillHeld)), then \(db(letGo)) dBFS")

    // Another preset, with the pedals down on screen.
    controller.sustain = 1
    controller.sostenuto = true
    controller.unaCorda = true
    controller.presetNumber = 2
    check(wait { !controller.busy }, "a preset is chosen")
    _ = try peak(seconds: 0.1)
    let unit = units()[0].auAudioUnit as! PianoAudioUnit
    check(
        unit.currentPreset?.number == 2 && unit.appliedParameters[0..<3] == [1, 1, 1]
            && controller.sustain == 1 && controller.sostenuto && controller.unaCorda,
        "the pedals are down in it and on screen: \(unit.appliedParameters[0..<3]), "
            + "\(controller.sustain) \(controller.sostenuto) \(controller.unaCorda)")
    controller.sostenuto = false
    controller.unaCorda = false
    _ = try peak(seconds: 0.1)

    // The device changes before a pedal's last movement is rendered.
    func change(to rate: Double) throws {
        try output(rate)
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        let there = wait(20) {
            engine.isRunning && host.statusLine.hasPrefix("\(Int(rate)) Hz") && host.failure == nil
        }
        wait(0.5) { false }
        _ = try peak(seconds: 0.1)
        check(there && rates() == "bus \(rate), engine \(rate)", "the output changes: \(rates())")
    }
    try change(to: 44100)
    check(sustain() == 1, "a pedal held on screen is still down on the new device")
    controller.sustain = 0
    try change(to: 48000)
    check(sustain() == 0, "one lifted just before is up")
    held.add(1)
    play(1, 0xB0, 64, 127)
    _ = try peak(seconds: 0.1)
    check(sustain() == 1, "a keyboard's pedal goes down")
    held.remove([1], release: sender.send)
    try change(to: 96000)
    check(sustain() == 0, "and is up on the new device, the keyboard having left")

    controller.sustain = 1
    _ = try peak(seconds: 0.1)
    check(sustain() == 1, "the pedal is down again")

    host.stop()
    check(wait { !engine.isRunning }, "stopped")
    keyboard?.unplug()
    host.start()
    check(wait(20) { engine.isRunning }, "and started again")
    wait(1) { false }
    _ = try peak(seconds: 0.1)
    check(
        sustain() == 0 && host.controller?.sustain == 0, "with the pedal up, and shown so")
    host.controller?.noteOn(key: 60, velocity: 100)
    check(try peak(seconds: 0.3) > 0.001 && units().count == 1, "the same piano plays")
    host.stop()
    wait(1) { false }
}

/// The view model follows a state restored under it.
@MainActor
func the_window_shows_a_refused_state() throws {
    let unit = try makeUnit()
    let controller = PianoController(audioUnit: unit)
    check(controller.presetNumber == 0 && controller.presetError == nil, "the default is shown")
    var state = unit.fullState!
    state[Key.factoryPresetNumber] = 1
    state[Key.presetTOML] = "nonsense = 1\n"
    unit.fullState = state
    try unit.allocateRenderResources()
    check(
        wait(5) { controller.presetError != nil } && controller.presetNumber == nil,
        "a refused state: \(controller.presetError ?? "nil")")
    check(unit.fullState?[Key.presetTOML] as? String == "nonsense = 1\n", "showing it changed nothing")
    controller.presetNumber = 0
    check(
        wait(20) { unit.currentPreset?.number == 0 && controller.presetError == nil },
        "choosing the default again clears it")
    unit.currentPreset = nil
    check(wait(5) { controller.presetNumber == nil }, "and no preset is shown as no preset")
}

// MARK: - running them

let tests: [(String, () throws -> Void)] = [
    ("released_while_allocated", released_while_allocated),
    ("a_refused_preset_is_kept", a_refused_preset_is_kept),
    ("the_text_outranks_the_preset_number", the_text_outranks_the_preset_number),
    (
        "a_session_with_the_old_soundboards_fields_opens",
        a_session_with_the_old_soundboards_fields_opens
    ),
    ("a_number_without_a_preset_is_kept", a_number_without_a_preset_is_kept),
    ("the_new_piano_starts_with_an_empty_queue", the_new_piano_starts_with_an_empty_queue),
    ("a_render_leaves_what_comes_after_it", a_render_leaves_what_comes_after_it),
    ("a_refused_state_stops_the_build_before_it", a_refused_state_stops_the_build_before_it),
    ("a_host_cannot_edit_the_presets", a_host_cannot_edit_the_presets),
    (
        "an_observer_can_tear_down_what_it_hears_was_refused",
        an_observer_can_tear_down_what_it_hears_was_refused
    ),
    ("the_plugin_view_plays_in_order", { try MainActor.assumeIsolated(the_plugin_view_plays_in_order) }),
    ("a_newer_state_is_kept", a_newer_state_is_kept),
    ("the_current_preset_is_the_one_playing", the_current_preset_is_the_one_playing),
    ("a_reset_does_not_race_the_render", a_reset_does_not_race_the_render),
    ("a_reset_silences_the_next_render", a_reset_silences_the_next_render),
    ("the_keyboard_is_not_blocked_by_a_preset_build", the_keyboard_is_not_blocked_by_a_preset_build),
    ("the_last_of_two_selections_wins", the_last_of_two_selections_wins),
    (
        "a_deallocation_waits_for_the_allocation",
        a_deallocation_waits_for_the_allocation
    ),
    ("cc121_lifts_the_pedals", cc121_lifts_the_pedals),
    ("the_latency_is_what_a_note_waits", the_latency_is_what_a_note_waits),
    ("the_trim_moves_in_order", the_trim_moves_in_order),
    ("the_tail_outlasts_the_strings", the_tail_outlasts_the_strings),
    ("the_factory_presets_are_all_there", the_factory_presets_are_all_there),
    ("every_place_states_one_version", every_place_states_one_version),
    ("a_source_that_leaves_lets_go", a_source_that_leaves_lets_go),
    ("an_unplugged_keyboard_lets_go", an_unplugged_keyboard_lets_go),
    (
        "a_window_reopened_early_waits_for_its_own_start",
        { try MainActor.assumeIsolated(a_window_reopened_early_waits_for_its_own_start) }
    ),
    ("the_app_follows_the_hardware", { try MainActor.assumeIsolated(the_app_follows_the_hardware) }),
    (
        "the_window_shows_a_refused_state",
        { try MainActor.assumeIsolated(the_window_shows_a_refused_state) }
    ),
]

if let name = CommandLine.arguments.dropFirst().first {
    guard let test = tests.first(where: { $0.0 == name }) else {
        print("no test \(name); there are \(tests.map(\.0))")
        exit(2)
    }
    do { try test.1() } catch { check(false, "threw \(error)") }
    exit(failures == 0 ? 0 : 1)
}
/// The slowest test takes 50 s here, on a busy machine.
let deadline: TimeInterval = 600
var failed: [String] = []
for (name, _) in tests {
    print("  \(name)")
    let child = Process()
    child.executableURL = Bundle.main.executableURL
    child.arguments = [name]
    let ended = DispatchSemaphore(value: 0)
    child.terminationHandler = { _ in ended.signal() }
    try child.run()
    if ended.wait(timeout: .now() + deadline) == .timedOut {
        print("    FAIL  not finished after \(Int(deadline)) s")
        kill(child.processIdentifier, SIGKILL)
    }
    child.waitUntilExit()
    if child.terminationStatus != 0 || child.terminationReason != .exit {
        if child.terminationReason != .exit {
            print("    FAIL  killed by signal \(child.terminationStatus)")
        }
        failed.append(name)
    }
}
print(failed.isEmpty ? "all \(tests.count) passed" : "\(failed.count) failed: \(failed)")
exit(failed.isEmpty ? 0 : 1)
