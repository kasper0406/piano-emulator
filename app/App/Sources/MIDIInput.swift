//  MIDIInput.swift — Core MIDI, straight into the audio unit.
//
//  `DISTRIBUTION.md` §MIDI: "Standalone: Core MIDI directly.
//  `MIDIInputPortCreateWithProtocol` plus a virtual destination so other apps
//  can play us." Both are here, and both ask for MIDI 2.0, which means Core
//  MIDI up-translates a MIDI 1.0 keyboard for us and hands a UMP source its own
//  sixteen bits — the engine's fine velocity lane is reachable from a
//  controller that has one (`SHIPPING.md` §4, the SL88 MK2).
//
//  Nothing is translated here. The `MIDIEventList` goes to the audio unit whole,
//  through `AUMIDIEventListBlock`, and is parsed in the render block, by
//  `MIDITranslation`, which is the same code the plugin uses when a DAW is the
//  one sending. The same parser is run here only to know what each source is
//  holding down, so that a keyboard whose cable is pulled lets go of it.
//
//  The block-based Core MIDI API is used throughout (`MIDIClientCreateWithBlock`,
//  `MIDIInputPortCreateWithProtocol` with a receive block), so there is no
//  `@convention(c)` callback and no hand-boxed context.
//
//  SPDX-License-Identifier: MIT

import CPianoEmulator
import CoreMIDI
import Foundation
import os

final class MIDIInput: @unchecked Sendable {
    /// Called on Core MIDI's receive thread, once per arriving list.
    var onEventList: ((UnsafePointer<MIDIEventList>) -> Void)?
    /// Called on the main thread with MIDI 1.0 messages that let go of what a
    /// source was holding when it went away. Lists that arrive meanwhile wait.
    var onRelease: ((_ status: UInt8, _ d1: UInt8, _ d2: UInt8) -> Void)?
    /// Called on the main thread whenever the set of connected sources changes.
    var onSourcesChanged: (([String]) -> Void)?

    private var client = MIDIClientRef()
    private var port = MIDIPortRef()
    private var virtualDestination = MIDIEndpointRef()
    private let held: HeldBySource
    /// Whatever plays our virtual destination.
    private static let virtualSource = MIDIEndpointRef(0)

    private static let log = Logger(subsystem: "dev.pianoemulator.app", category: "MIDIInput")

    init(held: HeldBySource = HeldBySource()) {
        self.held = held
    }

    func start() {
        var status = MIDIClientCreateWithBlock("Piano Emulator" as CFString, &client) {
            [weak self] notification in
            // `kMIDIMsgSetupChanged` covers a keyboard being plugged in or
            // pulled out; rescanning is cheap and idempotent.
            // Core MIDI picks the thread this arrives on.
            if notification.pointee.messageID == .msgSetupChanged {
                DispatchQueue.main.async { self?.connectAllSources() }
            }
        }
        guard status == noErr else {
            MIDIInput.log.error("MIDIClientCreateWithBlock failed: \(status)")
            return
        }

        status = MIDIInputPortCreateWithProtocol(
            client, "Input" as CFString, ._2_0, &port
        ) { [weak self] eventList, source in
            // The connection's refCon is the source's own number.
            guard let self else { return }
            self.held.receive(
                eventList, from: MIDIEndpointRef(UInt(bitPattern: source)), forward: self.onEventList)
        }
        if status != noErr {
            MIDIInput.log.error("MIDIInputPortCreateWithProtocol failed: \(status)")
        }

        held.add(MIDIInput.virtualSource)
        // A virtual destination, so any other app on the machine can play this
        // piano without a cable.
        status = MIDIDestinationCreateWithProtocol(
            client, "Piano Emulator" as CFString, ._2_0, &virtualDestination
        ) { [weak self] eventList, _ in
            guard let self else { return }
            self.held.receive(eventList, from: MIDIInput.virtualSource, forward: self.onEventList)
        }
        if status != noErr {
            MIDIInput.log.error("MIDIDestinationCreateWithProtocol failed: \(status)")
        }

        connectAllSources()
    }

    func stop() {
        release(held.sources)
        if virtualDestination != 0 { MIDIEndpointDispose(virtualDestination) }
        if port != 0 { MIDIPortDispose(port) }
        if client != 0 { MIDIClientDispose(client) }
        virtualDestination = 0
        port = 0
        client = 0
    }

    private func release(_ sources: Set<MIDIEndpointRef>) {
        held.remove(sources) { onRelease?($0, $1, $2) }
    }

    private func connectAllSources() {
        guard port != 0 else { return }
        var names: [String] = []
        let present = Set((0..<MIDIGetNumberOfSources()).map(MIDIGetSource))
        let connected = held.sources.subtracting([MIDIInput.virtualSource])
        let gone = connected.subtracting(present)
        // Usually refused, the source being gone; needed if the same endpoint
        // comes back.
        for source in gone { MIDIPortDisconnectSource(port, source) }
        release(gone)
        for index in 0..<MIDIGetNumberOfSources() {
            let source = MIDIGetSource(index)
            guard source != 0 else { continue }
            names.append(MIDIInput.name(of: source))
            if !connected.contains(source) {
                held.add(source)
                let refCon = UnsafeMutableRawPointer(bitPattern: UInt(source))
                if MIDIPortConnectSource(port, source, refCon) != noErr {
                    held.remove([source]) { _, _, _ in }
                }
            }
        }
        onSourcesChanged?(names)
    }

    private static func name(of endpoint: MIDIEndpointRef) -> String {
        var unmanaged: Unmanaged<CFString>?
        guard MIDIObjectGetStringProperty(endpoint, kMIDIPropertyDisplayName, &unmanaged) == noErr,
            let value = unmanaged?.takeRetainedValue()
        else {
            return "unnamed source"
        }
        return value as String
    }
}

/// What each connected source is holding down. Written on Core MIDI's receive
/// thread and the main one.
final class HeldBySource: @unchecked Sendable {
    private struct Held {
        var keys: Set<UInt8> = []
        /// Where CC 64, 66 and 67 were last put, 0…1, and when.
        var pedals: [UInt8: (position: Float, order: UInt64)] = [:]
    }

    /// The keys and pedals on screen are one more source, which never leaves.
    static let panel = MIDIEndpointRef.max

    private let lock = NSLock()
    private var held = [panel: Held()]
    private var order: UInt64 = 0
    /// Where each pedal is for the piano, and the source that put it there.
    private var heard: [UInt8: (position: Float, source: MIDIEndpointRef)] = [:]

    private func update(_ source: MIDIEndpointRef, _ event: pe_event_t) {
        func pedal(_ controller: UInt8) {
            order += 1
            held[source]!.pedals[controller] = (event.value, order)
            heard[controller] = (event.value, source)
        }
        switch event.kind {
        case MIDITranslation.Kind.noteOn: held[source]!.keys.insert(UInt8(event.key))
        case MIDITranslation.Kind.noteOff: held[source]!.keys.remove(UInt8(event.key))
        case MIDITranslation.Kind.allNotesOff, MIDITranslation.Kind.allSoundOff:
            // The engine lets go of every key, whoever held it.
            for source in held.keys { held[source]!.keys.removeAll() }
        case MIDITranslation.Kind.sustain: pedal(MIDITranslation.ccSustain)
        case MIDITranslation.Kind.sostenuto: pedal(MIDITranslation.ccSostenuto)
        case MIDITranslation.Kind.unaCorda: pedal(MIDITranslation.ccUnaCorda)
        default: break
        }
    }

    var sources: Set<MIDIEndpointRef> {
        lock.lock()
        defer { lock.unlock() }
        return Set(held.keys).subtracting([HeldBySource.panel])
    }

    func add(_ source: MIDIEndpointRef) {
        lock.lock()
        defer { lock.unlock() }
        held[source] = Held()
    }

    /// Notes what a list does and passes it on, under the lock, so that nothing
    /// a source sent can land after its release.
    func receive(
        _ eventList: UnsafePointer<MIDIEventList>, from source: MIDIEndpointRef,
        forward: ((UnsafePointer<MIDIEventList>) -> Void)?
    ) {
        lock.lock()
        defer { lock.unlock() }
        guard held[source] != nil else { return }
        MIDITranslation.parse(eventList) { update(source, $0) }
        forward?(eventList)
    }

    /// Where a pedal is for the piano.
    func position(_ controller: UInt8) -> Float {
        lock.lock()
        defer { lock.unlock() }
        return heard[controller]?.position ?? 0
    }

    /// Sends where the pedals are, up ones too: a piano that was rebuilt starts
    /// with the positions it last rendered, and what was sent since is lost.
    func resendPedals(_ send: (_ status: UInt8, _ d1: UInt8, _ d2: UInt8) -> Void) {
        lock.lock()
        defer { lock.unlock() }
        for controller in [
            MIDITranslation.ccSustain, MIDITranslation.ccSostenuto, MIDITranslation.ccUnaCorda,
        ] {
            send(0xB0, controller, UInt8(((heard[controller]?.position ?? 0) * 127).rounded()))
        }
    }

    /// The panic button: nobody holds anything any more. `send` tells the piano,
    /// under the lock, so that a key pressed meanwhile comes after it.
    func releaseAll(_ send: () -> Void) {
        lock.lock()
        defer { lock.unlock() }
        for source in held.keys { held[source] = Held() }
        heard = [:]
        send()
    }

    /// Forgets sources, together, and sends the MIDI 1.0 messages that let go of
    /// what they held, except what another source holds too. Under the lock as
    /// well: a key pressed on another keyboard meanwhile has to come after them.
    func remove(
        _ sources: Set<MIDIEndpointRef>,
        release: (_ status: UInt8, _ d1: UInt8, _ d2: UInt8) -> Void
    ) {
        lock.lock()
        defer { lock.unlock() }
        let gone = sources.compactMap { held.removeValue(forKey: $0) }
        for key in Set(gone.flatMap(\.keys)).sorted()
        where !held.values.contains(where: { $0.keys.contains(key) }) {
            release(0x80, key, UInt8(MIDITranslation.defaultReleaseVelocity))
        }
        // The last source to move a pedal is the one that is heard. If it has
        // gone and left the pedal down, the pedal goes where the last of the
        // others put it. One that is up stays up.
        for (controller, last) in heard.sorted(by: { $0.key < $1.key })
        where last.position > 0 && sources.contains(last.source) {
            let left = held.filter { $0.value.pedals[controller] != nil }
                .max { $0.value.pedals[controller]!.order < $1.value.pedals[controller]!.order }
            let position = left?.value.pedals[controller]?.position ?? 0
            heard[controller] = left.map { (position, $0.key) }
            release(0xB0, controller, UInt8((position * 127).rounded()))
        }
    }
}
