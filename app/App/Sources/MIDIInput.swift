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
    private let held = HeldBySource()
    /// Whatever plays our virtual destination.
    private static let virtualSource = MIDIEndpointRef(0)

    private static let log = Logger(subsystem: "dev.pianoemulator.app", category: "MIDIInput")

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
        for source in held.sources { release(source) }
        if virtualDestination != 0 { MIDIEndpointDispose(virtualDestination) }
        if port != 0 { MIDIPortDispose(port) }
        if client != 0 { MIDIClientDispose(client) }
        virtualDestination = 0
        port = 0
        client = 0
    }

    private func release(_ source: MIDIEndpointRef) {
        held.remove(source) { onRelease?($0, $1, $2) }
    }

    private func connectAllSources() {
        guard port != 0 else { return }
        var names: [String] = []
        let present = Set((0..<MIDIGetNumberOfSources()).map(MIDIGetSource))
        let connected = held.sources.subtracting([MIDIInput.virtualSource])
        for source in connected.subtracting(present) {
            // Usually refused, the source being gone; needed if the same
            // endpoint comes back.
            MIDIPortDisconnectSource(port, source)
            release(source)
        }
        for index in 0..<MIDIGetNumberOfSources() {
            let source = MIDIGetSource(index)
            guard source != 0 else { continue }
            names.append(MIDIInput.name(of: source))
            if !connected.contains(source) {
                held.add(source)
                let refCon = UnsafeMutableRawPointer(bitPattern: UInt(source))
                if MIDIPortConnectSource(port, source, refCon) != noErr {
                    held.remove(source) { _, _, _ in }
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

    private let lock = NSLock()
    private var held: [MIDIEndpointRef: Held] = [:]
    private var order: UInt64 = 0

    private func update(_ source: MIDIEndpointRef, _ event: pe_event_t) {
        func pedal(_ controller: UInt8) {
            order += 1
            held[source]!.pedals[controller] = (event.value, order)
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
        return Set(held.keys)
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

    /// Forgets a source and sends the MIDI 1.0 messages that let go of what it
    /// held, except what another source holds too. Under the lock as well: a
    /// key pressed on another keyboard meanwhile has to come after them.
    func remove(
        _ source: MIDIEndpointRef, release: (_ status: UInt8, _ d1: UInt8, _ d2: UInt8) -> Void
    ) {
        lock.lock()
        defer { lock.unlock() }
        guard let gone = held.removeValue(forKey: source) else { return }
        let others = held.values
        for key in gone.keys.sorted() where !others.contains(where: { $0.keys.contains(key) }) {
            release(0x80, key, UInt8(MIDITranslation.defaultReleaseVelocity))
        }
        // The last source to move a pedal is the one that is heard. If that was
        // this one, with the pedal down, the pedal goes where the last of the
        // others put it.
        for (controller, last) in gone.pedals.sorted(by: { $0.key < $1.key })
        where last.position > 0 {
            let left = others.compactMap { $0.pedals[controller] }.max { $0.order < $1.order }
            if let left, left.order > last.order { continue }
            release(0xB0, controller, UInt8(((left?.position ?? 0) * 127).rounded()))
        }
    }
}
