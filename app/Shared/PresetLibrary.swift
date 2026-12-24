//  PresetLibrary.swift — the shipped instruments, read out of the bundle.
//
//  This list is the only one. `app/project.yml` copies the whole of `presets/`
//  into the appex (and into the container app, for the in-process fallback of
//  `AudioHost`), and `app/build.sh` reads the `resource:` names below and fails
//  the build if one of them is not in both bundles.
//
//  SPDX-License-Identifier: MIT

import Foundation

public struct PianoFactoryPreset: Sendable {
    /// What the host's preset menu shows.
    public let name: String
    /// The resource, without the `.toml`.
    public let resource: String
    /// The recordings the preset's parameters were estimated from, directly or
    /// through the preset it was voiced from, credited as their licence asks
    /// (`ATTRIBUTION.md`, which ships in the bundle). `nil` where there are none.
    public var credit: String?
}

public enum PresetLibrary {
    /// Order is the factory-preset numbering and is part of the saved state:
    /// a project stores the *number*, so these never get reordered. New presets
    /// are appended.
    public static let presets: [PianoFactoryPreset] = [
        PianoFactoryPreset(name: "Modern Grand", resource: "default"),
        PianoFactoryPreset(
            name: "Salamander C5 (measured)", resource: "salamander-c5",
            credit: """
                Parameters estimated from the Salamander Grand Piano V3 by Alexander Holm, \
                CC BY 3.0 (creativecommons.org/licenses/by/3.0)
                """),
        PianoFactoryPreset(name: "Felt Intimate", resource: "felt-intimate"),
        PianoFactoryPreset(name: "Vintage Honkytonk", resource: "vintage-honkytonk"),
        PianoFactoryPreset(name: "Bright Stage", resource: "bright-stage"),
        PianoFactoryPreset(
            name: "Concert Grand D (measured)", resource: "concert-grand-d",
            credit: """
                Parameters estimated from the bitKlavier Grand Sample Library by Daniel Trueman, \
                Princeton University, CC BY 4.0 (creativecommons.org/licenses/by/4.0)
                """),
        PianoFactoryPreset(
            name: "Upright Parlour (measured)", resource: "upright-parlour",
            credit: """
                Parameters estimated from VCSL's Upright Piano, Knight by Versilian Studios LLC, \
                sampled by Simon Dalzell, CC0 1.0
                """),
        PianoFactoryPreset(
            name: "Warm Grand", resource: "warm-grand",
            credit: """
                Voiced by hand from parameters estimated from the Salamander Grand Piano V3 by \
                Alexander Holm, CC BY 3.0 (creativecommons.org/licenses/by/3.0)
                """),
        PianoFactoryPreset(
            name: "Felt Upright", resource: "felt-upright",
            credit: """
                Voiced by hand from parameters estimated from VCSL's Upright Piano, Knight by \
                Versilian Studios LLC, sampled by Simon Dalzell, CC0 1.0
                """),
        PianoFactoryPreset(name: "Fortepiano", resource: "fortepiano"),
        PianoFactoryPreset(
            name: "Small Grand (measured)", resource: "small-grand",
            credit: """
                Parameters estimated from the Headroom Piano by Bengt Nilsson, \
                CC BY 4.0 (creativecommons.org/licenses/by/4.0)
                """),
    ]

    /// The bundle the AU implementation lives in — the appex when hosted, the
    /// container app when the app is running the class in process. `Bundle(for:)`
    /// answers both without either having to know which it is.
    public static var bundle: Bundle {
        Bundle(for: BundleToken.self)
    }

    public static func toml(forPresetNumber number: Int) -> String? {
        guard presets.indices.contains(number) else { return nil }
        return toml(named: presets[number].resource)
    }

    public static func toml(named resource: String) -> String? {
        guard let url = bundle.url(forResource: resource, withExtension: "toml") else {
            return nil
        }
        return try? String(contentsOf: url, encoding: .utf8)
    }

    private final class BundleToken {}
}
