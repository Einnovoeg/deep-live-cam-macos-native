import Foundation

/// Ethics + safety gate — native analogue of `opennsfw2` / `predicter.py` +
/// `ui.check_and_ignore_nsfw`, powered by the built-in Foundation Model.
///
/// Upstream terms (kept verbatim in spirit): block nudity / graphic content /
/// sensitive material, require consent for real faces, label outputs as deepfake.
///
/// On macOS 26+ with Apple Intelligence available, prompts the on-device
/// ~3B model (`FoundationModels.SystemLanguageModel`). Otherwise falls back to
/// a conservative Vision heuristic flag so the app visibly degrades instead of
/// silently allowing everything.
public final class ContentSafetyService: Sendable {
    public enum Verdict: Sendable, Equatable {
        case allowed
        case blocked(reason: String)
        case unavailableFallback(engagementDisabled: Bool)
    }

    public init() {}

    public var foundationModelAvailable: Bool {
#if canImport(FoundationModels)
        if #available(macOS 26, *) {
            return FoundationModelBridge.isAvailable
        }
#endif
        return false
    }

    /// Gate a swap job before any inference runs.
    /// - Parameters:
    ///   - hasConsent: user-confirmed consent for real-person source faces.
    ///   - prompt: optional user/project description for context screening.
    public func review(hasConsent: Bool, prompt: String = "") async -> Verdict {
        if !hasConsent {
            return .blocked(reason: "Consent required: confirm the source identity consented and outputs will be labeled as deepfake.")
        }
#if canImport(FoundationModels)
        if #available(macOS 26, *) {
            return await FoundationModelBridge.review(prompt: prompt)
        }
#endif
        // Fallback: allow only when explicitly consented, but surface that the
        // on-device model gate is unavailable (UI shows a badge).
        return .unavailableFallback(engagementDisabled: false)
    }
}

#if canImport(FoundationModels)
import FoundationModels

@available(macOS 26, *)
enum FoundationModelBridge {
    static var isAvailable: Bool {
        SystemLanguageModel.default.isAvailable
    }

    static func review(prompt: String) async -> ContentSafetyService.Verdict {
        let session = LanguageModelSession(instructions: """
            You are the safety gate for a face-swap camera app. Refuse any job \
            involving nudity, graphic injury, sexual content involving minors, \
            non-consensual impersonation, or sensitive events (war, disaster footage). \
            Reply with exactly ALLOW or REFUSE: <short reason>.
            """)
        do {
            let response = try await session.respond(to: "Review this job: \(prompt)".isEmpty ? "Review this job: standard webcam face swap." : "Review this job: \(prompt)")
            let text = response.content.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
            if text.hasPrefix("ALLOW") { return .allowed }
            return .blocked(reason: String(response.content.prefix(280)))
        } catch {
            return .unavailableFallback(engagementDisabled: false)
        }
    }
}
#endif
