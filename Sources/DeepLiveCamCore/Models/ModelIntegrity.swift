import CryptoKit
import Foundation

/// Result of checking one model file against the SHA-256 checksum stored by
/// HuggingFace for that file.
public enum ChecksumState: Sendable, Equatable {
    /// Not checked yet.
    case unchecked
    /// SHA-256 matches the checksum in the catalog.
    case verified
    /// The file hash differs from the catalog checksum.
    case mismatch
    /// The catalog has no checksum for this file (unknown upstream file).
    case noChecksum
    /// The file is present but could not be read to compute its hash.
    case unreadable

    /// True when the file is present but does not match its checksum.
    public var isBad: Bool {
        switch self {
        case .mismatch, .unreadable: return true
        default: return false
        }
    }

    /// True when the file hash was computed and differs from the catalog.
    public var isMismatch: Bool {
        self == .mismatch
    }
}

/// Streaming SHA-256 helpers shared by the downloader, the Model Manager and
/// the CLI. Files are hashed in 1 MiB chunks so large models never load into
/// memory.
public enum ModelIntegrity {
    /// SHA-256 of a file as lowercase hex, or nil when the file cannot be read.
    public static func sha256(of url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        do {
            while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
                hasher.update(data: chunk)
            }
        } catch {
            return nil
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Compare a file with the expected SHA-256 (hex, case-insensitive).
    public static func checksumState(of url: URL, expectedSHA256: String?) -> ChecksumState {
        guard let expected = expectedSHA256?.lowercased(), !expected.isEmpty else {
            return .noChecksum
        }
        guard let actual = sha256(of: url) else { return .unreadable }
        return actual == expected ? .verified : .mismatch
    }

    // MARK: - User-facing messages

    /// Clear sentence for an installed file that failed its size or SHA-256
    /// check, or nil when the file is absent or looks valid so far.
    public static func problemDescription(for status: InstalledModels.ModelStatus) -> String? {
        guard status.installed else { return nil }
        if status.sizeMismatch {
            return "Wrong file size — the file is damaged. Download it again."
        }
        switch status.checksum {
        case .mismatch:
            return "SHA-256 check failed — the file is damaged or incomplete. Download it again."
        case .unreadable:
            return "Couldn't read the file to check its SHA-256. Download it again."
        default:
            return nil
        }
    }

    /// Header summary after a checksum pass: names every damaged file and
    /// tells the user to download it again. Nil when nothing is damaged.
    public static func damagedSummary(for statuses: [InstalledModels.ModelStatus]) -> String? {
        let damaged = statuses.filter(\.damaged)
        guard !damaged.isEmpty else { return nil }
        let names = damaged.map(\.entry.name).joined(separator: ", ")
        let reason: String
        if damaged.contains(where: { $0.checksum.isMismatch }) {
            reason = "SHA-256 check failed."
        } else if damaged.contains(where: { $0.checksum == .unreadable }) {
            reason = "The file could not be read for the SHA-256 check."
        } else {
            reason = "Wrong file size."
        }
        return "\(damaged.count) model file(s) need a new download: \(names). "
            + "\(reason) Use Download again."
    }

    // MARK: - Selected-model startup check

    /// Check the model files selected for the pipeline when the app starts.
    ///
    /// Explicit swap, enhancer and upscaler picks are checked in pipeline
    /// order. When the swapper is "Auto" the first inswapper candidate the
    /// engine will load is checked instead. When the resolved swapper is a
    /// CSCS model, its catalog companion files (the CSCS ArcFace model and
    /// identity adapter, which the engine loads automatically) are checked
    /// right after the swapper. A missing or empty file and a file with the
    /// wrong byte size are reported without hashing; a file with the right
    /// size is hashed against the catalog SHA-256. Only selected files and the
    /// companions their swapper needs are checked, so unrelated damaged files
    /// do not raise a startup warning.
    ///
    /// This reads and hashes large files synchronously. Call it on a
    /// background task, not on the main thread. It checks `Task.isCancelled`
    /// between files so a superseded check stops hashing more files.
    public static func checkSelectedModels() -> SelectedModelCheckResult {
        checkSelectedModels(swap: ModelSelection.swapModel,
                            enhancer: ModelSelection.enhancerModel,
                            upscaler: ModelSelection.upscalerModel,
                            statuses: InstalledModels.status(),
                            modelsRoot: ModelStore.modelsRoot(),
                            mask: ModelSelection.faceMask)
    }

    /// Testable form of `checkSelectedModels()` with an explicit status list
    /// and models folder. `modelsRoot` is used only to resolve the "Auto"
    /// swapper candidate.
    public static func checkSelectedModels(
        swap: String?, enhancer: String?, upscaler: String?,
        statuses: [InstalledModels.ModelStatus], modelsRoot: URL,
        mask: FaceMask = .none
    ) -> SelectedModelCheckResult {
        var problems: [SelectedModelProblem] = []

        func catalogStatus(_ name: String?, category: ModelCategory)
            -> InstalledModels.ModelStatus? {
            guard let name = name?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !name.isEmpty else { return nil }
            return statuses.first {
                $0.entry.category == category && $0.entry.name == name
            }
        }

        func check(_ role: SelectedModelRole, _ status: InstalledModels.ModelStatus) {
            guard !Task.isCancelled else { return }
            guard status.installed else {
                problems.append(SelectedModelProblem(
                    role: role, name: status.entry.name,
                    message: "The file is missing or empty. Download it again."))
                return
            }
            var checked = status
            if !checked.sizeMismatch {
                if let expected = checked.entry.sha256, !expected.isEmpty {
                    checked.checksum = checksumState(of: checked.url, expectedSHA256: expected)
                } else {
                    checked.checksum = .noChecksum
                }
            }
            if let problem = problemDescription(for: checked) {
                problems.append(SelectedModelProblem(role: role, name: checked.entry.name,
                                                     message: problem))
            }
        }

        // Companion files are loaded automatically by the engine for a CSCS
        // swapper (ArcFace model + identity adapter). A damaged or missing
        // companion breaks the swap just like a damaged swapper, so it gets
        // the same download-again warning.
        func checkCompanions(for swapperName: String) {
            for companion in InstalledModels.companionEntries(for: swapperName) {
                guard !Task.isCancelled else { return }
                if let status = catalogStatus(companion.name, category: companion.category) {
                    check(.companion, status)
                }
            }
        }

        let swapName = swap?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let swapName, !swapName.isEmpty {
            if let status = catalogStatus(swapName, category: .swap) {
                check(.swap, status)
                checkCompanions(for: status.entry.name)
            }
        } else {
            // Auto follows the engine's own candidate order: the first file
            // present on disk is the one it will load. A local CoreML copy
            // has no catalog entry or checksum, so it is skipped safely.
            let fm = FileManager.default
            if let actual = SwapEngine.swapCandidates(preferred: nil).first(where: {
                fm.fileExists(atPath: modelsRoot.appendingPathComponent($0).path)
            }), let status = catalogStatus(actual, category: .swap) {
                check(.swap, status)
                checkCompanions(for: status.entry.name)
            }
        }
        if let status = catalogStatus(enhancer, category: .enhancer) { check(.enhancer, status) }
        if let status = catalogStatus(upscaler, category: .upscaler) { check(.upscaler, status) }
        if let file = mask.file, let status = catalogStatus(file, category: .matting) {
            check(.mask, status)
        }
        return SelectedModelCheckResult(problems: problems)
    }
}

/// Role of a model file selected for the pipeline.
public enum SelectedModelRole: String, Sendable, CaseIterable {
    case swap = "Swap model"
    /// Extra file a swapper needs (for example the CSCS ArcFace model and
    /// identity adapter). It is listed under Face analysis in the Model
    /// Manager, so the warning opens that category for a bad companion.
    case companion = "Companion file"
    case enhancer = "Enhancer"
    case upscaler = "Upscaler"
    case mask = "Face mask"

    /// Catalog category that holds this role's files.
    public var category: ModelCategory {
        switch self {
        case .swap: return .swap
        case .companion: return .analysis
        case .enhancer: return .enhancer
        case .upscaler: return .upscaler
        case .mask: return .matting
        }
    }
}

/// One selected model file that failed its size or SHA-256 check.
public struct SelectedModelProblem: Sendable, Equatable, Identifiable {
    public let role: SelectedModelRole
    public let name: String
    /// Clear sentence that tells the user to download the file again.
    public let message: String

    public init(role: SelectedModelRole, name: String, message: String) {
        self.role = role
        self.name = name
        self.message = message
    }

    public var id: String { "\(role.rawValue)|\(name)" }

    /// "Swap model cscs_256.onnx: SHA-256 check failed — … Download it again."
    public var text: String { "\(role.rawValue) \(name): \(message)" }
}

/// Outcome of checking the selected swap, companion, enhancer and upscaler
/// files.
public struct SelectedModelCheckResult: Sendable, Equatable {
    /// Selected files that failed; empty when every checked file is good.
    public let problems: [SelectedModelProblem]

    public init(problems: [SelectedModelProblem]) {
        self.problems = problems
    }

    public var isOK: Bool { problems.isEmpty }

    /// Clear download-again message for a warning banner or log, or nil when
    /// all checked files are good.
    public var summary: String? {
        guard !problems.isEmpty else { return nil }
        if problems.count == 1, let problem = problems.first { return problem.text }
        return "\(problems.count) selected model files need a new download. Download them again.\n"
            + problems.map(\.text).joined(separator: "\n")
    }
}
