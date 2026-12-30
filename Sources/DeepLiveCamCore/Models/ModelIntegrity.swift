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
}
