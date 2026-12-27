import Foundation

/// In-app model fetcher for the full `hacksider/deep-live-cam` collection.
///
/// Mirrors `modules/model_downloader.py`: byte-exact sizes are verified and a
/// truncated transfer is discarded; interrupted transfers resume from a
/// `.part` file. Unlike the Python helper this can write into **any** folder,
/// so a user can keep models on a different drive (see `ModelStore`).
@available(macOS 15, *)
public final class ModelDownloader: @unchecked Sendable {
    public init() {}

    public struct Progress: Sendable {
        public var file: String
        public var received: Int64
        public var expected: Int64
        public var doneFiles: Int
        public var totalFiles: Int
        /// 0…1 overall progress across the batch.
        public var overallFraction: Double {
            guard totalFiles > 0 else { return 0 }
            let fileFraction = expected > 0 ? min(1, Double(received) / Double(expected)) : 0
            return (Double(doneFiles) + fileFraction) / Double(totalFiles)
        }
    }

    public enum DownloadError: LocalizedError {
        case badURL(String)
        case http(String, Int)
        case sizeMismatch(String, Int64, Int64)
        case transport(String)

        public var errorDescription: String? {
            switch self {
            case .badURL(let f): return "Bad download URL for \(f)."
            case .http(let f, let code): return "\(f): server returned HTTP \(code)."
            case .sizeMismatch(let f, let got, let want):
                return "\(f): got \(got) bytes, expected \(want) — discarded."
            case .transport(let m): return m
            }
        }
    }

    // MARK: - Single file

    /// Download (or resume) one catalog entry into the configured roots.
    /// Returns the final on-disk URL. `skipExisting` avoids re-fetching a file
    /// that is already the correct size.
    @discardableResult
    public func download(_ entry: CatalogEntry,
                         modelsRoot: URL,
                         insightfaceRoot: URL,
                         skipExisting: Bool = true,
                         onProgress: @Sendable (Int64, Int64) -> Void = { _, _ in }) async throws -> URL {
        let fm = FileManager.default
        let dest = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                         insightfaceRoot: insightfaceRoot)
        let part = dest.appendingPathExtension("part")
        if skipExisting, isComplete(entry, at: dest) {
            // A partial left over from an interrupted attempt is now redundant.
            if fm.fileExists(atPath: part.path) { try? fm.removeItem(at: part) }
            onProgress(entry.size, entry.size)
            return dest
        }
        guard let url = ModelCatalog.downloadURL(entry) else {
            throw DownloadError.badURL(entry.name)
        }
        try fm.createDirectory(at: dest.deletingLastPathComponent(),
                               withIntermediateDirectories: true)

        var resumeFrom: Int64 = 0
        if let attrs = try? fm.attributesOfItem(atPath: part.path),
           let size = attrs[.size] as? NSNumber {
            resumeFrom = size.int64Value
        }
        // A stale oversized partial is useless — start clean.
        if entry.size > 0, resumeFrom > entry.size {
            try? fm.removeItem(at: part)
            resumeFrom = 0
        }

        var request = URLRequest(url: url)
        request.setValue("Deep-Live-Cam-macOS", forHTTPHeaderField: "User-Agent")
        if resumeFrom > 0 {
            request.setValue("bytes=\(resumeFrom)-", forHTTPHeaderField: "Range")
        }

        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        try Task.checkCancellation()
        guard let http = response as? HTTPURLResponse else {
            throw DownloadError.transport("\(entry.name): no HTTP response.")
        }
        // Server ignored the Range header → restart from zero.
        if resumeFrom > 0, http.statusCode == 200 {
            try? fm.removeItem(at: part)
            resumeFrom = 0
        }
        guard http.statusCode == 200 || http.statusCode == 206 else {
            throw DownloadError.http(entry.name, http.statusCode)
        }

        let remaining = http.expectedContentLength > 0 ? http.expectedContentLength : 0
        let total = entry.size > 0 ? entry.size : (resumeFrom + remaining)
        if !fm.fileExists(atPath: part.path) {
            fm.createFile(atPath: part.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: part)
        defer { try? handle.close() }
        try handle.seekToEnd()

        var received = resumeFrom
        var buffer = [UInt8]()
        buffer.reserveCapacity(1 << 20)
        onProgress(received, total)
        for try await byte in bytes {
            try Task.checkCancellation()
            buffer.append(byte)
            if buffer.count >= 1 << 20 {
                try handle.write(contentsOf: Data(buffer))
                received += Int64(buffer.count)
                buffer.removeAll(keepingCapacity: true)
                onProgress(received, total)
            }
        }
        if !buffer.isEmpty {
            try handle.write(contentsOf: Data(buffer))
            received += Int64(buffer.count)
            onProgress(received, total)
        }
        try handle.synchronize()

        if entry.size > 0, received != entry.size {
            try? fm.removeItem(at: part)
            throw DownloadError.sizeMismatch(entry.name, received, entry.size)
        }
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.moveItem(at: part, to: dest)
        AppLog.line("model: downloaded \(entry.remotePath) → \(dest.path) (\(received) bytes)")
        return dest
    }

    // MARK: - Batch

    /// Download several entries in order, reporting per-file + overall progress.
    @discardableResult
    public func download(_ entries: [CatalogEntry],
                         modelsRoot: URL,
                         insightfaceRoot: URL,
                         skipExisting: Bool = true,
                         onProgress: @Sendable (Progress) -> Void) async throws -> [URL] {
        var done = 0
        var written: [URL] = []
        for entry in entries {
            try Task.checkCancellation()
            let doneFiles = done
            let totalFiles = entries.count
            let url = try await download(entry, modelsRoot: modelsRoot,
                                         insightfaceRoot: insightfaceRoot,
                                         skipExisting: skipExisting) { received, expected in
                onProgress(Progress(file: entry.name, received: received,
                                    expected: expected, doneFiles: doneFiles,
                                    totalFiles: totalFiles))
            }
            written.append(url)
            done += 1
            onProgress(Progress(file: entry.name, received: entry.size,
                                expected: entry.size, doneFiles: done,
                                totalFiles: entries.count))
        }
        return written
    }

    // MARK: - Helpers

    /// True when the file is present and (when we know the size) byte-exact.
    public func isComplete(_ entry: CatalogEntry, at url: URL) -> Bool {
        let bytes = InstalledModels.fileBytes(url)
        guard bytes > 0 else { return false }
        return entry.size <= 0 || bytes == entry.size
    }

    /// Delete a downloaded file (and any `.part`).
    public func remove(_ entry: CatalogEntry, modelsRoot: URL, insightfaceRoot: URL) throws {
        let fm = FileManager.default
        let dest = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                         insightfaceRoot: insightfaceRoot)
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        let part = dest.appendingPathExtension("part")
        if fm.fileExists(atPath: part.path) { try fm.removeItem(at: part) }
    }

    /// Catalog entries the app can run but which are not present yet.
    public static func missing(runnableOnly: Bool = false) -> [CatalogEntry] {
        InstalledModels.missing(runnableOnly: runnableOnly)
    }
}
