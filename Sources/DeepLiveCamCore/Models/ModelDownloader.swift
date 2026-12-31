import Darwin
import Foundation

/// In-app model fetcher for the full `hacksider/deep-live-cam` collection.
///
/// Mirrors `modules/model_downloader.py`: byte-exact sizes are verified, every
/// file is also checked against the SHA-256 checksum HuggingFace stores, and a
/// bad transfer is discarded with a clear error so it can be downloaded again.
/// Interrupted transfers resume from a `.part` file. Unlike the Python helper
/// this can write into **any** folder, so a user can keep models on a
/// different drive (see `ModelStore`).
///
/// Safety rules for the final file:
/// - Every byte goes into a temporary `.part` file beside the destination.
/// - The `.part` file is size-checked and SHA-256-checked before it is used.
/// - Only after both checks pass is the destination replaced, in one atomic
///   `rename(2)` step. A damaged destination is never deleted first, so a
///   failed, cancelled or blocked download leaves the old file untouched.
/// - A failed transfer keeps the partial `.part` file, so the next attempt can
///   resume instead of starting over.
/// - Connection failures become plain guidance for network, firewall and DNS
///   blocks, and the existing retry buttons stay available.
@available(macOS 15, *)
public final class ModelDownloader: @unchecked Sendable {
    private let session: URLSession

    public convenience init() {
        self.init(session: .shared)
    }

    /// Designated initializer so tests can inject a URLSession backed by a
    /// stub URLProtocol and exercise failures without a live network.
    init(session: URLSession) {
        self.session = session
    }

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
        /// More bytes arrived than the catalog expects. File name, bytes
        /// received, expected bytes.
        case sizeMismatch(String, Int64, Int64)
        /// The server closed the transfer before the expected size. File name,
        /// bytes received, expected bytes. The partial `.part` file is kept so
        /// the next attempt can resume.
        case incompleteDownload(String, Int64, Int64)
        /// File name.
        case checksumMismatch(String)
        /// Ready-to-show sentence (already includes the file name and steps).
        case transport(String)

        public var errorDescription: String? {
            switch self {
            case .badURL(let f):
                return "\(f): the download address is not valid. "
                    + "Use Check for model updates, then try the download again."
            case .http(let f, let code):
                switch code {
                case 404:
                    return "\(f): server returned HTTP 404 (file not found). "
                        + "Use Check for model updates, then try the download again."
                case 408, 429, 500...599:
                    return "\(f): server returned HTTP \(code). The server may be busy or have a "
                        + "problem. Try the download again in a moment."
                default:
                    return "\(f): server returned HTTP \(code). "
                        + "Try the download again or check the network."
                }
            case .sizeMismatch(let f, let got, let want):
                return "\(f): got \(got) bytes, expected \(want) — the new download was discarded. "
                    + "Download it again."
            case .incompleteDownload(let f, let got, let want):
                return "\(f): got \(got) bytes, expected \(want) — the download stopped early. "
                    + "The partial file is kept, so the next try resumes. Try the download again."
            case .checksumMismatch(let f):
                return "\(f): SHA-256 check failed — the new download is damaged and was removed. "
                    + "Download it again."
            case .transport(let m):
                return m
            }
        }
    }

    // MARK: - Single file

    /// Download (or resume) one catalog entry into the configured roots.
    /// Returns the final on-disk URL. `skipExisting` avoids re-fetching a file
    /// that already has the right byte size and SHA-256 checksum.
    ///
    /// The transfer is written to `<destination>.part` and checked there.
    /// The existing destination — damaged or not — stays in place until the
    /// checked temporary file replaces it atomically. Any error leaves the
    /// destination unchanged.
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
        if fm.fileExists(atPath: dest.path) {
            // Keep whatever is at the final path until a checked replacement
            // is ready. This covers damaged files and forced re-downloads.
            AppLog.line("model: keeping existing \(entry.remotePath) until the new download passes its checks")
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
        // A finished `.part` that already passes its checks only needs to be
        // moved into place (for example, if an earlier move failed).
        if entry.size > 0, resumeFrom == entry.size {
            if isComplete(entry, at: part) {
                try replaceDestination(dest, with: part, entry: entry)
                onProgress(entry.size, entry.size)
                AppLog.line("model: installed checked \(entry.remotePath) → \(dest.path) (\(entry.size) bytes)")
                return dest
            }
            AppLog.line("model: removing bad partial \(part.lastPathComponent) for \(entry.name)")
            try? fm.removeItem(at: part)
            resumeFrom = 0
        }

        var request = URLRequest(url: url)
        request.setValue("Deep-Live-Cam-macOS", forHTTPHeaderField: "User-Agent")
        if resumeFrom > 0 {
            request.setValue("bytes=\(resumeFrom)-", forHTTPHeaderField: "Range")
        }

        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await session.bytes(for: request)
        } catch {
            throw Self.mappedError(error, file: entry.name)
        }
        try Task.checkCancellation()
        guard let http = response as? HTTPURLResponse else {
            throw DownloadError.transport(
                "\(entry.name): no HTTP response. Check your network, then try the download again.")
        }
        // Server ignored the Range header → restart from zero.
        if resumeFrom > 0, http.statusCode == 200 {
            try? fm.removeItem(at: part)
            resumeFrom = 0
        }
        // The server cannot continue from our partial file. Clear it so the
        // next click starts clean instead of getting the same HTTP 416 again.
        if http.statusCode == 416, resumeFrom > 0 {
            try? fm.removeItem(at: part)
            throw DownloadError.transport(
                "\(entry.name): the partial download could not be resumed, so it was cleared. "
                + "Try the download again to start it fresh.")
        }
        guard http.statusCode == 200 || http.statusCode == 206 else {
            throw DownloadError.http(entry.name, http.statusCode)
        }
        // A 206 response must start at the byte we asked for. Otherwise the
        // new bytes would be appended at the wrong offset. SHA-256 catches
        // bad content for most files, but some entries have no checksum and
        // rely on byte size only.
        if http.statusCode == 206 {
            let start = Self.contentRangeStart(http.value(forHTTPHeaderField: "Content-Range"))
            guard start == resumeFrom else {
                try? fm.removeItem(at: part)
                throw DownloadError.transport(
                    "\(entry.name): the server sent an unexpected byte range, so the partial "
                    + "download was cleared. Try the download again.")
            }
        }

        let remaining = http.expectedContentLength > 0 ? http.expectedContentLength : 0
        let total = entry.size > 0 ? entry.size : (resumeFrom + remaining)
        if !fm.fileExists(atPath: part.path) {
            fm.createFile(atPath: part.path, contents: nil)
        }
        var received = resumeFrom
        do {
            let handle = try FileHandle(forWritingTo: part)
            defer { try? handle.close() }
            try handle.seekToEnd()

            var buffer = [UInt8]()
            buffer.reserveCapacity(1 << 20)
            onProgress(received, total)
            do {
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
            } catch {
                // Keep whatever was already written to `.part`: the next try
                // resumes from there.
                throw Self.mappedError(error, file: entry.name)
            }
            if !buffer.isEmpty {
                try handle.write(contentsOf: Data(buffer))
                received += Int64(buffer.count)
                onProgress(received, total)
            }
            try handle.synchronize()
        }

        if entry.size > 0, received != entry.size {
            if received < entry.size {
                // The server closed the transfer early. Keep the bytes in
                // `.part` so the next try resumes instead of starting over.
                throw DownloadError.incompleteDownload(entry.name, received, entry.size)
            }
            // More bytes than expected can never become a valid file.
            try? fm.removeItem(at: part)
            throw DownloadError.sizeMismatch(entry.name, received, entry.size)
        }
        // Verify the bytes actually match the SHA-256 checksum HuggingFace
        // stores, not just the byte count. A bad temporary file is deleted so
        // the next attempt starts clean; the final destination is untouched.
        if let expected = entry.sha256, !expected.isEmpty {
            guard let actual = ModelIntegrity.sha256(of: part) else {
                try? fm.removeItem(at: part)
                throw DownloadError.transport(
                    "\(entry.name): couldn't read the new download to check its SHA-256 — "
                    + "it was removed. Try the download again.")
            }
            guard actual.lowercased() == expected.lowercased() else {
                try? fm.removeItem(at: part)
                AppLog.line("model: SHA-256 mismatch for \(entry.name): got \(actual), expected \(expected) — removed")
                throw DownloadError.checksumMismatch(entry.name)
            }
            AppLog.line("model: SHA-256 ok \(entry.name)")
        }
        // Both checks passed: replace the final file in one atomic step.
        try replaceDestination(dest, with: part, entry: entry)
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

    /// True when the file is present, byte-exact, and (when the catalog has
    /// one) its SHA-256 matches the checksum HuggingFace stores.
    public func isComplete(_ entry: CatalogEntry, at url: URL) -> Bool {
        let bytes = InstalledModels.fileBytes(url)
        guard bytes > 0 else { return false }
        if entry.size > 0, bytes != entry.size { return false }
        if let expected = entry.sha256, !expected.isEmpty {
            return ModelIntegrity.sha256(of: url)?.lowercased() == expected.lowercased()
        }
        return true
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

    // MARK: - Atomic replacement

    /// Move the checked temporary file onto the final path in one atomic
    /// rename. `rename(2)` replaces an existing file in one step, so the
    /// destination is never deleted before the replacement is ready. If the
    /// rename fails, the old file stays and the checked `.part` stays for a
    /// later attempt.
    private func replaceDestination(_ dest: URL, with part: URL,
                                    entry: CatalogEntry) throws {
        let result: Int32 = part.withUnsafeFileSystemRepresentation { source in
            guard let source else { return -1 }
            return dest.withUnsafeFileSystemRepresentation { target in
                guard let target else { return -1 }
                return rename(source, target)
            }
        }
        guard result == 0 else {
            let code = errno
            let reason = String(cString: strerror(code))
            AppLog.line("model: could not replace \(dest.path): \(reason)")
            throw DownloadError.transport(
                "\(entry.name): could not move the checked file into place (\(reason)). "
                + "The file on disk was not changed. Try the download again.")
        }
    }

    /// First byte number in a `Content-Range: bytes start-end/total` header,
    /// or nil when the header is missing or not in that form.
    static func contentRangeStart(_ header: String?) -> Int64? {
        guard let header else { return nil }
        let trimmed = header.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.lowercased().hasPrefix("bytes ") else { return nil }
        let range = trimmed.dropFirst("bytes ".count)
        guard let start = range.split(separator: "-", maxSplits: 1).first else { return nil }
        return Int64(String(start))
    }

    // MARK: - Error guidance

    /// Convert a URL loading error into a clear sentence with steps for
    /// network, firewall and DNS blocks. Task cancellation stays a
    /// `CancellationError` so the UI and CLI report "Download cancelled."
    static func mappedError(_ error: Error, file: String) -> Error {
        if error is CancellationError { return error }
        if Task.isCancelled { return CancellationError() }
        let urlError: URLError?
        if let error = error as? URLError {
            urlError = error
        } else {
            let nsError = error as NSError
            if nsError.domain == NSURLErrorDomain {
                urlError = URLError(URLError.Code(rawValue: nsError.code),
                                    userInfo: nsError.userInfo)
            } else {
                urlError = nil
            }
        }
        guard let urlError else { return error }
        if urlError.code == .cancelled { return CancellationError() }
        return DownloadError.transport(networkGuidance(for: urlError, file: file))
    }

    /// Plain-language guidance for a failed connection. The wording says
    /// "try the download again" because a missing file shows a Download button
    /// and a damaged file shows a Download again button.
    static func networkGuidance(for error: URLError, file: String) -> String {
        switch error.code {
        case .notConnectedToInternet:
            return "\(file): this Mac is not connected to the internet. Connect it, "
                + "then try the download again."
        case .cannotFindHost, .dnsLookupFailed:
            return "\(file): the download server name could not be found (DNS lookup failed). "
                + "Check your internet connection. If a firewall such as LuLu is on, "
                + "allow Deep Live Cam to connect. Then try the download again."
        case .timedOut:
            return "\(file): the download timed out. Check your internet connection. "
                + "A firewall such as LuLu can block the app or wait for you to allow it. "
                + "Allow Deep Live Cam, then try the download again."
        case .cannotConnectToHost:
            return "\(file): could not connect to the download server. A firewall such as LuLu "
                + "may be blocking Deep Live Cam, or the server may be down. Allow the app "
                + "or try again later. Then try the download again."
        case .networkConnectionLost:
            return "\(file): the network connection was lost. Check your internet connection. "
                + "The partial file is kept, so the next try resumes. Then try the download again."
        case .secureConnectionFailed, .serverCertificateHasBadDate,
             .serverCertificateUntrusted, .serverCertificateHasUnknownRoot,
             .serverCertificateNotYetValid, .clientCertificateRejected,
             .clientCertificateRequired:
            return "\(file): could not make a secure connection to the download server. "
                + "Check the Mac's date and time and your internet connection. "
                + "If a firewall or VPN is on, allow Deep Live Cam. Then try the download again."
        case .badURL, .unsupportedURL:
            return "\(file): the download address is not valid. "
                + "Use Check for model updates, then try the download again."
        default:
            return "\(file): download failed. \(error.localizedDescription) "
                + "Check your internet connection, then try the download again."
        }
    }
}
