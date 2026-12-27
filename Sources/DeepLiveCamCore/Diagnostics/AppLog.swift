import Foundation

/// File diagnostics the developer can read after a user repro:
/// `~/Library/Logs/DeepLiveCam/debug.log` (truncated past 1 MB).
public enum AppLog {
    private static let url: URL = {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/DeepLiveCam", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("debug.log")
    }()

    public static var logPath: String { url.path }

    public static func line(_ message: String) {
        let stamp = ISO8601DateFormatter().string(from: Date())
        guard let data = "[\(stamp)] \(message)\n".data(using: .utf8) else { return }
        let path = url.path
        if let attrs = try? FileManager.default.attributesOfItem(atPath: path),
           (attrs[.size] as? Int ?? 0) > 1_000_000 {
            try? data.write(to: url, options: .atomic)
            return
        }
        if FileManager.default.fileExists(atPath: path),
           let handle = try? FileHandle(forWritingTo: url) {
            defer { try? handle.close() }
            try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        } else {
            try? data.write(to: url, options: .atomic)
        }
    }
}
