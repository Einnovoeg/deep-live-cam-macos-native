import Foundation

/// Resolves *where* models live and *where* new ones are written.
///
/// Two roots matter to the pipeline:
/// - the **models root** — swap/enhancer/upscaler `.onnx` files (the Python
///   app's `models/` folder);
/// - the **InsightFace root** — the `buffalo_l` pack (`w600k_r50.onnx`,
///   `det_10g.onnx`, …), normally `~/.insightface/models/buffalo_l/`.
///
/// Either can be pointed at a different folder — for example an external
/// drive — and the choice is remembered across launches. When nothing custom
/// is set the store auto-discovers an existing checkout so a Python install
/// keeps working untouched.
public enum ModelStore {
    static let modelsRootKey = "DeepLiveCam.modelsRoot"
    static let insightfaceRootKey = "DeepLiveCam.insightfaceRoot"

    private static var defaults: UserDefaults { .standard }

    // MARK: - Custom roots (persisted)

    /// User-selected models folder, or nil to use auto-discovery.
    public static var customModelsRoot: URL? {
        get { storedURL(modelsRootKey) }
        set { store(newValue, modelsRootKey) }
    }

    /// User-selected InsightFace folder, or nil to use the default.
    public static var customInsightfaceRoot: URL? {
        get { storedURL(insightfaceRootKey) }
        set { store(newValue, insightfaceRootKey) }
    }

    public static var isUsingCustomLocation: Bool {
        customModelsRoot != nil || customInsightfaceRoot != nil
    }

    // MARK: - Resolved roots

    /// The models folder downloads target and the engine reads from.
    /// Order: user override → discovered checkout → app-support default.
    public static func modelsRoot() -> URL {
        if let custom = customModelsRoot { return custom }
        if let found = discoveredModelsRoot() { return found }
        return defaultAppSupportModelsRoot()
    }

    public static func insightfaceRoot() -> URL {
        if let custom = customInsightfaceRoot { return custom }
        if let found = discoveredInsightfaceRoot() { return found }
        return standardInsightfaceRoot()
    }

    /// `~/Library/Application Support/DeepLiveCam/models`, created on demand.
    public static func defaultAppSupportModelsRoot() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support", isDirectory: true)
        let url = base
            .appendingPathComponent("DeepLiveCam", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// `~/.insightface/models/buffalo_l` — the InsightFace convention the
    /// Python app shares.
    public static func standardInsightfaceRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".insightface/models/buffalo_l", isDirectory: true)
    }

    // MARK: - Auto-discovery

    /// Folders that could hold the repo's `models/`, in priority order.
    static func discoveryParents() -> [URL] {
        var parents: [URL] = []
        let fm = FileManager.default

        if let env = ProcessInfo.processInfo.environment["DLC_MODELS_DIR"], !env.isEmpty {
            parents.append(URL(fileURLWithPath: env, isDirectory: true))
        }
        // .app bundle: <root>/Deep Live Cam.app → parent is <root>.
        parents.append(Bundle.main.bundleURL.deletingLastPathComponent())
        // Dev binary: <root>/.build/<config>/DeepLiveCamNative → walk up for Package.swift.
        if let exe = Bundle.main.executableURL {
            var dir = exe.deletingLastPathComponent()
            for _ in 0..<5 {
                if fm.fileExists(atPath: dir.appendingPathComponent("Package.swift").path) {
                    parents.append(dir)
                    break
                }
                dir = dir.deletingLastPathComponent()
            }
        }
        // Build-time source location (works for a local build).
        var src = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<5 {
            if fm.fileExists(atPath: src.appendingPathComponent("Package.swift").path) {
                parents.append(src)
                break
            }
            src = src.deletingLastPathComponent()
        }
        // Sandbox/CI fallbacks.
        let home = fm.homeDirectoryForCurrentUser
        parents.append(home.appendingPathComponent("Deep-Live-Cam", isDirectory: true))
        parents.append(home.appendingPathComponent("Deep-Live-Cam-macos-native", isDirectory: true))

        var unique: [URL] = []
        for p in parents where !unique.contains(p) { unique.append(p) }
        return unique
    }

    /// A `models/` folder that already holds at least one usable model.
    public static func discoveredModelsRoot() -> URL? {
        let fm = FileManager.default
        var best: URL?
        for parent in discoveryParents() {
            let candidates = [
                parent.appendingPathComponent("models", isDirectory: true),
                parent.deletingLastPathComponent().appendingPathComponent("models", isDirectory: true),
                parent.deletingLastPathComponent()
                    .appendingPathComponent("Deep-Live-Cam/models", isDirectory: true),
                parent.appendingPathComponent("Deep-Live-Cam/models", isDirectory: true),
            ]
            for dir in candidates {
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
                    continue
                }
                // Prefer a folder that actually contains swap weights.
                if hasSwapModel(in: dir) { return dir }
                if best == nil, containsONNX(in: dir) { best = dir }
            }
        }
        return best
    }

    /// The InsightFace pack, when it exists.
    public static func discoveredInsightfaceRoot() -> URL? {
        let standard = standardInsightfaceRoot()
        return FileManager.default.fileExists(atPath: standard.path) ? standard : nil
    }

    public static func hasSwapModel(in modelsRoot: URL) -> Bool {
        let fm = FileManager.default
        return ["inswapper_128_coreml.onnx", "inswapper_128.onnx"]
            .contains { fm.fileExists(atPath: modelsRoot.appendingPathComponent($0).path) }
    }

    /// Whether a folder holds any of the files the catalog knows about.
    public static func containsONNX(in dir: URL) -> Bool {
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else {
            return false
        }
        return items.contains { $0.hasSuffix(".onnx") }
    }

    // MARK: - Alternate-location convenience

    /// Point everything at one drive/folder: `<root>/models` and
    /// `<root>/insightface/buffalo_l`. Creates both, then persists them.
    @discardableResult
    public static func adoptSharedRoot(_ root: URL) -> Bool {
        let models = root.appendingPathComponent("models", isDirectory: true)
        let insight = root
            .appendingPathComponent("insightface", isDirectory: true)
            .appendingPathComponent("buffalo_l", isDirectory: true)
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: models, withIntermediateDirectories: true)
            try fm.createDirectory(at: insight, withIntermediateDirectories: true)
        } catch {
            return false
        }
        customModelsRoot = models
        customInsightfaceRoot = insight
        return true
    }

    // MARK: - Housekeeping

    public static func resetToDefaults() {
        defaults.removeObject(forKey: modelsRootKey)
        defaults.removeObject(forKey: insightfaceRootKey)
    }

    /// How much disk everything under `url` occupies, and how many regular
    /// files were counted. Recurses into the repo's subfolders
    /// (`liveportrait/`, `ghost2/`, …) and follows nothing, so a symlinked
    /// model is counted once at its real location instead of twice.
    ///
    /// Sizes are logical (`fileSize`), matching the catalog's byte-exact
    /// figures, so the two can be compared directly; `du`-style allocated
    /// size is only a fallback.
    ///
    /// Hidden files are skipped by default — a model folder usually has a
    /// `.DS_Store` in it, which is not part of "the models". Set
    /// `includingHidden` when the true `du` figure is wanted.
    public static func directoryUsage(at url: URL,
                                     includingHidden: Bool = false) -> (bytes: Int64, files: Int) {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return (0, 0) }
        guard isDir.boolValue else { return (fileBytes(at: url), 1) }

        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey, .fileAllocatedSizeKey]
        var options: FileManager.DirectoryEnumerationOptions = [.skipsPackageDescendants]
        if !includingHidden { options.insert(.skipsHiddenFiles) }
        guard let walker = fm.enumerator(at: url, includingPropertiesForKeys: keys,
                                         options: options, errorHandler: nil) else {
            return (0, 0)
        }
        var bytes: Int64 = 0
        var files = 0
        for case let item as URL in walker {
            guard let values = try? item.resourceValues(forKeys: Set(keys)),
                  values.isRegularFile == true else { continue }
            // Allocated size matches what Finder/`du` report; logical size is
            // the fallback on filesystems that don't fill it in.
            bytes += Int64(values.fileSize ?? values.fileAllocatedSize ?? 0)
            files += 1
        }
        return (bytes, files)
    }

    /// Size of a single file, or 0 when it cannot be read.
    public static func fileBytes(at url: URL) -> Int64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber else { return 0 }
        return size.int64Value
    }

    /// Free space on the volume holding `url` (nil when unavailable).
    public static func freeSpace(at url: URL) -> Int64? {
        let probe = existingAncestor(of: url) ?? url
        let values = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    public static func isWritable(_ url: URL) -> Bool {
        let dir = existingAncestor(of: url) ?? url
        return FileManager.default.isWritableFile(atPath: dir.path)
    }

    /// Nearest existing ancestor, so a not-yet-created destination still
    /// resolves to a real volume.
    static func existingAncestor(of url: URL) -> URL? {
        let fm = FileManager.default
        var dir = url
        for _ in 0..<24 {
            if fm.fileExists(atPath: dir.path) { return dir }
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path { return nil }
            dir = parent
        }
        return nil
    }

    // MARK: - Storage helpers

    private static func storedURL(_ key: String) -> URL? {
        guard let path = defaults.string(forKey: key), !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private static func store(_ url: URL?, _ key: String) {
        if let url {
            defaults.set(url.path, forKey: key)
        } else {
            defaults.removeObject(forKey: key)
        }
    }
}
