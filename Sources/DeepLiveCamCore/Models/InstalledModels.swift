import Foundation

/// Resolves the vision models and reports which catalog files are present.
///
/// Locations come from `ModelStore`, so a user-chosen folder (e.g. an
/// external drive) takes precedence and an existing Python checkout is found
/// automatically. Use `Inventory` for the full per-file picture.
public enum InstalledModels {
    /// Models root the engine reads from.
    /// Always resolvable; if it holds no swap model the engine says so.
    public static func modelsDir() -> URL? {
        ModelStore.modelsRoot()
    }

    public static func insightfaceDir() -> URL {
        ModelStore.insightfaceRoot()
    }

    // MARK: - Inventory

    public struct ModelStatus: Sendable, Identifiable {
        public let entry: CatalogEntry
        public let url: URL
        public let installed: Bool
        public let bytes: Int64
        /// Result of comparing the file to the catalog SHA-256. `status()`
        /// does not hash files synchronously, so this starts as `.unchecked`;
        /// the Model Manager and `--verify` fill it in.
        public var checksum: ChecksumState = .unchecked
        public var id: String { entry.id }
        /// Installed but not the size the catalog expects (partial/corrupt).
        public var sizeMismatch: Bool {
            installed && entry.size > 0 && bytes != entry.size
        }
        /// Installed and known to be bad (wrong byte size or SHA-256 mismatch).
        public var damaged: Bool {
            installed && (sizeMismatch || checksum.isBad)
        }
    }

    /// Bytes on disk for a file, or 0 when absent.
    public static func fileBytes(_ url: URL) -> Int64 {
        ModelStore.fileBytes(at: url)
    }

    /// Per-catalog-entry status against the current roots.
    public static func status() -> [ModelStatus] {
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        return ModelCatalog.all.map { entry in
            let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                            insightfaceRoot: insightRoot)
            let bytes = fileBytes(url)
            return ModelStatus(entry: entry, url: url, installed: bytes > 0, bytes: bytes)
        }
    }

    public static func installedEntries() -> [CatalogEntry] {
        status().filter(\.installed).map(\.entry)
    }

    /// Catalog entries that are missing, optionally limited to the files the
    /// app can run itself.
    public static func missing(runnableOnly: Bool = false) -> [CatalogEntry] {
        status()
            .filter { !$0.installed && (!runnableOnly || $0.entry.isRunnable) }
            .map(\.entry)
    }

    /// The minimum set for a swap; the app offers to fetch these first.
    public static func missingRequired() -> [CatalogEntry] {
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        return ModelCatalog.requiredModels.filter { entry in
            let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                            insightfaceRoot: insightRoot)
            return fileBytes(url) <= 0
        }
    }

    // MARK: - Swapper companion files

    /// File name of the CSCS ArcFace identity model (a CSCS companion).
    public static let cscsArcfaceName = "cscs_arcface_model.onnx"
    /// File name of the CSCS identity adapter (a CSCS companion).
    public static let cscsAdapterName = "cscs_id_adapter.onnx"

    /// File names of the extra files a swapper needs next to it in the models
    /// folder. The CSCS 256px swapper needs its own ArcFace identity model and
    /// identity adapter, which `SwapEngine` loads automatically. Other
    /// swappers return an empty list.
    ///
    /// This is the one list shared by the engine, the startup check and the
    /// Model Manager, so they cannot drift apart.
    public static func companionNames(for swapperName: String) -> [String] {
        guard swapperName.lowercased().contains("cscs") else { return [] }
        return [cscsArcfaceName, cscsAdapterName]
    }

    /// Catalog entries for the extra files a swapper needs next to it. The
    /// CSCS 256px swapper needs its own ArcFace identity model and identity
    /// adapter (both are run automatically when cscs_256 is selected). Other
    /// swappers return an empty list.
    public static func companionEntries(for swapperName: String) -> [CatalogEntry] {
        companionNames(for: swapperName).compactMap { ModelCatalog.entry(named: $0) }
    }

    /// Companion files for `swapperName` that are not installed yet.
    public static func missingCompanions(for swapperName: String) -> [CatalogEntry] {
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        return companionEntries(for: swapperName).filter { entry in
            let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                            insightfaceRoot: insightRoot)
            return fileBytes(url) <= 0
        }
    }

    // MARK: - Storage

    /// How much disk the models actually occupy, per root, plus what is free
    /// on the volume the models folder lives on. This is measured on disk
    /// (recursing into `liveportrait/`, `ghost2/`, …) rather than taken from
    /// the catalog, so files the catalog does not know about — or extra
    /// copies a user dropped in by hand — are counted too.
    public struct Storage: Sendable {
        public let modelsRoot: URL
        public let insightfaceRoot: URL
        public let modelsBytes: Int64
        public let modelsFiles: Int
        public let insightfaceBytes: Int64
        public let insightfaceFiles: Int
        /// Bytes the catalog accounts for that are present on disk (sum of the
        /// exact catalog sizes). This is not a checksum result.
        public let catalogInstalledBytes: Int64
        public let freeBytes: Int64?
        public let isCustomModelsRoot: Bool
        public let isCustomInsightfaceRoot: Bool

        /// Everything both roots hold.
        public var totalBytes: Int64 { modelsBytes + insightfaceBytes }
        public var totalFiles: Int { modelsFiles + insightfaceFiles }

        /// "2.2 GB · 2.5 GB total · 38 GB free"
        public var sizeText: String {
            var parts: [String] = [
                "Models \(ModelCatalog.sizeText(modelsBytes)) (\(modelsFiles) files)",
                "InsightFace \(ModelCatalog.sizeText(insightfaceBytes)) (\(insightfaceFiles) files)",
                "Total \(ModelCatalog.sizeText(totalBytes))",
            ]
            if let freeBytes { parts.append("\(ModelCatalog.sizeText(freeBytes)) free") }
            return parts.joined(separator: " · ")
        }

        /// Where each root came from, for the UI.
        public var modelsOrigin: String { isCustomModelsRoot ? "Custom" : "Default" }
        public var insightfaceOrigin: String { isCustomInsightfaceRoot ? "Custom" : "Default" }
    }

    /// On-disk usage of both model roots (measured, not estimated).
    public static func storage() -> Storage {
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        let models = ModelStore.directoryUsage(at: modelsRoot)
        let insight = ModelStore.directoryUsage(at: insightRoot)
        let catalogInstalled = status().filter(\.installed).reduce(Int64(0)) { $0 + $1.entry.size }
        return Storage(modelsRoot: modelsRoot,
                       insightfaceRoot: insightRoot,
                       modelsBytes: models.bytes, modelsFiles: models.files,
                       insightfaceBytes: insight.bytes, insightfaceFiles: insight.files,
                       catalogInstalledBytes: catalogInstalled,
                       freeBytes: ModelStore.freeSpace(at: modelsRoot),
                       isCustomModelsRoot: ModelStore.customModelsRoot != nil,
                       isCustomInsightfaceRoot: ModelStore.customInsightfaceRoot != nil)
    }

    /// Catalog bytes present for one category (what that part of the list
    /// already costs on disk).
    public static func installedBytes(in category: ModelCategory) -> Int64 {
        status()
            .filter { $0.installed && $0.entry.category == category }
            .reduce(Int64(0)) { $0 + $1.entry.size }
    }

    // MARK: - Summary

    /// One-line status for the UI, mirroring the Python startup log style.
    public static func summary() -> String {
        let fm = FileManager.default
        let modelsRoot = ModelStore.modelsRoot()
        let swap = ModelStore.hasSwapModel(in: modelsRoot)
        let arc = fm.fileExists(atPath: insightfaceDir().appendingPathComponent("w600k_r50.onnx").path)
        let installed = status().filter(\.installed).count
        return "swap model " + (swap ? "found" : "missing")
            + " · ArcFace " + (arc ? "found" : "missing")
            + " · \(installed)/\(ModelCatalog.all.count) catalog files present"
            + " · runs on ANE via ONNX Runtime"
    }

    /// Where models are being read from, for display.
    public static func locationSummary() -> String {
        if ModelStore.customModelsRoot != nil { return "Custom: \(ModelStore.modelsRoot().path)" }
        if let found = ModelStore.discoveredModelsRoot() { return "Found: \(found.path)" }
        return "Default: \(ModelStore.modelsRoot().path)"
    }
}
