import Foundation

/// Checks the live HuggingFace repository for model files the bundled catalog
/// does not know about yet, or files whose size or SHA-256 checksum changed
/// upstream.
///
/// The bundled `ModelCatalog` is generated at release time (see
/// `Scripts/generate_model_catalog.py`). This helper lets the Model Manager
/// show newly published models without shipping a new app build, and lets the
/// user download them with the same resumable downloader.
public struct RemoteModelFile: Sendable, Hashable {
    public let path: String
    public let size: Int64
    /// SHA-256 from the HuggingFace tree API when the file is stored as LFS.
    public let sha256: String?
    public let entry: CatalogEntry?

    /// File name shown in the UI.
    public var name: String { (path as NSString).lastPathComponent }
}

/// Result of one update check against the HuggingFace repository.
public struct CatalogUpdateReport: Sendable {
    /// Files present upstream but absent from the bundled catalog (`.onnx`
    /// files get a synthesized entry so they can be downloaded directly).
    public let newFiles: [RemoteModelFile]
    /// Catalog entries whose upstream byte size differs from the pinned size.
    public let sizeChanges: [String]
    /// Catalog entries whose upstream SHA-256 differs from the pinned checksum
    /// (the file was replaced upstream, even if its size stayed the same).
    public let checksumChanges: [String]
    /// Number of files the server reported.
    public let remoteCount: Int
    /// When non-nil the check failed and the report is empty.
    public let error: String?

    public var hasUpdates: Bool {
        !newFiles.isEmpty || !sizeChanges.isEmpty || !checksumChanges.isEmpty
    }
}

public enum ModelCatalogUpdates {
    /// HuggingFace tree API for the full recursive file list of the model repo.
    static let treeURLString =
        "https://huggingface.co/api/models/\(ModelCatalog.repoID)/tree/main?recursive=true"

    private struct RemoteLFS: Decodable {
        let oid: String?
        let size: Int64?
    }

    private struct RemoteItem: Decodable {
        let type: String?
        let path: String
        let size: Int64?
        let lfs: RemoteLFS?
    }

    /// Accept only a real SHA-256 hex digest (HuggingFace stores it in
    /// `lfs.oid`). Small non-LFS files only have a git blob SHA-1, so they get
    /// nil instead of a wrong checksum.
    private static func normalizedSHA(_ raw: String?) -> String? {
        guard let raw = raw?.lowercased(), raw.count == 64,
              raw.allSatisfy({ $0.isHexDigit }) else { return nil }
        return raw
    }

    /// Fetch the current file list and compare it to `ModelCatalog.all`.
    /// Network failures are reported in `CatalogUpdateReport.error` rather
    /// than thrown, so the UI can show a message inline.
    @available(macOS 15, *)
    public static func check() async -> CatalogUpdateReport {
        var request = URLRequest(url: URL(string: treeURLString)!)
        request.setValue("Deep-Live-Cam-macOS", forHTTPHeaderField: "User-Agent")
        request.timeoutInterval = 20
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                let code = (response as? HTTPURLResponse)?.statusCode ?? -1
                return CatalogUpdateReport(newFiles: [], sizeChanges: [], checksumChanges: [],
                                           remoteCount: 0,
                                           error: "Model repository returned HTTP \(code).")
            }
            let items = try JSONDecoder().decode([RemoteItem].self, from: data)
                .filter { ($0.type ?? "file") == "file" }
            let known = Dictionary(uniqueKeysWithValues: ModelCatalog.all.map { ($0.remotePath, $0) })
            var newFiles: [RemoteModelFile] = []
            var sizeChanges: [String] = []
            var checksumChanges: [String] = []
            for item in items {
                let remoteSHA = normalizedSHA(item.lfs?.oid)
                if let entry = known[item.path] {
                    if let remoteSize = item.size, entry.size > 0, remoteSize != entry.size {
                        sizeChanges.append("\(entry.name) (catalog \(entry.size) B, upstream \(remoteSize) B)")
                    }
                    if let remoteSHA, let pinned = entry.sha256?.lowercased(),
                       !pinned.isEmpty, remoteSHA != pinned {
                        checksumChanges.append("\(entry.name) (SHA-256 changed upstream)")
                    }
                } else {
                    newFiles.append(RemoteModelFile(path: item.path, size: item.size ?? 0,
                                                    sha256: remoteSHA,
                                                    entry: synthesizeEntry(path: item.path,
                                                                           size: item.size ?? 0,
                                                                           sha256: remoteSHA)))
                }
            }
            newFiles.sort { $0.path < $1.path }
            AppLog.line("catalog update check: \(items.count) remote files, "
                + "\(newFiles.count) new, \(sizeChanges.count) size changes, "
                + "\(checksumChanges.count) checksum changes")
            return CatalogUpdateReport(newFiles: newFiles, sizeChanges: sizeChanges,
                                       checksumChanges: checksumChanges,
                                       remoteCount: items.count, error: nil)
        } catch {
            return CatalogUpdateReport(newFiles: [], sizeChanges: [], checksumChanges: [],
                                       remoteCount: 0,
                                       error: "Couldn't check for model updates: \(error.localizedDescription)")
        }
    }

    /// Build a downloadable catalog entry for a newly discovered `.onnx` file.
    /// Category and runnability are inferred from the name, mirroring the
    /// classification rules in `Scripts/generate_model_catalog.py`. Non-ONNX
    /// files are reported but not downloadable from the app.
    public static func synthesizeEntry(path: String, size: Int64,
                                       sha256: String? = nil) -> CatalogEntry? {
        let name = (path as NSString).lastPathComponent
        guard name.lowercased().hasSuffix(".onnx") else { return nil }
        let lower = name.lowercased()
        let category: ModelCategory
        let support: ModelSupport
        // CSCS companion files live with face analysis; only cscs_256 is a
        // swapper listed in the swapper picker.
        if lower.contains("cscs_id_adapter") || lower.contains("cscs_arcface") {
            category = .analysis
            support = .supported
        } else if lower.contains("inswapper") || lower.contains("reswapper")
            || lower.contains("hyperswap") || lower.contains("simswap")
            || lower.contains("cscs") || lower.contains("instyleswapper")
            || lower.contains("faceswap") {
            category = .swap
            support = .supported
        } else if lower.contains("gpen") || lower.contains("gfpgan") {
            category = .enhancer
            support = .supported
        } else if lower.contains("esrgan") || lower.contains("ultrasharp") {
            category = .upscaler
            support = .supported
        } else if lower.contains("xseg") || lower.contains("modnet") {
            category = .matting
            support = .supported
        } else if lower.contains("w600k") || lower.contains("det_10g")
                    || lower.contains("2d106") || lower.contains("1k3d68")
                    || lower.contains("genderage") || lower.contains("arcface") {
            category = .analysis
            support = .downloadOnly
        } else {
            category = .utility
            support = .downloadOnly
        }
        let isInsight = category == .analysis && !path.contains("/")
        return CatalogEntry(
            name: name,
            remotePath: path,
            size: size,
            category: category,
            destination: isInsight ? .insightface : .models,
            support: support,
            format: "onnx",
            summary: "New upstream file found by the model update check.",
            sha256: sha256)
    }
}
