import AppKit
import CoreGraphics
import Foundation

/// Helpers for batch media swapping: folder scanning, queue merging, and
/// per-file processing.
///
/// Batch jobs run the same pipelines as single-file jobs:
/// - still photos: swap → enhancer → optional upscaler, saved as PNG beside
///   the target;
/// - GIFs: `GIFProcessor` swaps every frame, saved as GIF beside the target;
/// - videos (MP4, MOV, M4V): `VideoProcessor` swaps every frame and keeps
///   audio/frame rate per the batch settings, saved as MP4 beside the target.
///
/// Every saved file gets the shared `OutputNaming` model tags and the `_2`,
/// `_3`, … counter when a name is already taken, just like single-file saves.
public enum BatchImages {
    /// Still-image and animated-GIF extensions the batch accepts.
    public static let imageExtensions: Set<String> = [
        "png", "jpg", "jpeg", "bmp", "heic", "gif",
    ]

    /// Video extensions the batch accepts. AVFoundation reads these formats;
    /// output is always MP4 (H.264 or HEVC per the video settings).
    public static let videoExtensions: Set<String> = ["mp4", "mov", "m4v"]

    /// Every file extension the batch accepts: photos, GIFs and videos.
    public static let supportedExtensions = imageExtensions.union(videoExtensions)

    /// True when `url` is a video file the batch processes with AVFoundation.
    public static func isVideo(_ url: URL) -> Bool {
        videoExtensions.contains(url.pathExtension.lowercased())
    }

    private static func isCandidate(_ url: URL) -> Bool {
        guard supportedExtensions.contains(url.pathExtension.lowercased()) else {
            return false
        }
        // Earlier app outputs are named `<target>_swapped_<model>...`. Skip
        // them so adding the folder again only adds real targets.
        return !OutputNaming.isSavedResultName(url.lastPathComponent)
    }

    /// Supported photos, GIFs and videos in `folder`, sorted like Finder
    /// (natural order by name). Hidden files and other file types are skipped.
    ///
    /// When `includeSubfolders` is true, the scan also walks every subfolder
    /// (hidden folders and packages are skipped, symlinks are not followed so
    /// a link cannot cause a loop) and sorts by each file's relative path.
    /// Earlier swap results are skipped at every level so a folder can be
    /// added again after a run. Files chosen by hand with *Add files…* are
    /// not filtered here.
    public static func targetFiles(in folder: URL, includeSubfolders: Bool = false) -> [URL] {
        includeSubfolders ? recursiveTargetFiles(in: folder) : directTargetFiles(in: folder)
    }

    /// Files directly inside `folder`, without descending into subfolders.
    private static func directTargetFiles(in folder: URL) -> [URL] {
        let fm = FileManager.default
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey]
        guard let items = try? fm.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]) else { return [] }
        return items.filter { url in
            guard isCandidate(url) else { return false }
            // Folders named like images (for example `album.png/`) and
            // symlinks are not targets; only regular files go into the batch.
            let values = try? url.resourceValues(forKeys: keys)
            return values?.isRegularFile == true && values?.isSymbolicLink != true
        }.sorted {
            $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent)
                == .orderedAscending
        }
    }

    /// Files inside `folder` and all of its subfolders. Symlinks are skipped so
    /// the walk always ends; hidden entries and package contents are skipped.
    private static func recursiveTargetFiles(in folder: URL) -> [URL] {
        let fm = FileManager.default
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey]
        guard let enumerator = fm.enumerator(
            at: folder, includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles, .skipsPackageDescendants]) else { return [] }
        let rootPath = folder.standardizedFileURL.path
        var found: [(url: URL, relativePath: String)] = []
        for case let url as URL in enumerator {
            guard let values = try? url.resourceValues(forKeys: keys),
                  values.isSymbolicLink != true,
                  values.isRegularFile == true,
                  isCandidate(url) else { continue }
            let path = url.standardizedFileURL.path
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            let relative = path.hasPrefix(prefix)
                ? String(path.dropFirst(prefix.count))
                : url.lastPathComponent
            found.append((url, relative))
        }
        return found.sorted {
            $0.relativePath.localizedStandardCompare($1.relativePath) == .orderedAscending
        }.map(\.url)
    }

    /// Add `urls` to an existing batch queue. Files already queued (same
    /// standardised path) are skipped, the existing order is kept, and only
    /// files with a supported photo, GIF or video extension are added.
    public static func merge(existing: [URL], adding urls: [URL]) -> [URL] {
        var result = existing
        var seen = Set(existing.map { $0.standardizedFileURL.path })
        for url in urls {
            guard supportedExtensions.contains(url.pathExtension.lowercased()) else {
                continue
            }
            let key = url.standardizedFileURL.path
            guard seen.insert(key).inserted else { continue }
            result.append(url)
        }
        return result
    }
}

/// Runs a batch target through the shared swap pipeline and saves it beside
/// the target. The app calls this once per queued file, with one engine and
/// one source embedding for the whole batch.
@available(macOS 15, *)
public enum BatchImageProcessor {
    /// Errors from a batch target that cannot be processed.
    public enum BatchError: LocalizedError {
        /// The file could not be decoded as an image.
        case unreadable(String)
        public var errorDescription: String? {
            switch self {
            case .unreadable(let name):
                return "Couldn't read \(name)."
            }
        }
    }

    /// Swap one batch target and save the result beside the target with the
    /// shared model-tagged name and save counter (`OutputNaming`).
    ///
    /// - Videos (MP4, MOV, M4V) run through `VideoProcessor` with the batch's
    ///   video settings (`keepAudio`, `keepFPS`, `useHEVC`, bitrate, face
    ///   pick) and reserve an `.mp4` name chosen by `engine.outputModelNames()`.
    ///   The upscaler is not applied to videos, same as single video jobs.
    /// - GIF targets run through `GIFProcessor` (every frame) and reserve a
    ///   `.gif` name chosen by `engine.outputModelNames()`.
    /// - Still photos run swap → enhancer → optional tiled upscaler, the same
    ///   pipeline as a single image job, then reserve a `.png` name. The
    ///   upscaler is added to the name only when it produced the saved pixels.
    ///
    /// `onProgress` gets a 0…1 fraction for this target and a short status
    /// line. Cancellation removes the reserved placeholder or partial result
    /// and throws `CancellationError`.
    public static func process(
        target: URL, engine: SwapEngine, sourceEmbedding: [Float],
        settings: SwapSettings,
        onProgress: @escaping @Sendable (Double, String) -> Void
    ) async throws -> URL {
        if BatchImages.isVideo(target) {
            onProgress(0.05, "Loading video…")
            let outURL = try reserveOutput(for: target, ext: "mp4",
                                           models: engine.outputModelNames())
            let processor = VideoProcessor()
            do {
                // Tie Swift task cancellation (the batch Cancel button) to the
                // video processor's own flag, so a long video stops promptly
                // and the reserved output is removed below.
                let out = try await withTaskCancellationHandler {
                    try await processor.process(
                        input: target, output: outURL,
                        sourceEmbedding: sourceEmbedding, engine: engine,
                        settings: settings
                    ) { fraction in
                        onProgress(0.1 + fraction * 0.85,
                                   "Swapping video frames… \(Int(fraction * 100))%")
                    }
                } onCancel: {
                    processor.cancel()
                }
                guard !Task.isCancelled else {
                    try? FileManager.default.removeItem(at: outURL)
                    throw CancellationError()
                }
                return out
            } catch {
                try? FileManager.default.removeItem(at: outURL)
                throw error
            }
        }
        if GIFProcessor.isGIF(target) {
            onProgress(0.05, "Loading GIF…")
            let outURL = try reserveOutput(for: target, ext: "gif",
                                           models: engine.outputModelNames())
            do {
                let out = try GIFProcessor.process(
                    targetURL: target, outputURL: outURL,
                    sourceEmbedding: sourceEmbedding, engine: engine,
                    facePick: settings.facePick
                ) { fraction in
                    onProgress(0.1 + fraction * 0.85,
                               "Swapping GIF frames… \(Int(fraction * 100))%")
                }
                guard !Task.isCancelled else {
                    try? FileManager.default.removeItem(at: outURL)
                    throw CancellationError()
                }
                return out
            } catch {
                try? FileManager.default.removeItem(at: outURL)
                throw error
            }
        }
        // Bake EXIF orientation on the main actor so batch pixels match the
        // single-image path (NSImage drawing is AppKit / main-thread work).
        let targetCG: CGImage? = await MainActor.run {
            guard let image = NSImage(contentsOf: target) else { return nil }
            return bakedCGImage(from: image)
        }
        guard let targetCG else {
            throw BatchError.unreadable(target.lastPathComponent)
        }
        onProgress(0.05, "Swapping face…")
        var output = try engine.process(targetCG, sourceEmbedding: sourceEmbedding,
                                        facePick: settings.facePick)
        // Optional whole-image upscale, same tiled path as a single image.
        var appliedUpscaler: String?
        if let upscaler = settings.upscalerModel, !upscaler.isEmpty {
            onProgress(0.35, "Upscaling image…")
            let upscaled = try engine.upscale(output) { fraction in
                onProgress(0.35 + fraction * 0.5,
                           "Upscaling image… \(Int(fraction * 100))%")
            }
            if let upscaled {
                output = upscaled
                appliedUpscaler = upscaler
            } else {
                AppLog.line("batch job: upscaler \(upscaler) returned no image "
                    + "(kept un-upscaled) for \(target.lastPathComponent)")
            }
        }
        try Task.checkCancellation()
        // The upscaler goes in the name only when it produced the pixels.
        let models = engine.outputModelNames(upscalerApplied: appliedUpscaler)
        let outURL = try reserveOutput(for: target, ext: "png", models: models)
        do {
            // Re-check after reserving so a late cancel removes the empty
            // placeholder instead of leaving a 0-byte file behind.
            try Task.checkCancellation()
            onProgress(0.9, "Writing \(outURL.lastPathComponent)…")
            try writePNG(output, to: outURL)
        } catch {
            try? FileManager.default.removeItem(at: outURL)
            throw error
        }
        guard !Task.isCancelled else {
            try? FileManager.default.removeItem(at: outURL)
            throw CancellationError()
        }
        return outURL
    }

    /// Reserve the first free, model-tagged output name beside the target.
    private static func reserveOutput(for target: URL, ext: String,
                                      models: [String?]) throws -> URL {
        let base = OutputNaming.outputBaseName(targetName: target.lastPathComponent,
                                               models: models)
        return try OutputNaming.reserveUniqueURL(in: target.deletingLastPathComponent(),
                                                 baseName: base, fileExtension: ext)
    }
}
