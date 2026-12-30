import AppKit
import CoreGraphics
import Foundation

/// Helpers for batch image swapping: folder scanning, queue merging, and
/// per-file processing.
///
/// Batch jobs run the same `SwapEngine` pipeline as single image jobs (swap,
/// enhancer, forehead mask, and whole-image upscaler) and save each result
/// beside its target with the shared `OutputNaming` rule. Every saved file
/// therefore gets the model tags and the `_2`, `_3`, … counter when a name is
/// already taken, just like a single image save.
public enum BatchImages {
    /// Image file extensions the batch accepts: still photos and GIFs.
    /// GIFs go through `GIFProcessor` (frame by frame), the same as single
    /// image jobs.
    public static let supportedExtensions: Set<String> = [
        "png", "jpg", "jpeg", "bmp", "heic", "gif",
    ]

    /// Supported image files directly inside `folder`, sorted like Finder
    /// (natural order by file name). Hidden files, subfolders, other file
    /// types, and earlier swap results are skipped. The scan is not recursive,
    /// so images inside subfolders stay out of the batch.
    ///
    /// A file whose name contains `_swapped_` (ignoring case) is treated as an
    /// earlier app result, for example `photo_swapped_cscs_256.png`. Skipping
    /// those names lets a user add the same folder again without re-swapping
    /// the previous outputs. Files chosen by hand with *Add images…* are not
    /// filtered here.
    public static func imageFiles(in folder: URL) -> [URL] {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]) else { return [] }
        return items.filter { url in
            guard supportedExtensions.contains(url.pathExtension.lowercased()) else {
                return false
            }
            // Earlier app outputs are named `<target>_swapped_<model>...`.
            // Skip them so adding the folder again only adds real targets.
            guard !OutputNaming.isSavedResultName(url.lastPathComponent) else {
                return false
            }
            // Folders named like images (for example `album.png/`) are not
            // targets; only regular files go into the batch.
            let regular = try? url.resourceValues(forKeys: [.isRegularFileKey])
                .isRegularFile
            return regular == true
        }.sorted {
            $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent)
                == .orderedAscending
        }
    }

    /// Add `urls` to an existing batch queue. Files already queued (same
    /// standardised path) are skipped, the existing order is kept, and only
    /// files with a supported image extension are added.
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
