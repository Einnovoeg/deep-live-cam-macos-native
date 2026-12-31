import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Animated GIF support for the image pipeline.
///
/// Decodes every frame with ImageIO, runs each through `SwapEngine` (the same
/// swap + enhancer + forehead + opacity path used for still images) and writes
/// a new animated GIF to the caller's output URL. The app picks that URL with
/// `OutputNaming` so the name has the models used and never overwrites a file.
/// Frame delays and the infinite loop flag are preserved. A still GIF (one
/// frame) is written back as a single-frame GIF.
@available(macOS 15, *)

public enum GIFProcessor {
    public enum GIFError: LocalizedError {
        case unreadable
        case noFrames
        case writeFailed

        public var errorDescription: String? {
            switch self {
            case .unreadable: return "Couldn't read that GIF."
            case .noFrames: return "The GIF has no frames."
            case .writeFailed: return "Couldn't write the output GIF."
            }
        }
    }

    /// One decoded GIF frame plus its display duration in seconds.
    public struct Frame: @unchecked Sendable {
        public let image: CGImage
        public let delay: Double
        public init(image: CGImage, delay: Double) {
            self.image = image
            self.delay = delay
        }
    }

    /// True when the URL is a GIF file (by extension or type identifier).
    public static func isGIF(_ url: URL) -> Bool {
        if url.pathExtension.lowercased() == "gif" { return true }
        let type = UTType(filenameExtension: url.pathExtension)
        return type == .gif
    }

    /// Decode every frame of a GIF with its delay. Returns an empty array when
    /// the file is not a readable image source.
    public static func decode(url: URL) throws -> [Frame] {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            throw GIFError.unreadable
        }
        let count = CGImageSourceGetCount(source)
        guard count > 0 else { throw GIFError.noFrames }
        var frames: [Frame] = []
        frames.reserveCapacity(count)
        for i in 0..<count {
            guard let image = CGImageSourceCreateImageAtIndex(source, i, nil) else { continue }
            // GIF delays are stored in the GIF dictionary; unclamped is the
            // authored value, clamped is what browsers actually show. Prefer
            // unclamped, fall back to clamped, then a sane 100 ms default.
            var delay = 0.1
            if let props = CGImageSourceCopyPropertiesAtIndex(source, i, nil) as? [CFString: Any],
               let gif = props[kCGImagePropertyGIFDictionary] as? [CFString: Any] {
                if let unclamped = gif[kCGImagePropertyGIFUnclampedDelayTime] as? Double, unclamped > 0 {
                    delay = unclamped
                } else if let clamped = gif[kCGImagePropertyGIFDelayTime] as? Double, clamped > 0 {
                    delay = clamped
                }
            }
            frames.append(Frame(image: image, delay: max(0.02, delay)))
        }
        guard !frames.isEmpty else { throw GIFError.noFrames }
        return frames
    }

    /// Swap every frame of `targetURL` and write the animated GIF to
    /// `outputURL`. `onProgress` gets 0…1. Returns the written file URL.
    /// The caller owns the name and must choose a path that is safe to write
    /// (the app uses `OutputNaming` for a unique, model-tagged name).
    ///
    /// When a face is picked (through `facePick` or `engine.settings`), one
    /// `PickedFaceTracker` is created for the animation. The first frame uses
    /// the clicked point to lock onto the person; later frames follow that
    /// person's identity embedding, so the swap stays on the same face when
    /// people move or cross between frames.
    public static func process(targetURL: URL, outputURL: URL,
                               sourceEmbedding: [Float],
                               engine: SwapEngine,
                               facePick: FacePick? = nil,
                               onProgress: @Sendable @escaping (Double) -> Void = { _ in }) throws -> URL {
        let frames = try decode(url: targetURL)
        var swapped: [Frame] = []
        swapped.reserveCapacity(frames.count)
        // Resolve the pick once and build one tracker for the whole
        // animation; nil keeps the normal automatic/largest-face path when
        // the user did not pick a face. Using the engine helper also catches
        // a pick stored in engine.settings, and it chooses the threshold that
        // fits the engine's identity embedding (CSCS needs a higher cut-off
        // than standard ArcFace).
        let pick = engine.effectiveFacePick(facePick)
        let tracker = engine.makeFaceTracker(facePick: pick)
        for (i, frame) in frames.enumerated() {
            try Task.checkCancellation()
            let out = try engine.process(frame.image, sourceEmbedding: sourceEmbedding,
                                         facePick: pick, faceTracker: tracker)
            swapped.append(Frame(image: out, delay: frame.delay))
            onProgress(Double(i + 1) / Double(frames.count))
        }
        try encode(frames: swapped, to: outputURL)
        return outputURL
    }

    /// Encode frames as an animated GIF (infinite loop, per-frame delays).
    ///
    /// Writes to a hidden temp file in the destination folder, then swaps it
    /// onto `url` with an atomic rename. The app reserves `url` first with
    /// `OutputNaming`, so this only replaces its own empty placeholder and a
    /// failure never removes an earlier file. The CLI passes an explicit path
    /// and keeps the usual replace-on-save behaviour.
    public static func encode(frames: [Frame], to url: URL) throws {
        guard !frames.isEmpty else { throw GIFError.noFrames }
        let fm = FileManager.default
        let tempURL = url.deletingLastPathComponent()
            .appendingPathComponent(".dlc-gif-\(UUID().uuidString).gif")
        defer { try? fm.removeItem(at: tempURL) }
        guard let dest = CGImageDestinationCreateWithURL(
            tempURL as CFURL, UTType.gif.identifier as CFString, frames.count, nil) else {
            throw GIFError.writeFailed
        }
        let fileProps: [CFString: Any] = [
            kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFLoopCount: 0],
        ]
        CGImageDestinationSetProperties(dest, fileProps as CFDictionary)
        for frame in frames {
            let frameProps: [CFString: Any] = [
                kCGImagePropertyGIFDictionary: [
                    kCGImagePropertyGIFDelayTime: frame.delay,
                    kCGImagePropertyGIFUnclampedDelayTime: frame.delay,
                ],
            ]
            CGImageDestinationAddImage(dest, frame.image, frameProps as CFDictionary)
        }
        guard CGImageDestinationFinalize(dest) else { throw GIFError.writeFailed }
        // Replace the reserved placeholder (app) or explicit CLI path only
        // after the complete GIF exists on disk.
        try OutputNaming.replaceItem(at: url, with: tempURL)
    }
}
