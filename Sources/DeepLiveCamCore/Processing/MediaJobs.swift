import AVFoundation
import CoreGraphics
import CoreImage
import DeepLiveCamCore
import Foundation
import ImageIO
import UniformTypeIdentifiers

// MARK: - Image job (cf. core.start image-to-image branch)

@available(macOS 15, *)
public func processImageJob(targetURL: URL, outputURL: URL,
                            sourceEmbedding: [Float], engine: SwapEngine) throws {
    guard let src = CGImageSourceCreateWithURL(targetURL as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw SwapEngineError.missing("target image")
    }
    try processImageJob(targetImage: cg, outputURL: outputURL,
                        sourceEmbedding: sourceEmbedding, engine: engine)
}

/// Image job from already-oriented pixels (EXIF baked by the caller).
@available(macOS 15, *)
public func processImageJob(targetImage cg: CGImage, outputURL: URL,
                            sourceEmbedding: [Float], engine: SwapEngine) throws {
    let out = try engine.process(cg, sourceEmbedding: sourceEmbedding)
    try writePNG(out, to: outputURL)
}

/// Write a CGImage to `url` as PNG.
@available(macOS 15, *)
public func writePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw SwapEngine.SwapError.inference("Couldn't create output file.")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw SwapEngine.SwapError.inference("Couldn't write output image.")
    }
}

/// Decode the first display-oriented video frame for the target preview.
/// Applies the track's preferred transform (like `VideoProcessor`), so face
/// boxes drawn on this frame line up with the frames the engine swaps.
/// Returns nil when the file has no readable video frame.
@available(macOS 15, *)
public func videoFirstFrame(of url: URL) async -> CGImage? {
    let asset = AVURLAsset(url: url)
    let generator = AVAssetImageGenerator(asset: asset)
    generator.appliesPreferredTrackTransform = true
    // Ask for the frame at zero, with a small forward tolerance for files
    // whose first sample starts a little after zero.
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = CMTime(seconds: 0.5, preferredTimescale: 600)
    if let first = try? await generator.image(at: .zero) {
        return first.image
    }
    // Offset or edited tracks can start later than zero. The track's first
    // non-empty segment gives the first sample's presentation time (a lead-in
    // empty edit keeps timeRange at zero, so it is not enough).
    if let track = try? await asset.loadTracks(withMediaType: .video).first,
       let segments = try? await track.load(.segments),
       let firstSample = segments.first(where: { !$0.isEmpty })?.timeMapping.target.start,
       firstSample > .zero {
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        if let first = try? await generator.image(at: firstSample) {
            return first.image
        }
    }
    // Last resort: let AVFoundation pick the nearest available frame to zero.
    generator.requestedTimeToleranceBefore = .positiveInfinity
    generator.requestedTimeToleranceAfter = .positiveInfinity
    return (try? await generator.image(at: .zero))?.image
}

// MARK: - Video job (cf. core.start image-to-video branch, AVFoundation pipes)

/// Decodes with `AVAssetReader`, swaps every frame with `SwapEngine`, encodes
/// with `AVAssetWriter` (H.264/HEVC), then muxes the original audio back when
/// `keepAudio` is set — the native equivalent of the ffmpeg pipe pipeline.
@available(macOS 15, *)
public final class VideoProcessor: @unchecked Sendable {
    private let lock = NSLock()
    private var _cancelled = false
    public init() {}
    public var isCancelled: Bool { lock.withLock { _cancelled } }
    public func cancel() { lock.withLock { _cancelled = true } }

    private let ciContext = CIContext(options: [.cacheIntermediates: false])

    /// Decode `input`, swap every frame, and write the finished video to
    /// `output`. The caller chooses a free, model-tagged path (the app
    /// reserves it with `OutputNaming`). All intermediates are hidden temp
    /// files in the same folder; the finished file is renamed onto `output`
    /// atomically, so an error or cancel never replaces an earlier file.
    public func process(input: URL, output: URL,
                        sourceEmbedding: [Float], engine: SwapEngine,
                        settings: SwapSettings,
                        onProgress: @Sendable @escaping (Double) -> Void) async throws -> URL {
        let fm = FileManager.default
        // Temporary silent video in the same folder as the final output so the
        // last move (or mux) is quick; the UUID keeps it away from user files.
        let silentURL = output.deletingLastPathComponent()
            .appendingPathComponent(".dlc-silent-\(UUID().uuidString).mp4")
        defer { try? fm.removeItem(at: silentURL) }
        let asset = AVAsset(url: input)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw SwapEngine.SwapError.inference("No video track found.")
        }
        let natural = try await track.load(.naturalSize)
        let transform = try await track.load(.preferredTransform)
        let oriented = natural.applying(transform)
        let width = Int(abs(oriented.width)), height = Int(abs(oriented.height))
        let fps: Float
        if settings.keepFPS {
            fps = try await track.load(.nominalFrameRate)
        } else {
            fps = 30
        }
        let duration = try await asset.load(.duration)
        let total = max(1, Int(duration.seconds * Double(fps == 0 ? 30 : fps)))
        AppLog.line("video: \(width)x\(height) transform identity=\(transform.isIdentity)")

        let reader = try AVAssetReader(asset: asset)
        let readerOutput = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        readerOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(readerOutput) else {
            throw SwapEngine.SwapError.inference("Couldn't set up video decoding.")
        }
        reader.add(readerOutput)

        let writer = try AVAssetWriter(outputURL: silentURL, fileType: .mp4)
        let codec: AVVideoCodecType = settings.useHEVC ? .hevc : .h264
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: codec,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: Int(settings.videoBitrateMbps * 1_000_000),
                AVVideoExpectedSourceFrameRateKey: Int(fps == 0 ? 30 : fps),
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel as String,
            ],
        ]
        let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        writerInput.expectsMediaDataInRealTime = false
        // Frames are pre-oriented below, so the writer needs no transform.
        writerInput.transform = .identity
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: writerInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ])
        guard writer.canAdd(writerInput) else {
            throw SwapEngine.SwapError.inference("Couldn't set up video encoding.")
        }
        writer.add(writerInput)

        guard reader.startReading() else {
            throw SwapEngine.SwapError.inference("Couldn't start reading video.")
        }
        guard writer.startWriting() else {
            throw SwapEngine.SwapError.inference("Couldn't start writing video.")
        }
        writer.startSession(atSourceTime: .zero)

        // Resolve the pick once and build one identity tracker for the whole
        // video. The clicked poster point chooses the person on the first
        // picked frame; later frames follow that person's identity embedding
        // so the swap stays on them when people move or cross. Nil keeps the
        // normal largest/every-face path when the user did not pick a face.
        // The engine helper also catches a pick stored in engine.settings and
        // chooses the threshold for the engine's identity embedding (CSCS
        // needs a higher cut-off than standard ArcFace).
        let pick = engine.effectiveFacePick(settings.facePick)
        let faceTracker = engine.makeFaceTracker(facePick: pick)

        var frames = 0
        var failed: (any Error)?
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
            var resumed = false
            let finish: (Result<Void, any Error>) -> Void = { result in
                guard !resumed else { return }
                resumed = true
                switch result {
                case .success: cont.resume()
                case .failure(let e): cont.resume(throwing: e)
                }
            }
            writerInput.requestMediaDataWhenReady(on: DispatchQueue(label: "dlc.encode")) {
                while writerInput.isReadyForMoreMediaData {
                    if self.isCancelled { break }
                    guard let sample = readerOutput.copyNextSampleBuffer() else { break }
                guard let srcBuffer = CMSampleBufferGetImageBuffer(sample) else { continue }
                let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                // Apply the track's preferred transform so detection/swap run
                // on display-oriented pixels (phone video is often stored
                // rotated with metadata, which the reader does NOT apply).
                var ciImage = CIImage(cvPixelBuffer: srcBuffer)
                if !transform.isIdentity {
                    ciImage = ciImage.transformed(by: transform)
                    let e = ciImage.extent
                    ciImage = ciImage.transformed(
                        by: CGAffineTransform(translationX: -e.origin.x, y: -e.origin.y))
                }
                    guard let cg = self.ciContext.createCGImage(ciImage, from: ciImage.extent) else { continue }
                    let swapped: CGImage
                    do {
                        swapped = try engine.process(cg, sourceEmbedding: sourceEmbedding,
                                                     facePick: pick,
                                                     faceTracker: faceTracker)
                    } catch {
                        failed = error
                        break
                    }
                    var dstBuffer: CVPixelBuffer?
                    guard let pool = adaptor.pixelBufferPool,
                          CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstBuffer) == kCVReturnSuccess,
                          let dst = dstBuffer else { continue }
                    self.ciContext.render(CIImage(cgImage: swapped), to: dst)
                    adaptor.append(dst, withPresentationTime: pts)
                    frames += 1
                    if frames % 5 == 0 {
                        onProgress(min(0.99, Double(frames) / Double(total)))
                    }
                }
                if self.isCancelled {
                    finish(.failure(CancellationError()))
                } else if let failed {
                    finish(.failure(failed))
                } else {
                    finish(.success(()))
                }
            }
        }
        if isCancelled {
            reader.cancelReading()
            writer.cancelWriting()
            throw CancellationError()
        }
        writerInput.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else {
            throw SwapEngine.SwapError.inference("Encoding failed: \(writer.error?.localizedDescription ?? "?")")
        }
        onProgress(1.0)

        // Put the original audio back when asked and when the input has audio.
        // On mux success the final file is at `output`; otherwise fall back to
        // the silent video by renaming it onto the reserved path.
        if settings.keepAudio,
           !(try await asset.loadTracks(withMediaType: .audio)).isEmpty,
           (try? await muxAudio(original: input, silentVideo: silentURL,
                                output: output)) == true {
            return output
        }
        try OutputNaming.replaceItem(at: output, with: silentURL)
        return output
    }

    /// Merge original audio with the swapped silent video at `output`
    /// (cf. restore_audio). Exports to a hidden temp file, then renames it onto
    /// the reserved path. Returns false (or throws) when export cannot run or
    /// fails, so the caller can keep the silent video instead.
    private func muxAudio(original: URL, silentVideo: URL, output: URL) async throws -> Bool {
        let fm = FileManager.default
        // AVAssetExportSession needs a path that does not exist yet.
        let muxURL = output.deletingLastPathComponent()
            .appendingPathComponent(".dlc-mux-\(UUID().uuidString).mp4")
        defer { try? fm.removeItem(at: muxURL) }
        let composition = AVMutableComposition()
        let videoAsset = AVAsset(url: silentVideo)
        let audioAsset = AVAsset(url: original)
        guard let vTrack = try await videoAsset.loadTracks(withMediaType: .video).first,
              let aTrack = try await audioAsset.loadTracks(withMediaType: .audio).first,
              let vComp = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
              let aComp = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            return false // caller falls back to the silent video
        }
        let vRange = try await videoAsset.load(.duration)
        try vComp.insertTimeRange(CMTimeRange(start: .zero, duration: vRange), of: vTrack, at: .zero)
        let aRange = try await audioAsset.load(.duration)
        let use = CMTimeMinimum(vRange, aRange)
        try aComp.insertTimeRange(CMTimeRange(start: .zero, duration: use), of: aTrack, at: .zero)
        guard let session = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality) else {
            return false
        }
        session.outputURL = muxURL
        session.outputFileType = .mp4
        await session.export()
        guard session.status == .completed else { return false }
        try OutputNaming.replaceItem(at: output, with: muxURL)
        return true
    }
}

private extension NSLock {
    func withLock<T>(_ body: () -> T) -> T {
        lock(); defer { unlock() }; return body()
    }
}
