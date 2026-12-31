import CoreGraphics
import DeepLiveCamCore
import Foundation

/// Still-frame swap — native analogue of `face_swapper.swap_face` +
/// `_fast_paste_back` + `apply_post_processing`, driven by Vision landmarks
/// (`FaceAligner`) and ONNX Runtime sessions (same 1.28.0 + CoreML EP options
/// as the Python app, via `OrtSession`).
///
/// Conventions (verified empirically against the installed weights):
/// - inswapper in/out: RGB float32 in [0,1].
/// - ArcFace / enhancer in/out: RGB float32 in [-1,1], CHW order.
@available(macOS 15, *)
public final class SwapEngine: @unchecked Sendable {
    public enum Backend: String, Sendable {
        case ane = "ANE"
        case cpu = "CPU"
    }

    enum SwapError: LocalizedError {
        case noFace, noLandmarks, modelMissing(String), inference(String)
        case incompatibleModel(String)
        var errorDescription: String? {
            switch self {
            case .noFace: return "No face detected."
            case .noLandmarks: return "No landmarks for detected face."
            case .modelMissing(let m): return "\(m) is missing — download it from the Model Manager."
            case .inference(let m): return m
            case .incompatibleModel(let m):
                return "That swap model isn't compatible: \(m)"
            }
        }
    }

    public struct RGB: Sendable {
        public var pixels: [UInt8] // R,G,B interleaved, top-left origin
        public var width: Int
        public var height: Int
        public init(pixels: [UInt8], width: Int, height: Int) {
            self.pixels = pixels
            self.width = width
            self.height = height
        }
    }

    private let swap: OrtSession
    public let swapBackend: Backend
    /// File name of the swapper in use (for display / logs).
    public let swapModelName: String
    /// Aligned-crop side the swapper expects, read from its signature.
    public let swapSize: Int
    /// Side of the swapper's output (some models, e.g. enhancers, upscale).
    private let swapOutputSize: Int
    private let swapOutputCount: Int
    private let swapImageInput: String
    private let swapEmbeddingInput: String
    private let swapEmbeddingDim: Int
    private let swapOutputName: String
    /// InsightFace embedding map (`graph.initializer[-1]`), needed to turn an
    /// ArcFace embedding into the latent the swapper was trained on. Nil for
    /// models that take a raw embedding.
    private let embeddingMap: OnnxWeights.Matrix?
    /// CSCS family (cscs_256.onnx): uses FFHQ alignment, [-1,1] tensor values,
    /// its own ArcFace model and an identity adapter instead of the shared
    /// InsightFace ArcFace/emap path.
    private let isCSCS: Bool
    /// HyperSwap family (FaceFusion Labs): 256px swapper that expects the raw
    /// normalised ArcFace embedding (no emap) and [-1,1] image values, like CSCS.
    private let isHyperSwap: Bool
    /// CSCS and HyperSwap both take/return [-1,1] image tensors.
    private var usesSignedIO: Bool { isCSCS || isHyperSwap }
    private let arcface: OrtSession?
    private let cscsArcface: OrtSession?
    private let cscsAdapter: OrtSession?
    public let arcBackend: Backend
    private var enhancerSessions: [String: OrtSession] = [:]
    /// Upscalers run on the CPU EP (tiled): dynamic-shape CoreML compilation
    /// is what made the app freeze when an upscaler was selected.
    private var upscalerSessions: [String: (session: OrtSession, info: IOInfo)] = [:]
    /// Optional segmentation mask session (XSeg or MODNet), nil when off.
    private let segmenter: FaceSegmenter?
    public let settings: SwapSettings
    private let modelsDir: URL
    private let insightDir: URL
    private let detector = FaceDetectionService()
    private var retinaService: RetinaFaceService?
    private var retinaTried = false

    /// Candidate swapper files: the user's pick first, then the inswapper
    /// family (the CoreML-optimized copy is produced locally when present).
    static func swapCandidates(preferred: String?) -> [String] {
        var list: [String] = []
        if let preferred, !preferred.isEmpty { list.append(preferred) }
        list.append(contentsOf: ["inswapper_128_coreml.onnx", "inswapper_128.onnx",
                                 "inswapper_128_fp16.onnx"])
        var seen = Set<String>()
        return list.filter { seen.insert($0).inserted }
    }

    /// Open a session, preferring the CoreML EP order given. Falls back to the
    /// other provider when session creation fails.
    static func openSession(path: String, preferCoreML: Bool) throws -> (OrtSession, Backend) {
        var last: Error?
        for coreml in (preferCoreML ? [true, false] : [false, true]) {
            do {
                return (try OrtSession(modelPath: path, useCoreML: coreml),
                        coreml ? .ane : .cpu)
            } catch {
                last = error
            }
        }
        throw last ?? SwapError.inference("Couldn't open \(path)")
    }

    /// Build sessions for the selected weights, reading each model's signature
    /// so alternative swappers (reswapper, hyperswap, InStyleSwapper, …) work.
    /// Throws when a weight file is absent or doesn't fit the swapper contract.
    public init(modelsDir: URL, insightDir: URL, settings: SwapSettings) throws {
        self.settings = settings
        self.modelsDir = modelsDir
        self.insightDir = insightDir
        let fm = FileManager.default

        guard let swapPath = Self.swapCandidates(preferred: settings.swapModel)
            .map({ modelsDir.appendingPathComponent($0) })
            .first(where: { fm.fileExists(atPath: $0.path) }) else {
            throw SwapError.modelMissing(settings.swapModel ?? "inswapper_128.onnx")
        }
        swapModelName = swapPath.lastPathComponent
        let lowerName = swapPath.lastPathComponent.lowercased()
        let cscs = lowerName.contains("cscs")
        let hyper = lowerName.contains("hyperswap")
        isCSCS = cscs
        isHyperSwap = hyper
        let preferCoreML = swapPath.lastPathComponent.contains("coreml")
        let swapPair = try Self.openSession(path: swapPath.path, preferCoreML: preferCoreML)
        swap = swapPair.0
        swapBackend = swapPair.1

        let info = try swap.ioInfo()
        guard let imageInput = info.imageInput,
              let size = imageInput.spatialSize,
              let embedding = info.embeddingInput,
              let output = info.primaryOutput else {
            throw SwapError.incompatibleModel("\(swapPath.lastPathComponent): \(info.summary)")
        }
        swapImageInput = imageInput.name
        swapEmbeddingInput = embedding.name
        swapEmbeddingDim = Int(embedding.lastDimension)
        swapOutputName = output.name
        swapSize = size
        let outSize = output.spatialSize ?? size
        swapOutputSize = outSize
        swapOutputCount = output.shape.allSatisfy { $0 > 0 }
            ? Int(output.elementCount) : 3 * outSize * outSize

        // CSCS does not use InsightFace's embedding map; its identity
        // embedding is the sum of its own ArcFace output and the adapter.
        // HyperSwap consumes the raw normalised ArcFace embedding directly
        // (FaceFusion `embedding_norm`), so its 512x512 initializer must not
        // be applied as an emap either.
        embeddingMap = (cscs || hyper) ? nil : OnnxWeights.embeddingMap(at: swapPath)

        if cscs {
            // CSCS needs its two companion files next to the swapper: its own
            // ArcFace identity model and the identity adapter. The name list
            // is shared with the startup check and the Model Manager.
            for file in InstalledModels.companionNames(for: swapModelName)
                where !fm.fileExists(atPath: modelsDir.appendingPathComponent(file).path) {
                throw SwapError.modelMissing(file)
            }
            let arcPair = try Self.openSession(
                path: modelsDir.appendingPathComponent(InstalledModels.cscsArcfaceName).path,
                preferCoreML: true)
            let adapterPair = try Self.openSession(
                path: modelsDir.appendingPathComponent(InstalledModels.cscsAdapterName).path,
                preferCoreML: true)
            cscsArcface = arcPair.0
            cscsAdapter = adapterPair.0
            arcface = nil
            arcBackend = arcPair.1
        } else {
            cscsArcface = nil
            cscsAdapter = nil
            let arcPath = insightDir.appendingPathComponent("w600k_r50.onnx").path
            guard fm.fileExists(atPath: arcPath) else {
                throw SwapError.modelMissing("w600k_r50.onnx")
            }
            let arcPair = try Self.openSession(path: arcPath, preferCoreML: true)
            arcface = arcPair.0
            arcBackend = arcPair.1
        }

        if settings.faceMask != .none {
            segmenter = try FaceSegmenter(modelsDir: modelsDir, kind: settings.faceMask)
        } else {
            segmenter = nil
        }
        AppLog.line("engine init: swap=\(swapModelName) [\(swapBackend.rawValue)] "
            + "size=\(swapSize) \(info.summary) arcface=[\(arcBackend.rawValue)] "
            + "cscs=\(cscs) hyperswap=\(hyper) "
            + "emap=\(embeddingMap.map { "\($0.rows)x\($0.columns)" } ?? "none") "
            + "mask=\(settings.faceMask.rawValue.isEmpty ? "off" : settings.faceMask.rawValue)")
    }

    /// InsightFace `INSwapper.get`: the swapper does **not** consume the raw
    /// ArcFace embedding — it consumes
    ///
    ///     latent = (embedding @ emap) / ||embedding @ emap||
    ///
    /// where `emap` is the 512x512 matrix buried in the ONNX file (see
    /// `OnnxWeights`). Skipping the projection leaves the model mostly
    /// reproducing its own input, so the source identity never lands.
    /// Returns the embedding unchanged when the model has no map.
    public func projectedLatent(_ embedding: [Float]) -> [Float] {
        guard let map = embeddingMap, map.rows == embedding.count else { return embedding }
        return Self.project(embedding, through: map)
    }

    /// `latent = (embedding @ map) / ||embedding @ map||`, i.e.
    /// `out[j] = sum_i embedding[i] * map[i][j]` then L2-normalised, matching
    /// `numpy.dot(embedding, emap)` followed by the norm divide.
    static func project(_ embedding: [Float], through map: OnnxWeights.Matrix) -> [Float] {
        guard map.rows == embedding.count, map.columns > 0 else { return embedding }
        let n = map.columns
        var out = [Float](repeating: 0, count: n)
        map.values.withUnsafeBufferPointer { m in
            for i in 0..<embedding.count {
                let e = embedding[i]
                if e == 0 { continue }
                let row = i * n
                for j in 0..<n { out[j] += e * m[row + j] }
            }
        }
        let norm = sqrt(out.reduce(0) { $0 + $1 * $1 })
        guard norm > 0, norm.isFinite else { return embedding }
        for i in out.indices { out[i] /= norm }
        return out
    }

    /// True when the selected swapper uses InsightFace's embedding map.
    public var usesEmbeddingMap: Bool { embeddingMap != nil }

    /// Cosine similarity threshold `PickedFaceTracker` should use with this
    /// engine's identity embedding.
    ///
    /// The standard ArcFace embedding separates people widely: measured on
    /// real portraits, the same person scored 0.71–0.82 and different people
    /// scored near 0.0, so the user's `similarityThreshold` (0.35 by default)
    /// is a safe cut-off.
    ///
    /// The CSCS identity vector is the sum of its ArcFace and adapter outputs,
    /// which raises the baseline similarity: measured on the same portraits,
    /// different people scored 0.46–0.53 while the same person scored
    /// 0.85–0.89. A 0.35 cut-off let the swap jump to the other person, so CSCS
    /// uses at least 0.65. If the user set a stricter threshold, that wins.
    public var faceTrackingThreshold: Float {
        isCSCS ? max(settings.similarityThreshold, 0.65) : settings.similarityThreshold
    }

    /// The clicked-face pick that applies to a call: the explicit argument
    /// when given, else the pick stored in `settings`. Sequenced jobs must use
    /// this same value for both `makeFaceTracker` and every `process` frame,
    /// so a direct caller that built the engine with a pick still gets
    /// identity tracking instead of position matching.
    public func effectiveFacePick(_ facePick: FacePick? = nil) -> FacePick? {
        facePick ?? settings.facePick
    }

    /// Create one identity tracker for a whole video or GIF sequence when a
    /// face is picked. Returns nil when no face is picked (normal largest-face
    /// or every-face path). Pass the same pick from `effectiveFacePick(_:)`
    /// and this tracker to every frame's `process` call. Each job owns its
    /// tracker, so the warm cached engine keeps no per-job state.
    public func makeFaceTracker(facePick: FacePick? = nil) -> PickedFaceTracker? {
        guard effectiveFacePick(facePick) != nil else { return nil }
        return PickedFaceTracker(similarityThreshold: faceTrackingThreshold)
    }

    public var backendSummary: String {
        "\(swapModelName) (\(swapSize)px, \(swapBackend.rawValue)) · ArcFace: \(arcBackend.rawValue)"
    }

    /// Model file names used by this engine, in pipeline order, for output
    /// file names: the face-swap model, then the enhancer when one is selected,
    /// then the upscaler only when the caller confirms it was applied.
    public func outputModelNames(upscalerApplied: String? = nil) -> [String?] {
        var names: [String?] = [swapModelName, settings.resolvedEnhancerModel]
        if let upscalerApplied, !upscalerApplied.isEmpty {
            names.append(upscalerApplied)
        }
        return names
    }

    /// Upstream 2.2 forehead gradient (`_forehead_gradient`): returns the
    /// fade start and end rows in target-image coordinates, or nil when the
    /// forehead control is at full swap (height >= 1). Rows above `start` keep
    /// the original pixels (hairline/forehead); pixels fade in linearly from
    /// `start` to `end` (just above the eyebrows).
    public static func foreheadGradient(faceTop: CGFloat, browY: CGFloat,
                                        height: Float) -> (start: Int, end: Int)? {
        guard height < 1.0 else { return nil }
        let top = max(0, faceTop)
        guard browY.isFinite, browY > top else { return nil }
        let h = max(0, min(1, height))
        let end = Int(top + (1.0 - CGFloat(h)) * (browY - top))
        let start = max(0, end - (h <= 0 ? 10 : 20))
        return (start, end)
    }

    /// Largest face by area — the prominent face, not merely the leftmost.
    /// (Upstream picks min-x; on group photos that is often a background face
    /// and the output looks untouched.)
    static func prominentFace(in faces: [FaceDetectionService.DetectedFace])
        -> FaceDetectionService.DetectedFace? {
        faces.max(by: {
            $0.boundingBox.width * $0.boundingBox.height <
            $1.boundingBox.width * $1.boundingBox.height
        })
    }

    /// Vision boxes converted to the preview's top-left normalized space, so
    /// a clicked point can be matched against them.
    static func normalizedVisionBoxes(_ faces: [FaceDetectionService.DetectedFace]) -> [CGRect] {
        faces.map { FaceSelection.topLeftRect(fromVision: $0.boundingBox) }
    }

    /// RetinaFace detections (pixel boxes, top-left origin) converted to
    /// top-left normalized space.
    static func normalizedRetinaBoxes(_ dets: [RetinaFaceService.Detection],
                                      imageSize: CGSize) -> [CGRect] {
        guard imageSize.width > 0, imageSize.height > 0 else { return [] }
        return dets.map { d in
            CGRect(x: d.box.minX / imageSize.width,
                   y: d.box.minY / imageSize.height,
                   width: d.box.width / imageSize.width,
                   height: d.box.height / imageSize.height)
        }
    }

    /// Pick the face index for a frame with a click.
    ///
    /// Without a tracker (still image) this is the original nearest-box
    /// match. With a tracker (video or GIF sequence), the first frame uses
    /// the click point and records that face's identity embedding. Every
    /// later frame ignores the click point and chooses the face whose identity
    /// is closest to the recorded person; when nobody matches, nil means no
    /// face is swapped for that frame instead of jumping to another person.
    /// `embedding` returns the identity vector for a detection index, or nil
    /// when that face has no usable landmarks/embedding.
    private func pickedIndex(boxes: [CGRect], at point: FacePick,
                             tracker: PickedFaceTracker?,
                             embedding: (Int) -> [Float]?) -> Int? {
        guard let tracker else {
            return FaceSelection.pick(in: boxes, at: point)
        }
        if tracker.hasReference {
            let vectors = boxes.indices.map { embedding($0) }
            return tracker.match(vectors)?.index
        }
        guard let index = FaceSelection.pick(in: boxes, at: point) else { return nil }
        if let vector = embedding(index), tracker.remember(vector) {
            AppLog.line("face tracker: locked identity to the picked face")
        } else {
            AppLog.line("face tracker: no identity for the picked face; will retry")
        }
        return index
    }

    /// RetinaFace detections (precise detector kps like the Python app),
    /// cached service, nil when the weight file is absent or fails.
    private func retinaDetections(in image: CGImage) -> [RetinaFaceService.Detection]? {
        if !retinaTried {
            retinaTried = true
            retinaService = try? RetinaFaceService(insightDir: insightDir)
        }
        guard let service = retinaService,
              let dets = try? service.detect(in: image),
              !dets.isEmpty else { return nil }
        return dets
    }

    private static func prominentKps(in kpsList: [[CGPoint]]) -> [CGPoint]? {
        // Area proxy: eye distance squared (scale-invariant ordering).
        kpsList.max(by: {
            let a = $0, b = $1
            guard a.count == 5, b.count == 5 else { return false }
            let da = (a[0].x - a[1].x) * (a[0].x - a[1].x) + (a[0].y - a[1].y) * (a[0].y - a[1].y)
            let db = (b[0].x - b[1].x) * (b[0].x - b[1].x) + (b[0].y - b[1].y) * (b[0].y - b[1].y)
            return da < db
        })
    }

    // MARK: - Source embedding (cf. get_one_face + recognition model)

    public func sourceEmbedding(from image: CGImage) throws -> [Float] {
        let rgb = Self.rgbBytes(from: image)
        let kps: [CGPoint]
        let via: String
        if let dets = retinaDetections(in: image),
           let best = Self.prominentKps(in: dets.map(\.kps)) {
            kps = best
            via = "retina(\(dets.count))"
        } else {
            let faces = try detector.detect(in: image)
            guard let face = Self.prominentFace(in: faces),
                  let pts = FaceAligner.fivePoints(
                      for: face,
                      imageSize: CGSize(width: image.width, height: image.height)) else {
                throw SwapError.noFace
            }
            kps = pts
            via = "vision"
        }
        AppLog.line("sourceEmbedding via \(via) (\(image.width)x\(image.height))")
        return try identityEmbedding(fivePoints: kps, rgb: rgb)
    }

    /// Identity embedding for one face's five pixel keypoints.
    ///
    /// This is the same vector `sourceEmbedding(from:)` uses for the source
    /// face, so the source swap and target-face tracking share one identity
    /// path:
    /// - CSCS swappers: L2-normalised outputs of the CSCS ArcFace model and
    ///   identity adapter, added together (the sum is fed to cscs_256; no
    ///   emap). FFHQ 5-point alignment, 112x112 [-1,1] input.
    /// - All other swappers: the L2-normalised InsightFace ArcFace embedding
    ///   (`w600k_r50.onnx`, "input.1" → "683"), 112x112 [-1,1] input.
    ///
    /// `PickedFaceTracker` normalises the vector again before cosine matching,
    /// so both families can use the same tracker logic.
    private func identityEmbedding(fivePoints kps: [CGPoint], rgb: RGB) throws -> [Float] {
        if isCSCS {
            guard let arc = cscsArcface, let adapter = cscsAdapter else {
                throw SwapError.modelMissing(InstalledModels.cscsArcfaceName)
            }
            guard let m = FaceAligner.alignTransform(fivePoints: kps,
                                                     template: .gfpgan, size: 112) else {
                throw SwapError.noLandmarks
            }
            let blob = Self.sampleAligned(rgb: rgb, matrix: m, size: 112).map { $0 / 255 * 2 - 1 }
            let arcRaw = try Self.runCscsIdentity(arc, blob: blob)
            let adapterRaw = try Self.runCscsIdentity(adapter, blob: blob)
            let a = Self.l2Normalized(arcRaw), b = Self.l2Normalized(adapterRaw)
            guard a.count == b.count, !a.isEmpty else {
                throw SwapError.inference("CSCS identity size mismatch.")
            }
            return zip(a, b).map(+)
        }
        guard let arcface else { throw SwapError.modelMissing("w600k_r50.onnx") }
        guard let m = FaceAligner.alignTransform(fivePoints: kps, size: 112) else {
            throw SwapError.noLandmarks
        }
        let blob = Self.sampleAligned(rgb: rgb, matrix: m, size: 112).map { $0 / 255 * 2 - 1 }
        // IO names verified from the installed file: in 'input.1' → out '683'.
        let out = try arcface.run(input0: "input.1", data: blob, shape: [1, 3, 112, 112],
                                  outputName: "683", outputCount: 512)
        let norm = sqrt(out.reduce(0) { $0 + $1 * $1 })
        guard norm > 0 else { throw SwapError.inference("Empty face embedding.") }
        return out.map { $0 / norm } // normed_embedding parity with InsightFace
    }

    /// Run one CSCS identity model (ArcFace or adapter) on a 112x112 [-1,1]
    /// crop. Tensor names come from the model's signature (`input` → `output`).
    private static func runCscsIdentity(_ session: OrtSession, blob: [Float]) throws -> [Float] {
        let info = try session.ioInfo()
        guard let input = info.imageInput, let output = info.primaryOutput else {
            throw SwapError.incompatibleModel("CSCS identity model has no image input/output.")
        }
        return try session.run(input0: input.name, data: blob, shape: [1, 3, 112, 112],
                               outputName: output.name, outputCount: 512)
    }

    private static func l2Normalized(_ v: [Float]) -> [Float] {
        let norm = sqrt(v.reduce(0) { $0 + $1 * $1 })
        guard norm > 0, norm.isFinite else { return v }
        return v.map { $0 / norm }
    }

    // MARK: - Frame swap (cf. process_frame)

    /// Swap the source face onto a target frame. The faces to swap are chosen
    /// in this order:
    /// 1. `facePick` (or `settings.facePick` when `facePick` is nil) — the
    ///    single face at the point clicked in the preview (the containing box,
    ///    else the nearest box center). For still images this matches by
    ///    position. When `faceTracker` is passed (video and GIF frames), the
    ///    first picked frame locks onto that face's identity embedding and
    ///    later frames follow the same person by identity, so the swap does
    ///    not jump when people move or cross. `EngineCache` engines are built
    ///    without a pick, so callers pass the pick here to reuse a warm engine
    ///    when the user clicks another face.
    /// 2. `settings.manyFaces` — every detected face.
    /// 3. Otherwise — the largest detected face.
    public func process(_ image: CGImage, sourceEmbedding: [Float],
                        facePick: FacePick? = nil,
                        faceTracker: PickedFaceTracker? = nil) throws -> CGImage {
        guard sourceEmbedding.count == swapEmbeddingDim else {
            throw SwapError.incompatibleModel(
                "\(swapModelName) wants a \(swapEmbeddingDim)-D embedding, got \(sourceEmbedding.count)")
        }
        let latent = projectedLatent(sourceEmbedding)
        let pick = effectiveFacePick(facePick)
        var rgb = Self.rgbBytes(from: image)
        let original = rgb.pixels
        let size = CGSize(width: image.width, height: image.height)
        // 5-point lists + optional mouth boxes + forehead fade rows from the
        // best available detector (upstream 2.2 forehead adjustment).
        var jobs: [(kps: [CGPoint], mouth: CGRect?, forehead: (start: Int, end: Int)?)] = []
        var via = "vision"
        if let dets = retinaDetections(in: image) {
            via = "retina(\(dets.count))"
            let picked: [RetinaFaceService.Detection]
            if let pick {
                // RetinaFace boxes are pixels with a top-left origin; convert
                // them to the same normalized space as the preview click.
                let boxes = Self.normalizedRetinaBoxes(dets, imageSize: size)
                let index = pickedIndex(boxes: boxes, at: pick, tracker: faceTracker) { i in
                    let det = dets[i]
                    guard det.kps.count == 5 else { return nil }
                    return try? identityEmbedding(fivePoints: det.kps, rgb: rgb)
                }
                picked = index.map { [dets[$0]] } ?? []
            } else if settings.manyFaces {
                picked = dets
            } else if let one = dets.max(by: { $0.box.width * $0.box.height < $1.box.width * $1.box.height }) {
                picked = [one]
            } else {
                picked = []
            }
            for d in picked where d.kps.count == 5 {
                var mouth: CGRect? = nil
                if settings.mouthMask {
                    let l = d.kps[3], r = d.kps[4]
                    let w = abs(r.x - l.x)
                    mouth = CGRect(x: min(l.x, r.x) - w * 0.35,
                                   y: min(l.y, r.y) - w * 0.55,
                                   width: w * 1.7, height: w * 1.6)
                }
                // RetinaFace kps: 0/1 are the eyes (brow fallback, as in
                // upstream when 106-pt landmarks are absent).
                let forehead = Self.foreheadGradient(
                    faceTop: d.box.minY, browY: min(d.kps[0].y, d.kps[1].y),
                    height: settings.foreheadHeight)
                jobs.append((d.kps, mouth, forehead))
            }
        } else {
            let faces = try detector.detect(in: image)
            let targets: [FaceDetectionService.DetectedFace]
            if let pick {
                let boxes = Self.normalizedVisionBoxes(faces)
                let index = pickedIndex(boxes: boxes, at: pick, tracker: faceTracker) { i in
                    guard let pts = FaceAligner.fivePoints(for: faces[i],
                                                           imageSize: size) else { return nil }
                    return try? identityEmbedding(fivePoints: pts, rgb: rgb)
                }
                targets = index.map { [faces[$0]] } ?? []
            } else if settings.manyFaces {
                targets = faces
            } else if let one = Self.prominentFace(in: faces) {
                targets = [one]
            } else {
                targets = []
            }
            for face in targets {
                guard let pts = FaceAligner.fivePoints(for: face, imageSize: size) else { continue }
                var mouth: CGRect? = nil
                if settings.mouthMask {
                    mouth = mouthBoxFromLips(face: face, imageSize: size)
                }
                // Vision bbox is normalized with a lower-left origin; the
                // top of the face in image pixels is (1 - maxY) * height.
                let faceTop = (1 - face.boundingBox.maxY) * CGFloat(image.height)
                let forehead = Self.foreheadGradient(
                    faceTop: faceTop, browY: min(pts[0].y, pts[1].y),
                    height: settings.foreheadHeight)
                jobs.append((pts, mouth, forehead))
            }
        }
        if jobs.isEmpty {
            AppLog.line("process via \(via): no faces — passthrough")
            return image // no face — pass through like the Python path
        }
        AppLog.line("process via \(via): swapping \(jobs.count) face(s)")
        let n = swapSize
        let outN = swapOutputSize
        // Swapper family alignment: CSCS uses the FFHQ template (same as the
        // source crop), inswapper and the others use ArcFace.
        let template: FaceAligner.FaceTemplate = isCSCS ? .gfpgan : .arcface
        for job in jobs {
            guard let m = FaceAligner.alignTransform(fivePoints: job.kps,
                                                     template: template, size: CGFloat(n)) else { continue }
            let crop = Self.sampleAligned(rgb: rgb, matrix: m, size: n)
            let fake: [Float]
            do {
                // Inputs/outputs (and the crop size) come from the model's own
                // signature. Inswapper takes [0,1] and returns [0,1]; CSCS and
                // HyperSwap take [-1,1] and return [-1,1] (CSCS reference,
                // VisoMaster, FaceFusion `hyperswap` normalisation 0.5/0.5).
                let inputBlob = usesSignedIO ? crop.map({ $0 / 255 * 2 - 1 }) : crop.map({ $0 / 255 })
                let raw = try swap.run(input0: swapImageInput, data: inputBlob,
                                       shape: [1, 3, Int64(n), Int64(n)],
                                       input1: (swapEmbeddingInput, latent,
                                                [1, Int64(swapEmbeddingDim)]),
                                       outputName: swapOutputName, outputCount: swapOutputCount)
                fake = usesSignedIO ? raw.map { ($0 * 0.5 + 0.5) * 255 } : raw.map { $0 * 255 }
            } catch {
                throw SwapError.inference(error.localizedDescription)
            }
            guard let mOut = FaceAligner.alignTransform(fivePoints: job.kps,
                                                        template: template,
                                                        size: CGFloat(outN)) else { continue }
            // Segmentation mask from the original target: 1 where the swap
            // shows, 0 where the hair, hands, glasses or background behind
            // them must stay unchanged.
            let maskLayer: FaceMaskLayer?
            if let segmenter {
                let originalRGB = RGB(pixels: original, width: rgb.width, height: rgb.height)
                maskLayer = try segmenter.layer(target: originalRGB, fivePoints: job.kps)
            } else {
                maskLayer = nil
            }
            Self.pasteBack(target: &rgb.pixels, width: rgb.width, height: rgb.height,
                           fake: fake, size: outN, matrix: mOut, forehead: job.forehead,
                           mask: maskLayer)
            if settings.resolvedEnhancerModel != nil {
                enhanceFace(rgb: &rgb, kps: job.kps, mask: maskLayer)
            }
            if let mouth = job.mouth {
                restoreMouthBox(rgb: &rgb, original: original, box: mouth)
            }
        }
        if settings.sharpness > 0 {
            Self.applySharpness(&rgb, amount: settings.sharpness)
        }
        if settings.opacity < 1 {
            let a = settings.opacity
            for i in rgb.pixels.indices {
                let o = Float(original[i]), s = Float(rgb.pixels[i])
                rgb.pixels[i] = UInt8(min(255, max(0, a * s + (1 - a) * o)))
            }
        }
        return Self.cgImage(from: rgb)
    }

    /// Optional whole-image upscale with a Real-ESRGAN / 4x-UltraSharp model.
    /// Returns nil when no upscaler is selected, the model can't be read,
    /// inference fails, or the job is cancelled — callers keep the un-upscaled
    /// image. Applied by the image job only (it is far too slow for live/video).
    ///
    /// Runs in small, overlapping square tiles on the CPU execution provider.
    /// The previous one-shot full-image call fed an arbitrary resolution into a
    /// dynamic CoreML graph and tried to allocate a 4x-sized output tensor in
    /// one go; on real photos that compiled for a very long time / ran out of
    /// memory and froze the app. Tiling bounds memory and inference time per
    /// step, works for fixed-input models (Real-ESRGAN-x4plus expects 128x128),
    /// and reports progress so the UI can stay responsive and cancellable.
    public func upscale(_ image: CGImage,
                        onProgress: (@Sendable (Double) -> Void)? = nil) throws -> CGImage? {
        guard let file = settings.upscalerModel, !file.isEmpty,
              let loaded = try? upscalerSession(file: file),
              let input = loaded.info.imageInput,
              let output = loaded.info.primaryOutput else { return nil }
        let session = loaded.session
        let rgb = Self.rgbBytes(from: image)
        let w = rgb.width, h = rgb.height
        guard w > 0, h > 0 else { return nil }

        // Square tile side: the model's fixed input size when it has one
        // (128 for Real-ESRGAN-x4plus), otherwise a fixed 128px tile so the
        // graph shape never changes from tile to tile.
        let tile = input.spatialSize ?? 128
        guard tile >= 16 else { return nil }
        // Output side / scale: read from the model when fixed; otherwise the
        // installed 4x models (and x2 named variants) are assumed.
        let guessedScale = file.lowercased().contains("x2") ? 2 : 4
        let outputSide = output.spatialSize ?? (tile * guessedScale)
        let scale = outputSide / tile
        guard scale >= 2, outputSide == tile * scale else { return nil }
        let outCount = 3 * outputSide * outputSide

        let ow = w * scale, oh = h * scale
        var dst = [UInt8](repeating: 0, count: ow * oh * 3)

        // Tile origins covering the image; the last tile is shifted back so
        // every tile is exactly `tile` pixels wide (no padding maths needed).
        let overlap = min(16, tile / 8)
        func origins(_ length: Int) -> [Int] {
            guard length > tile else { return [0] }
            var list: [Int] = []
            var p = 0
            let step = tile - overlap
            while true {
                list.append(p)
                if p + tile >= length { break }
                p = min(p + step, length - tile)
            }
            if list.last != length - tile { list.append(length - tile) }
            return list
        }
        let xs = origins(w), ys = origins(h)
        let total = max(1, xs.count * ys.count)
        var done = 0
        var tileInput = [Float](repeating: 0, count: 3 * tile * tile)

        for ty in ys {
            for tx in xs {
                // Respect Cancel: stop between tiles, keep the original image.
                if withUnsafeCurrentTask(body: { $0?.isCancelled ?? false }) { return nil }
                // Extract a tile; pixels past the right/bottom edge clamp to
                // the last pixel of the image.
                for c in 0..<3 {
                    for y in 0..<tile {
                        let sy = min(h - 1, ty + y)
                        for x in 0..<tile {
                            let sx = min(w - 1, tx + x)
                            tileInput[(c * tile + y) * tile + x] =
                                Float(rgb.pixels[(sy * w + sx) * 3 + c]) / 255
                        }
                    }
                }
                guard let out = try? session.run(input0: input.name, data: tileInput,
                                                 shape: [1, 3, Int64(tile), Int64(tile)],
                                                 outputName: output.name,
                                                 outputCount: outCount),
                      out.count == outCount else { return nil }
                // Splice the tile's core (trim overlap edges) into the 4x image.
                let xStart = tx + (tx > 0 ? overlap / 2 : 0)
                let xEnd = min(w, tx + tile - (tx + tile < w ? overlap / 2 : 0))
                let yStart = ty + (ty > 0 ? overlap / 2 : 0)
                let yEnd = min(h, ty + tile - (ty + tile < h ? overlap / 2 : 0))
                for y in yStart..<yEnd {
                    let oy = y * scale, ly = (y - ty) * scale
                    for x in xStart..<xEnd {
                        let ox = x * scale, lx = (x - tx) * scale
                        for dy in 0..<scale {
                            let outRow = (ly + dy) * outputSide
                            let dstRow = (oy + dy) * ow
                            for dx in 0..<scale {
                                let si = outRow + lx + dx
                                let di = (dstRow + ox + dx) * 3
                                for c in 0..<3 {
                                    let v = out[c * outputSide * outputSide + si]
                                    dst[di + c] = UInt8(min(255, max(0, v * 255)))
                                }
                            }
                        }
                    }
                }
                done += 1
                onProgress?(Double(done) / Double(total))
            }
        }
        return Self.cgImage(from: RGB(pixels: dst, width: ow, height: oh))
    }

    /// Upscaler sessions: models with a fixed input size (Real-ESRGAN-x4plus,
    /// 128x128) run on the CoreML EP, which is much faster and safe because the
    /// graph shape is constant (every tile is exactly 128px). Dynamic-shape
    /// upscalers (4x-UltraSharp) are incompatible with CoreML here and run on
    /// the CPU EP. Either way, inference happens per fixed-size tile — never
    /// one huge dynamic full-image CoreML compile (the old freeze).
    private func upscalerSession(file name: String) throws -> (session: OrtSession, info: IOInfo) {
        if let cached = upscalerSessions[name] { return cached }
        let path = modelsDir.appendingPathComponent(name).path
        guard FileManager.default.fileExists(atPath: path) else {
            throw SwapError.modelMissing(name)
        }
        // Probe on the CPU EP to read the model's input shape, then reopen on
        // CoreML only when the input is fixed-size (constant tile shape).
        let probe = try OrtSession(modelPath: path, useCoreML: false)
        let info = try probe.ioInfo()
        let fixedShape = info.imageInput?.spatialSize != nil
        let session = fixedShape
            ? ((try? OrtSession(modelPath: path, useCoreML: true)) ?? probe)
            : probe
        let loaded = (session: session, info: info)
        upscalerSessions[name] = loaded
        return loaded
    }

    // MARK: - Enhancer (cf. _onnx_enhancer.enhance_face_onnx)

    /// Enhancer run driven by the selected model's own signature: works for
    /// GPEN-BFR-256/512, gfpgan-1024 and GFPGANv1.4 without size hard-coding.
    private func enhanceFace(rgb: inout RGB, kps: [CGPoint], mask: FaceMaskLayer? = nil) {
        guard let file = settings.resolvedEnhancerModel, kps.count == 5,
              let session = try? enhancerSession(file: file),
              let info = try? session.ioInfo(),
              let input = info.imageInput,
              let n = input.spatialSize,
              let output = info.primaryOutput else { return }
        // GFPGAN and GPEN each align to their own template, not ArcFace.
        let kind = FaceAligner.FaceTemplate.forModel(file)
        guard let mIn = FaceAligner.alignTransform(fivePoints: kps, template: kind,
                                                   size: CGFloat(n)) else { return }
        let blob = Self.sampleAligned(rgb: rgb, matrix: mIn, size: n).map { $0 / 255 * 2 - 1 }
        // Enhancers don't always return the size they were given (gfpgan-1024
        // takes 512 and produces 1024), so read the output from the model.
        let outN = output.spatialSize ?? n
        let outCount = output.shape.allSatisfy { $0 > 0 }
            ? Int(output.elementCount) : 3 * outN * outN
        guard let out = try? session.run(input0: input.name, data: blob,
                                        shape: [1, 3, Int64(n), Int64(n)],
                                        outputName: output.name,
                                        outputCount: outCount) else { return }
        let denorm = out.map { min(255, max(0, ($0 + 1) / 2 * 255)) }
        guard let mOut = FaceAligner.alignTransform(fivePoints: kps, template: kind,
                                                    size: CGFloat(outN)) else { return }
        Self.pasteBack(target: &rgb.pixels, width: rgb.width, height: rgb.height,
                       fake: denorm, size: outN, matrix: mOut, mask: mask)
    }

    /// Lazily-built enhancer sessions (all run on the CoreML EP when available).
    private func enhancerSession(file name: String) throws -> OrtSession {
        if let s = enhancerSessions[name] { return s }
        let path = modelsDir.appendingPathComponent(name).path
        guard FileManager.default.fileExists(atPath: path) else {
            throw SwapError.modelMissing(name)
        }
        let s: OrtSession
        if let c = try? OrtSession(modelPath: path, useCoreML: true) {
            s = c
        } else {
            s = try OrtSession(modelPath: path, useCoreML: false)
        }
        enhancerSessions[name] = s
        return s
    }

    // MARK: - Mouth restore (cf. apply_mouth_area)

    /// Mouth box from Vision outer-lips (fallback path).
    private func mouthBoxFromLips(face: FaceDetectionService.DetectedFace,
                                  imageSize: CGSize) -> CGRect? {
        guard let lips = face.landmarks?.outerLips, !lips.normalizedPoints.isEmpty else { return nil }
        func img(_ p: CGPoint) -> CGPoint {
            let nx = face.boundingBox.origin.x + p.x * face.boundingBox.width
            let ny = face.boundingBox.origin.y + p.y * face.boundingBox.height
            return CGPoint(x: nx * imageSize.width, y: (1 - ny) * imageSize.height)
        }
        let pts = lips.normalizedPoints.map(img)
        let xs = pts.map(\.x), ys = pts.map(\.y)
        var box = CGRect(x: xs.min()!, y: ys.min()!, width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        box = box.insetBy(dx: -box.width * 0.35, dy: -box.height * 0.5)
        return box
    }

    /// Feather-restore the original mouth region inside `box`.
    private func restoreMouthBox(rgb: inout RGB, original: [UInt8], box: CGRect) {
        let feather: CGFloat = 6
        let x0 = max(0, Int(box.minX)), x1 = min(rgb.width - 1, Int(box.maxX))
        let y0 = max(0, Int(box.minY)), y1 = min(rgb.height - 1, Int(box.maxY))
        for y in y0...y1 {
            for x in x0...x1 {
                let dx = min(CGFloat(x - x0), CGFloat(x1 - x)) / feather
                let dy = min(CGFloat(y - y0), CGFloat(y1 - y)) / feather
                let a = min(1, min(dx, dy))
                guard a > 0 else { continue }
                for c in 0..<3 {
                    let i = (y * rgb.width + x) * 3 + c
                    rgb.pixels[i] = UInt8(Float(original[i]) * Float(a) + Float(rgb.pixels[i]) * Float(1 - a))
                }
            }
        }
    }

    // MARK: - Pixel plumbing

    public static func rgbBytes(from image: CGImage) -> RGB {
        let w = image.width, h = image.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8,
                            bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return RGB(pixels: rgb, width: w, height: h)
    }

    public static func cgImage(from rgb: RGB) -> CGImage {
        var rgba = [UInt8](repeating: 255, count: rgb.width * rgb.height * 4)
        for i in 0..<(rgb.width * rgb.height) {
            rgba[i * 4] = rgb.pixels[i * 3]; rgba[i * 4 + 1] = rgb.pixels[i * 3 + 1]; rgba[i * 4 + 2] = rgb.pixels[i * 3 + 2]
        }
        let data = Data(rgba)
        let provider = CGDataProvider(data: data as CFData)!
        return CGImage(width: rgb.width, height: rgb.height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: rgb.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    /// Inverse-map sample of the target into aligned space (cf. norm_crop2).
    /// Returns TRUE CHW order to match the ONNX input shapes ([1,3,N,N]).
    public static func sampleAligned(rgb: RGB, matrix m: CGAffineTransform, size n: Int) -> [Float] {
        let inv = m.inverted()
        var out = [Float](repeating: 0, count: n * n * 3)
        for c in 0..<3 {
            for y in 0..<n {
                for x in 0..<n {
                    let t = CGPoint(x: CGFloat(x), y: CGFloat(y)).applying(inv)
                    out[(c * n + y) * n + x] = bilinear(rgb: rgb, x: t.x, y: t.y, channel: c)
                }
            }
        }
        return out
    }

    /// Full image as normalized CHW in [0,1] — the layout whole-image
    /// upscalers (Real-ESRGAN, 4x-UltraSharp) expect.
    public static func chwNormalized(_ rgb: RGB) -> [Float] {
        var out = [Float](repeating: 0, count: rgb.width * rgb.height * 3)
        for c in 0..<3 {
            for i in 0..<(rgb.width * rgb.height) {
                out[c * rgb.width * rgb.height + i] = Float(rgb.pixels[i * 3 + c]) / 255
            }
        }
        return out
    }

    /// Unsharp-style sharpen of the whole image (cf. globals.sharpness).
    public static func applySharpness(_ rgb: inout RGB, amount: Float) {
        let k = min(1, max(0, amount))
        guard k > 0 else { return }
        let w = rgb.width, h = rgb.height
        let src = rgb.pixels
        for y in 0..<h {
            for x in 0..<w {
                let l = (y * w + max(0, x - 1)) * 3
                let r = (y * w + min(w - 1, x + 1)) * 3
                let u = (max(0, y - 1) * w + x) * 3
                let d = (min(h - 1, y + 1) * w + x) * 3
                let center = (y * w + x) * 3
                for c in 0..<3 {
                    let v = Float(src[center + c])
                    let blur = (Float(src[l + c]) + Float(src[r + c])
                                + Float(src[u + c]) + Float(src[d + c]) + v) / 5
                    rgb.pixels[center + c] = UInt8(min(255, max(0, v + (v - blur) * k * 2)))
                }
            }
        }
    }

    static func bilinear(rgb: RGB, x: CGFloat, y: CGFloat, channel c: Int) -> Float {
        let x0 = min(rgb.width - 1, max(0, Int(floor(x))))
        let y0 = min(rgb.height - 1, max(0, Int(floor(y))))
        let x1 = min(x0 + 1, rgb.width - 1), y1 = min(y0 + 1, rgb.height - 1)
        let fx = Float(min(1, max(0, x - CGFloat(x0)))), fy = Float(min(1, max(0, y - CGFloat(y0))))
        func v(_ xx: Int, _ yy: Int) -> Float { Float(rgb.pixels[(yy * rgb.width + xx) * 3 + c]) }
        return v(x0, y0) * (1 - fx) * (1 - fy) + v(x1, y0) * fx * (1 - fy)
             + v(x0, y1) * (1 - fx) * fy + v(x1, y1) * fx * fy
    }

    /// Feathered full-square alpha in aligned space (cf. InsightFace
    /// `paste_back`: the whole swapped square blends in, only a ~12px border
    /// band feathers out — cheeks/chin/forehead stay swapped).
    static func softAlpha(size n: Int) -> [Float] {
        var mask = [Float](repeating: 0, count: n * n)
        let band: Float = 12
        for y in 0..<n {
            for x in 0..<n {
                let d = Float(min(min(x, y), min(n - 1 - x, n - 1 - y)))
                let t = min(1, max(0, d / band))
                mask[y * n + x] = t * t * (3 - 2 * t) // smoothstep
            }
        }
        return mask
    }

    /// Paste the swapped crop into the target (cf. _fast_paste_back).
    static func pasteBack(target: inout [UInt8], width w: Int, height h: Int,
                          fake: [Float], size n: Int, matrix m: CGAffineTransform,
                          forehead: (start: Int, end: Int)? = nil,
                          mask: FaceMaskLayer? = nil) {
        let alpha = softAlpha(size: n)
        let corners = [CGPoint(x: 0, y: 0), CGPoint(x: n, y: 0),
                       CGPoint(x: n, y: n), CGPoint(x: 0, y: n)].map { $0.applying(m.inverted()) }
        let xs = corners.map(\.x), ys = corners.map(\.y)
        let x0 = max(0, Int(floor(xs.min()!))), x1 = min(w - 1, Int(ceil(xs.max()!)))
        let y0 = max(0, Int(floor(ys.min()!))), y1 = min(h - 1, Int(ceil(ys.max()!)))
        guard x1 > x0, y1 > y0 else { return }
        for y in y0...y1 {
            for x in x0...x1 {
                let a = CGPoint(x: CGFloat(x), y: CGFloat(y)).applying(m)
                let ax = Int(a.x), ay = Int(a.y)
                guard ax >= 0, ay >= 0, ax < n, ay < n else { continue }
                var al = alpha[ay * n + ax]
                // Upstream 2.2 `_fade_forehead`: zero the mask above the fade
                // start and ramp it in linearly to the fade end.
                if let forehead {
                    if y < forehead.start { continue }
                    if y < forehead.end {
                        al *= Float(y - forehead.start) / Float(max(1, forehead.end - forehead.start))
                    }
                }
                if let mask {
                    al *= mask.foreground(x: x, y: y)
                }
                guard al > 0 else { continue }
                for c in 0..<3 {
                    let fx = min(CGFloat(n - 1), max(0, a.x)), fy = min(CGFloat(n - 1), max(0, a.y))
                    let xA = Int(fx), yA = Int(fy), xB = min(xA + 1, n - 1), yB = min(yA + 1, n - 1)
                    let px = Float(fx - CGFloat(xA)), py = Float(fy - CGFloat(yA))
                    // fake is CHW (model output layout).
                    func f(_ xx: Int, _ yy: Int) -> Float { fake[(c * n + yy) * n + xx] }
                    let v = f(xA, yA) * (1 - px) * (1 - py) + f(xB, yA) * px * (1 - py)
                          + f(xA, yB) * (1 - px) * py + f(xB, yB) * px * py
                    let i = (y * w + x) * 3 + c
                    target[i] = UInt8(min(255, max(0, Float(target[i]) * (1 - al) + v * al)))
                }
            }
        }
    }
}
