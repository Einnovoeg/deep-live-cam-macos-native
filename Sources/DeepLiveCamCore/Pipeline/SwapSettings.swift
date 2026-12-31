import Foundation

/// Typed equivalent of `modules/globals.py` swap-relevant flags.
/// Pure Swift (no Apple frameworks) so unit tests run anywhere.
public struct SwapSettings: Sendable, Equatable {
    public var opacity: Float          // 0...1, cf. globals.opacity
    public var manyFaces: Bool         // cf. globals.many_faces
    /// Face the user clicked in the target preview (normalized point, origin
    /// top-left). When set, only the face at that point is swapped; it takes
    /// priority over `manyFaces` and the default largest-face choice. In
    /// sequenced jobs (video and GIF) the point selects the person on the
    /// first frame, and `PickedFaceTracker` then follows that person's
    /// identity instead of the point.
    public var facePick: FacePick?
    public var mouthMask: Bool         // cf. globals.mouth_mask
    /// Optional segmentation mask applied on top of the feathered paste-back.
    /// Off keeps the old blend; XSeg protects occluders and trims at the face
    /// edge; MODNet follows the person's portrait outline.
    public var faceMask: FaceMask
    public var poissonBlend: Bool      // cf. globals.poisson_blend (no native equivalent — feathered paste-back used)
    public var enhancerGFPGAN: Bool    // cf. fp_ui face_enhancer
    public var enhancerGPEN: Bool      // cf. fp_ui face_enhancer_gpen512
    public var enhancerGPEN256: Bool   // cf. fp_ui face_enhancer_gpen256
    /// Explicit enhancer file chosen in the Model Manager; when set it wins
    /// over the boolean toggles above.
    public var enhancerModel: String?
    /// Swapper file chosen in the Model Manager; nil = auto (best installed).
    public var swapModel: String?
    /// Optional whole-image upscaler file (Real-ESRGAN / 4x-UltraSharp).
    public var upscalerModel: String?
    public var sharpness: Float        // cf. globals.sharpness
    /// Face masking forehead control (upstream Deep-Live-Cam 2.2). Fraction of
    /// the forehead that is swapped: 1.0 = full swap (adjustment off), 0.0 =
    /// keep the target's original hairline and forehead above the eyebrows.
    public var foreheadHeight: Float
    /// Run the live swap model off the camera preview loop (upstream 2.2
    /// `AsyncLiveSwapper`): preview stays at camera speed while the face
    /// refreshes as fast as the model can run.
    public var liveAsyncSwap: Bool
    public var similarityThreshold: Float // cosine threshold for identity match
    public var keepAudio: Bool         // cf. globals.keep_audio
    public var keepFPS: Bool           // cf. globals.keep_fps
    public var useHEVC: Bool           // cf. video_encoder libx265 vs libx264
    public var videoBitrateMbps: Double // cf. video_quality (CRF analogue)

    public init(
        opacity: Float = 1.0,
        manyFaces: Bool = false,
        facePick: FacePick? = nil,
        mouthMask: Bool = false,
        faceMask: FaceMask = .none,
        poissonBlend: Bool = false,
        enhancerGFPGAN: Bool = false,
        enhancerGPEN: Bool = false,
        enhancerGPEN256: Bool = false,
        enhancerModel: String? = nil,
        swapModel: String? = nil,
        upscalerModel: String? = nil,
        sharpness: Float = 0.0,
        foreheadHeight: Float = 1.0,
        liveAsyncSwap: Bool = false,
        similarityThreshold: Float = 0.35,
        keepAudio: Bool = true,
        keepFPS: Bool = true,
        useHEVC: Bool = false,
        videoBitrateMbps: Double = 12
    ) {
        self.opacity = min(1, max(0, opacity))
        self.manyFaces = manyFaces
        self.facePick = facePick
        self.mouthMask = mouthMask
        self.faceMask = faceMask
        self.poissonBlend = poissonBlend
        self.enhancerGFPGAN = enhancerGFPGAN
        self.enhancerGPEN = enhancerGPEN
        self.enhancerGPEN256 = enhancerGPEN256
        self.enhancerModel = enhancerModel
        self.swapModel = swapModel
        self.upscalerModel = upscalerModel
        self.sharpness = max(0, sharpness)
        self.foreheadHeight = min(1, max(0, foreheadHeight))
        self.liveAsyncSwap = liveAsyncSwap
        self.similarityThreshold = similarityThreshold
        self.keepAudio = keepAudio
        self.keepFPS = keepFPS
        self.useHEVC = useHEVC
        self.videoBitrateMbps = videoBitrateMbps
    }

    /// The enhancer file to run: an explicit pick, else the boolean toggles.
    public var resolvedEnhancerModel: String? {
        if let enhancerModel, !enhancerModel.isEmpty { return enhancerModel }
        if enhancerGFPGAN { return "gfpgan-1024.onnx" }
        if enhancerGPEN { return "GPEN-BFR-512.onnx" }
        if enhancerGPEN256 { return "GPEN-BFR-256.onnx" }
        return nil
    }

    /// Cosine similarity between L2-normalized 512-D ArcFace embeddings.
    /// Mirrors `modules/cluster_analysis.py::find_closest_centroid`.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return -1 }
        var dot: Float = 0
        for (x, y) in zip(a, b) { dot += x * y }
        return dot // inputs are normed, so dot == cosine
    }
}
