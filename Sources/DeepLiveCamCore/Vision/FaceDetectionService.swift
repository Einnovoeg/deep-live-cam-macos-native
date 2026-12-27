import Foundation
import Vision

/// Native replacement for `modules/face_analyser.py` detection half.
///
/// Python: InsightFace buffalo_l `det_10g.onnx` (640x640) + `2d106det.onnx`.
/// Native: Vision `VNDetectFaceRectanglesRequest` + `VNDetectFaceLandmarksRequest`,
/// both ANE-accelerated, zero downloads, no 16 MB detector to ship.
///
/// `det_10g_coreml.onnx` (installed in ~/.insightface) is kept as a parity
/// reference only — see MODELS.md.
@available(macOS 15, *)
public final class FaceDetectionService: NSObject, @unchecked Sendable {
    public struct DetectedFace: @unchecked Sendable {
        public let boundingBox: CGRect // normalized, Vision coordinates
        public let landmarks: VNFaceLandmarks2D?
        public let observation: VNFaceObservation
    }

    private let sequenceHandler = VNSequenceRequestHandler()

    public override init() {}

    /// Detect face boxes only (no landmarks) — cheap per-frame path for live
    /// preview, mirroring `detect_one_face_fast()`.
    public func detectBoxes(in pixelBuffer: CVPixelBuffer) throws -> [CGRect] {
        let request = VNDetectFaceRectanglesRequest()
        request.revision = VNDetectFaceRectanglesRequestRevision3
        try sequenceHandler.perform([request], on: pixelBuffer)
        return (request.results ?? []).map(\.boundingBox)
    }

    /// Detect faces + 2D landmarks in a `CVPixelBuffer` (camera frame).
    /// Uses a single landmarks request: each observation already carries its
    /// own box + landmarks (UUIDs are NOT stable across separate requests).
    public func detect(in pixelBuffer: CVPixelBuffer) throws -> [DetectedFace] {
        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision2
        try sequenceHandler.perform([request], on: pixelBuffer)
        return (request.results ?? []).map(Self.face(from:))
    }

    /// Detect faces + 2D landmarks in a still `CGImage` (source file).
    public func detect(in image: CGImage) throws -> [DetectedFace] {
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision2
        try handler.perform([request])
        return (request.results ?? []).map(Self.face(from:))
    }

    private static func face(from observation: VNFaceObservation) -> DetectedFace {
        DetectedFace(
            boundingBox: observation.boundingBox,
            landmarks: observation.landmarks,
            observation: observation
        )
    }

    /// Detection-only fast path mirroring `detect_one_face_fast()`:
    /// leftmost face by minX (Python used `min(faces, key=bbox[0])`).
    public func leftmostFace(in pixelBuffer: CVPixelBuffer) throws -> DetectedFace? {
        try detect(in: pixelBuffer).min(by: { $0.boundingBox.minX < $1.boundingBox.minX })
    }

    /// Leftmost face box without landmarks.
    public func leftmostBox(in pixelBuffer: CVPixelBuffer) throws -> CGRect? {
        try detectBoxes(in: pixelBuffer).min(by: { $0.minX < $1.minX })
    }
}
