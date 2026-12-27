import CoreGraphics
import Foundation
import Vision

/// 5-point face alignment — native analogue of InsightFace `norm_crop2` +
/// `estimateAffinePartial2D` used by `face_swapper.py` and `_onnx_enhancer.py`.
///
/// Landmark convention (verified empirically on this Mac with `--detect`):
/// `VNFaceLandmarkRegion2D.normalizedPoints` are relative to the face
/// bounding box (origin lower-left), NOT the whole image.
public enum FaceAligner {
    /// ArcFace 5-point template for 112x112, origin top-left (insightface).
    public static let template112: [CGPoint] = [
        CGPoint(x: 38.2946, y: 51.6963), // left eye
        CGPoint(x: 73.5318, y: 51.5014), // right eye
        CGPoint(x: 56.0252, y: 71.7366), // nose
        CGPoint(x: 41.5493, y: 92.3655), // mouth left
        CGPoint(x: 70.7299, y: 92.2041), // mouth right
    ]

    /// The 5-point template for a requested crop side, matching InsightFace
    /// `face_align.estimate_norm` exactly:
    ///
    ///     if image_size % 112 == 0: ratio = image_size/112, diff_x = 0
    ///     else:                     ratio = image_size/128, diff_x = 8*ratio
    ///     dst = arcface_dst * ratio; dst[:,0] += diff_x
    ///
    /// Only the size-112 case is a plain scale. Sizes in the 128 family (128,
    /// 256, 512, 1024 — what the swapper and the enhancers ask for) use ratio
    /// `size/128` plus a horizontal shift, so scaling from 112 mis-places the
    /// whole crop and the swapped face lands off the target face.
    public static func template(forSize size: CGFloat) -> [CGPoint] {
        let whole = Int(size)
        let ratio: CGFloat
        let diffX: CGFloat
        if whole % 112 == 0 {
            ratio = size / 112
            diffX = 0
        } else {
            ratio = size / 128
            diffX = 8 * ratio
        }
        return template112.map { CGPoint(x: $0.x * ratio + diffX, y: $0.y * ratio) }
    }

    /// GFPGAN aligns with the 512-base FFHQ template (`face_enhancer.py`).
    public static let ffhq512: [CGPoint] = [
        CGPoint(x: 192.98138, y: 239.94708), // left eye
        CGPoint(x: 318.90277, y: 240.19366), // right eye
        CGPoint(x: 256.63416, y: 314.01935), // nose
        CGPoint(x: 201.26117, y: 371.41043), // mouth left
        CGPoint(x: 313.08905, y: 371.15118), // mouth right
    ]

    /// GPEN-BFR's normalised template (`_onnx_enhancer._get_face_affine`).
    public static let gpenNormalized: [CGPoint] = [
        CGPoint(x: 0.31556875, y: 0.4615741), // left eye
        CGPoint(x: 0.68262291, y: 0.4615741), // right eye
        CGPoint(x: 0.50009375, y: 0.6405054), // nose
        CGPoint(x: 0.34947187, y: 0.8246919), // mouth left
        CGPoint(x: 0.65343645, y: 0.8246919), // mouth right
    ]

    /// Which landmark template a model family was trained against. The swapper
    /// uses the ArcFace points; the enhancers each use their own, and handing
    /// them the ArcFace template shifts and rescales the whole crop.
    public enum FaceTemplate: Sendable {
        case arcface
        case gfpgan // FFHQ
        case gpen

        /// Family for a model file name (the reference app keys off these).
        public static func forModel(_ modelName: String) -> FaceTemplate {
            let name = modelName.lowercased()
            if name.contains("gfpgan") || name.contains("ffhq") { return .gfpgan }
            if name.contains("gpen") { return .gpen }
            return .arcface
        }
    }

    /// Template points for `kind` at a given crop side.
    public static func template(_ kind: FaceTemplate, forSize size: CGFloat) -> [CGPoint] {
        switch kind {
        case .arcface:
            return template(forSize: size)
        case .gfpgan:
            let scale = size / 512
            return ffhq512.map { CGPoint(x: $0.x * scale, y: $0.y * scale) }
        case .gpen:
            return gpenNormalized.map { CGPoint(x: $0.x * size, y: $0.y * size) }
        }
    }

    /// Affine mapping target-image pixels → aligned square of `size`, using the
    /// landmark template `kind` expects.
    public static func alignTransform(fivePoints: [CGPoint],
                                     template kind: FaceTemplate,
                                     size: CGFloat) -> CGAffineTransform? {
        similarityFit(from: fivePoints, to: template(kind, forSize: size))
    }

    /// Five landmarks (eyes, nose, mouth corners) in CGImage pixel coordinates
    /// (origin top-left), or nil when landmarks are absent.
    public static func fivePoints(for face: FaceDetectionService.DetectedFace,
                                  imageSize: CGSize) -> [CGPoint]? {
        guard let lm = face.landmarks,
              let le = lm.leftEye, !le.normalizedPoints.isEmpty,
              let re = lm.rightEye, !re.normalizedPoints.isEmpty,
              let nose = lm.nose, !nose.normalizedPoints.isEmpty,
              let lips = lm.outerLips, !lips.normalizedPoints.isEmpty else {
            return nil
        }
        func img(_ p: CGPoint) -> CGPoint {
            let nx = face.boundingBox.origin.x + p.x * face.boundingBox.width
            let ny = face.boundingBox.origin.y + p.y * face.boundingBox.height
            return CGPoint(x: nx * imageSize.width, y: (1 - ny) * imageSize.height)
        }
        func centroid(_ pts: [CGPoint]) -> CGPoint {
            CGPoint(x: pts.map(\.x).reduce(0, +) / CGFloat(pts.count),
                    y: pts.map(\.y).reduce(0, +) / CGFloat(pts.count))
        }
        let mouth = lips.normalizedPoints
        return [
            centroid(le.normalizedPoints),
            centroid(re.normalizedPoints),
            centroid(nose.normalizedPoints),
            mouth.min(by: { $0.x < $1.x })!,
            mouth.max(by: { $0.x < $1.x })!,
        ].map(img)
    }

    /// Least-squares similarity fit mapping `src` → `dst`
    /// (rotation + uniform scale + translation, like `estimateAffinePartial2D`).
    public static func similarityFit(from src: [CGPoint], to dst: [CGPoint]) -> CGAffineTransform? {
        guard src.count == dst.count, src.count >= 2 else { return nil }
        let n = CGFloat(src.count)
        let mx = src.map(\.x).reduce(0, +) / n, my = src.map(\.y).reduce(0, +) / n
        let ux = dst.map(\.x).reduce(0, +) / n, uy = dst.map(\.y).reduce(0, +) / n
        var num0 = CGFloat(0), num1 = CGFloat(0), den = CGFloat(0)
        for (s, d) in zip(src, dst) {
            let ax = s.x - mx, ay = s.y - my
            let bx = d.x - ux, by = d.y - uy
            num0 += bx * ax + by * ay
            num1 += by * ax - bx * ay
            den += ax * ax + ay * ay
        }
        guard den > 1e-8 else { return nil }
        let p0 = num0 / den, p1 = num1 / den
        // x' = p0*x - p1*y + tx ; y' = p1*x + p0*y + ty
        return CGAffineTransform(a: p0, b: p1, c: -p1, d: p0,
                                 tx: ux - (p0 * mx - p1 * my),
                                 ty: uy - (p1 * mx + p0 * my))
    }

    /// Affine mapping target-image pixels → aligned square of `size`.
    public static func alignTransform(fivePoints: [CGPoint], size: CGFloat) -> CGAffineTransform? {
        similarityFit(from: fivePoints, to: template(forSize: size))
    }
}
