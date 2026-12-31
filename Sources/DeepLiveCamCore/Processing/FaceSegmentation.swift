import CoreGraphics
import Foundation

/// Optional segmentation mask for the swapped face.
///
/// The mask is computed from the original target face and used as extra alpha
/// during paste-back (and enhancer paste-back), so protected pixels keep the
/// original target pixels.
public enum FaceMask: String, CaseIterable, Sendable, Identifiable, Hashable {
    case none = ""
    case xseg = "xseg.onnx"
    case modnet = "modnet_photographic_portrait_matting.onnx"

    public var id: String { rawValue }

    /// Model file name in the models folder, or nil when the mask is off.
    public var file: String? { self == .none ? nil : rawValue }

    /// Short name for pickers.
    public var title: String {
        switch self {
        case .none: return "Off"
        case .xseg: return "XSeg"
        case .modnet: return "MODNet"
        }
    }

    /// One-line explanation shown in the sidebar and Model Manager.
    public var detail: String {
        switch self {
        case .none:
            return "Use the normal feathered square blend."
        case .xseg:
            return "Makes the swap follow the face and keeps hair, hands and glasses in front of it."
        case .modnet:
            return "Keeps the background outside the person's hair and shoulder outline."
        }
    }
}

/// A segmentation matte in aligned face-crop coordinates, tied back to target
/// image pixels by `toMask` (target pixel -> mask pixel, i.e. the same forward
/// alignment transform used to sample the crop). Values are 1 where the
/// swapped face should show and 0 where the original target must stay.
struct FaceMaskLayer {
    let values: [Float]
    let side: Int
    let toMask: CGAffineTransform

    /// Bilinear foreground value at target-image pixel `(x, y)`. Pixels outside
    /// the aligned mask square are background (0).
    func foreground(x: Int, y: Int) -> Float {
        let p = CGPoint(x: CGFloat(x), y: CGFloat(y)).applying(toMask)
        let fx = Float(p.x), fy = Float(p.y)
        let last = Float(side - 1)
        guard side > 0, fx >= 0, fy >= 0, fx <= last, fy <= last else { return 0 }
        let x0 = Int(fx), y0 = Int(fy)
        let x1 = min(x0 + 1, side - 1), y1 = min(y0 + 1, side - 1)
        let tx = fx - Float(x0), ty = fy - Float(y0)
        let top = values[y0 * side + x0] * (1 - tx) + values[y0 * side + x1] * tx
        let bottom = values[y1 * side + x0] * (1 - tx) + values[y1 * side + x1] * tx
        return top * (1 - ty) + bottom * ty
    }
}

/// Runs a catalogued segmentation model on an ArcFace-aligned target crop and
/// returns a matte mapped back to target-image coordinates.
///
/// Both models run on the CPU execution provider. The CoreML build of XSeg
/// took about two minutes on every launch in testing and was slower on the
/// first frame, while CPU inference takes about 1.5 seconds per face. MODNet
/// was also not faster on CoreML, so CPU keeps startup predictable.
@available(macOS 15, *)
final class FaceSegmenter: @unchecked Sendable {
    let kind: FaceMask
    private let session: OrtSession
    private let inputName: String
    private let outputName: String
    private let side: Int

    init(modelsDir: URL, kind: FaceMask) throws {
        guard let file = kind.file else {
            throw SwapEngine.SwapError.inference("No face mask model is selected.")
        }
        let path = modelsDir.appendingPathComponent(file).path
        guard FileManager.default.fileExists(atPath: path) else {
            throw SwapEngine.SwapError.modelMissing(file)
        }
        let session = try OrtSession(modelPath: path, useCoreML: false)
        let info = try session.ioInfo()
        guard let input = info.inputs.first(where: { $0.rank == 4 }),
              let output = info.outputs.first(where: { $0.rank == 4 }) else {
            throw SwapEngine.SwapError.inference(
                "\(file) is not a compatible \(kind.title) face mask model: \(info.summary)")
        }
        let side: Int
        switch kind {
        case .xseg:
            // NHWC [-1, 256, 256, 3] -> [-1, 256, 256, 1].
            let s = input.shape, o = output.shape
            guard s.count == 4, s[1] == 256, s[2] == 256, s[3] == 3,
                  o.count == 4, o[1] == 256, o[2] == 256, o[3] == 1 else {
                throw SwapEngine.SwapError.inference(
                    "\(file) is not a compatible XSeg face mask model: \(info.summary)")
            }
            side = 256
        case .modnet:
            // NCHW [-1, 3, -1, -1] -> [-1, 1, -1, -1]; run at a fixed 512.
            let s = input.shape, o = output.shape
            guard s.count == 4, s[1] == 3, o.count == 4, o[1] == 1 else {
                throw SwapEngine.SwapError.inference(
                    "\(file) is not a compatible MODNet face mask model: \(info.summary)")
            }
            side = 512
        case .none:
            throw SwapEngine.SwapError.inference("No face mask model is selected.")
        }
        self.kind = kind
        self.session = session
        self.inputName = input.name
        self.outputName = output.name
        self.side = side
        AppLog.line("face mask: \(kind.title) [CPU] \(file) \(info.summary)")
    }

    /// Compute the foreground mask for the face described by `fivePoints`.
    /// `target` must be the original, not-yet-swapped frame. Returns nil when
    /// the landmarks cannot form an alignment transform.
    func layer(target: SwapEngine.RGB, fivePoints: [CGPoint]) throws -> FaceMaskLayer? {
        guard let matrix = FaceAligner.alignTransform(
            fivePoints: fivePoints, template: .arcface, size: CGFloat(side)) else { return nil }
        let crop = SwapEngine.sampleAligned(rgb: target, matrix: matrix, size: side)
        let plane = side * side
        let raw: [Float]
        switch kind {
        case .xseg:
            // XSeg expects NHWC BGR in [0, 1] (DeepFaceLab / FaceFusion).
            var input = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                input[i * 3] = crop[2 * plane + i] / 255       // B
                input[i * 3 + 1] = crop[plane + i] / 255       // G
                input[i * 3 + 2] = crop[i] / 255               // R
            }
            do {
                raw = try session.run(input0: inputName, data: input,
                                      shape: [1, Int64(side), Int64(side), 3],
                                      outputName: outputName, outputCount: plane)
            } catch {
                throw SwapEngine.SwapError.inference(
                    "\(kind.title) face mask failed: \(error.localizedDescription)")
            }
        case .modnet:
            // MODNet expects NCHW RGB in [-1, 1].
            var input = [Float](repeating: 0, count: plane * 3)
            for i in 0..<(plane * 3) {
                input[i] = (crop[i] / 255 - 0.5) / 0.5
            }
            do {
                raw = try session.run(input0: inputName, data: input,
                                      shape: [1, 3, Int64(side), Int64(side)],
                                      outputName: outputName, outputCount: plane)
            } catch {
                throw SwapEngine.SwapError.inference(
                    "\(kind.title) face mask failed: \(error.localizedDescription)")
            }
        case .none:
            return nil
        }
        let values: [Float]
        switch kind {
        case .xseg:
            // FaceFusion/DeepFaceLab post-processing: clip, blur slightly,
            // then remap [0.5, 1] to [0, 1] so low-confidence face pixels keep
            // the original target (hair, hands, glasses).
            let clipped = raw.map { min(1, max(0, $0)) }
            let soft = Self.gaussianBlur(clipped, side: side, sigma: 5)
            values = soft.map { min(1, max(0, ($0 - 0.5) * 2)) }
        case .modnet:
            // MODNet outputs a soft portrait matte already in [0, 1].
            values = raw.map { min(1, max(0, $0)) }
        case .none:
            return nil
        }
        return FaceMaskLayer(values: values, side: side, toMask: matrix)
    }

    /// Separable Gaussian blur with clamped edges for a square mask.
    static func gaussianBlur(_ values: [Float], side: Int, sigma: Float) -> [Float] {
        guard side > 0, values.count == side * side, sigma > 0 else { return values }
        let radius = max(1, Int(ceil(sigma * 3)))
        var kernel = [Float](repeating: 0, count: radius * 2 + 1)
        var total: Float = 0
        for i in -radius...radius {
            let v = exp(-Float(i * i) / (2 * sigma * sigma))
            kernel[i + radius] = v
            total += v
        }
        kernel = kernel.map { $0 / total }
        var temp = [Float](repeating: 0, count: side * side)
        for y in 0..<side {
            for x in 0..<side {
                var acc: Float = 0
                for k in -radius...radius {
                    let xx = min(side - 1, max(0, x + k))
                    acc += values[y * side + xx] * kernel[k + radius]
                }
                temp[y * side + x] = acc
            }
        }
        var out = [Float](repeating: 0, count: side * side)
        for y in 0..<side {
            for x in 0..<side {
                var acc: Float = 0
                for k in -radius...radius {
                    let yy = min(side - 1, max(0, y + k))
                    acc += temp[yy * side + x] * kernel[k + radius]
                }
                out[y * side + x] = acc
            }
        }
        return out
    }
}
