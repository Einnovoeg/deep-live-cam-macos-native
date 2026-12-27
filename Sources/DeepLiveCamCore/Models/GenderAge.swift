import CoreGraphics
import Foundation
import Vision

/// Gender + age estimation — puts the installed-but-unused
/// `genderage.onnx` (buffalo_l pack) to work. Semantics straight from
/// InsightFace's `model_zoo/attribute.py`: output `fc1` is
/// `[gender_logit0, gender_logit1, age/100]`; preprocessing is a
/// bbox-centered 96×96 crop with mean 0 / std 1 (auto-detected from the
/// model's Sub/Mul prefix nodes), verified on this Mac.
public enum GenderAge {
    public struct Estimate: Sendable {
        public let male: Bool
        public let age: Int
        public var label: String { "\(male ? "Male" : "Female") · ~\(age)" }
    }

    private final class SessionBox: @unchecked Sendable {
        var session: OrtSession?
        let lock = NSLock()
    }
    private static let box = SessionBox()

    private static func getSession(insightDir: URL) throws -> OrtSession {
        box.lock.lock()
        defer { box.lock.unlock() }
        if let s = box.session { return s }
        let path = insightDir.appendingPathComponent("genderage.onnx").path
        guard FileManager.default.fileExists(atPath: path) else {
            throw SwapEngineError.missing("genderage.onnx")
        }
        let s: OrtSession
        if let c = try? OrtSession(modelPath: path, useCoreML: true) {
            s = c
        } else {
            s = try OrtSession(modelPath: path, useCoreML: false)
        }
        box.session = s
        return s
    }

    /// Estimate attributes for one Vision face box (normalized coords).
    public static func estimate(cgImage: CGImage, bbox: CGRect,
                                insightDir: URL) -> Estimate? {
        let w = CGFloat(cgImage.width), h = CGFloat(cgImage.height)
        let x0 = bbox.origin.x * w, bw = bbox.width * w
        let yTop = (1 - bbox.origin.y - bbox.height) * h, bh = bbox.height * h
        let cx = x0 + bw / 2, cy = yTop + bh / 2
        let s = 96 / (max(bw, bh) * 1.5)
        let m = CGAffineTransform(a: s, b: 0, c: 0, d: s,
                                  tx: 48 - s * cx, ty: 48 - s * cy)
        let rgb = SwapEngine.rgbBytes(from: cgImage)
        let blob = SwapEngine.sampleAligned(rgb: rgb, matrix: m, size: 96)
        guard let session = try? getSession(insightDir: insightDir),
              let out = try? session.run(input0: "data", data: blob,
                                         shape: [1, 3, 96, 96],
                                         outputName: "fc1", outputCount: 3),
              out.count == 3 else { return nil }
        // Empirically on this Mac: clearly-male faces score argmax 1.
        return Estimate(male: out[1] >= out[0], age: max(0, Int((out[2] * 100).rounded())))
    }
}

public enum SwapEngineError: LocalizedError {
    case missing(String)
    public var errorDescription: String? {
        switch self {
        case .missing(let m): return "\(m) is missing — fetch it from Models → Download."
        }
    }
}
