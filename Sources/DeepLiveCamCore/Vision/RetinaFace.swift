import CoreGraphics
import Foundation

/// RetinaFace detector — direct port of InsightFace's `model_zoo/retinaface.py`
/// (`det_10g.onnx`, 9 outputs, strides 8/16/32, 2 anchors, 5-point kps).
/// Produces the exact detector keypoints the swap pipeline was designed for,
/// replacing approximate Vision-centroid landmarks on the swap path.
///
/// Output names are stable for the pinned `det_10g*.onnx` files
/// (byte-exact sizes enforced by `ModelDownloader`).
public final class RetinaFaceService: @unchecked Sendable {
    public struct Detection: Sendable {
        public var box: CGRect // pixels, top-left origin
        public var kps: [CGPoint] // 5 points, pixels, top-left origin
        public var score: Float
    }

    public static let detSize = 640
    private static let strides = [8, 16, 32]
    private static let scoreNames = ["448", "471", "494"]
    private static let boxNames = ["451", "474", "497"]
    private static let kpsNames = ["454", "477", "500"]
    private static let csvNames =
        "448,471,494,451,474,497,454,477,500"

    private let session: OrtSession

    public init(insightDir: URL) throws {
        let fm = FileManager.default
        let plain = insightDir.appendingPathComponent("det_10g.onnx").path
        let opt = insightDir.appendingPathComponent("det_10g_coreml.onnx").path
        let path: String
        if fm.fileExists(atPath: plain) {
            path = plain
        } else if fm.fileExists(atPath: opt) {
            path = opt
        } else {
            throw SwapEngineError.missing("det_10g.onnx")
        }
        if let s = try? OrtSession(modelPath: path, useCoreML: true) {
            session = s
        } else {
            session = try OrtSession(modelPath: path, useCoreML: false)
        }
    }

    /// Detect faces; boxes + 5 kps in image pixels (top-left origin).
    public func detect(in image: CGImage,
                       threshold: Float = 0.5,
                       nmsThreshold: Float = 0.4) throws -> [Detection] {
        let w = image.width, h = image.height
        let scale: CGFloat
        let newW: Int, newH: Int
        if h > w {
            scale = CGFloat(Self.detSize) / CGFloat(h)
            newH = Self.detSize
            newW = Int(CGFloat(w) * scale)
        } else {
            scale = CGFloat(Self.detSize) / CGFloat(w)
            newW = Self.detSize
            newH = Int(CGFloat(h) * scale)
        }
        let rgb = SwapEngine.rgbBytes(from: image)
        // Letterboxed blob, top-left aligned + zero pad (cf. retinaface.detect).
        var blob = [Float](repeating: 0, count: 3 * Self.detSize * Self.detSize)
        for c in 0..<3 {
            for y in 0..<newH {
                for x in 0..<newW {
                    let v = SwapEngine.bilinear(rgb: rgb,
                                               x: CGFloat(x) / scale,
                                               y: CGFloat(y) / scale,
                                               channel: c)
                    blob[(c * Self.detSize + y) * Self.detSize + x] = (v - 127.5) / 128
                }
            }
        }
        let outs = try session.runMultiFlat(
            input0: "input.1", data: blob, shape: [1, 3, 640, 640],
            outputNamesCSV: Self.csvNames,
            capacities: [12800, 3200, 800,
                         12800 * 4, 3200 * 4, 800 * 4,
                         12800 * 10, 3200 * 10, 800 * 10])

        var boxes: [[Float]] = [] // x1,y1,x2,y2 in det-img coords
        var scores: [Float] = []
        var kpsList: [[[Float]]] = [] // per detection, 5×(x,y)
        for (level, stride) in Self.strides.enumerated() {
            let n = Self.detSize / stride
            let sc = outs[level]
            let bb = outs[3 + level]
            let kp = outs[6 + level]
            var k = 0
            for iy in 0..<n {
                for ix in 0..<n {
                    for _ in 0..<2 {
                        let s = sc[k]
                        if s >= threshold {
                            let cx = Float(ix * stride), cy = Float(iy * stride)
                            let b = (0..<4).map { bb[k * 4 + $0] * Float(stride) }
                            boxes.append([cx - b[0], cy - b[1], cx + b[2], cy + b[3]])
                            scores.append(s)
                            var pts: [[Float]] = []
                            for p in 0..<5 {
                                let px = cx + kp[k * 10 + p * 2] * Float(stride)
                                let py = cy + kp[k * 10 + p * 2 + 1] * Float(stride)
                                pts.append([px, py])
                            }
                            kpsList.append(pts)
                        }
                        k += 1
                    }
                }
            }
        }
        guard !boxes.isEmpty else { return [] }
        let order = scores.indices.sorted { scores[$0] > scores[$1] }
        let keep = Self.nms(boxes: boxes, scores: scores, order: order, thresh: nmsThreshold)
        let inv = 1 / Float(scale)
        return keep.map { i in
            let b = boxes[i]
            let box = CGRect(x: CGFloat(b[0] * inv), y: CGFloat(b[1] * inv),
                             width: CGFloat((b[2] - b[0]) * inv),
                             height: CGFloat((b[3] - b[1]) * inv))
            let kps = kpsList[i].map { p in
                CGPoint(x: CGFloat(p[0] * inv), y: CGFloat(p[1] * inv))
            }
            return Detection(box: box, kps: kps, score: scores[i])
        }
    }

    /// Greedy NMS with the +1 pixel convention from retinaface.py.
    static func nms(boxes: [[Float]], scores: [Float], order: [Int],
                    thresh: Float) -> [Int] {
        var remaining = order
        var keep: [Int] = []
        func area(_ b: [Float]) -> Float {
            (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
        }
        while !remaining.isEmpty {
            let i = remaining.removeFirst()
            keep.append(i)
            remaining = remaining.filter { j in
                let xx1 = max(boxes[i][0], boxes[j][0])
                let yy1 = max(boxes[i][1], boxes[j][1])
                let xx2 = min(boxes[i][2], boxes[j][2])
                let yy2 = min(boxes[i][3], boxes[j][3])
                let w = max(0, xx2 - xx1 + 1), h = max(0, yy2 - yy1 + 1)
                let ovr = (w * h) / (area(boxes[i]) + area(boxes[j]) - w * h)
                return ovr <= thresh
            }
        }
        return keep
    }
}
