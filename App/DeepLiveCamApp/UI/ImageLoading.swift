import AppKit
import CoreGraphics
import DeepLiveCamCore

/// The exact 128×128 aligned crop the swap engine will embed.
/// Shows the user precisely which face (and framing) is "in use".
///
/// `bakedCGImage(from:)` (EXIF-corrected pixel baking) lives in
/// `DeepLiveCamCore` so single image, batch, and Comparison Matrix jobs all
/// use the same pixels.
@available(macOS 15, *)
func alignedFaceCropImage(from cgImage: CGImage) -> NSImage? {
    guard let faces = try? FaceDetectionService().detect(in: cgImage),
          !faces.isEmpty else { return nil }
    let face = faces.max(by: {
        $0.boundingBox.width * $0.boundingBox.height <
        $1.boundingBox.width * $1.boundingBox.height
    })!
    let size = CGSize(width: cgImage.width, height: cgImage.height)
    guard let pts = FaceAligner.fivePoints(for: face, imageSize: size),
          let m = FaceAligner.alignTransform(fivePoints: pts, size: 128) else { return nil }
    let rgb = SwapEngine.rgbBytes(from: cgImage)
    let crop = SwapEngine.sampleAligned(rgb: rgb, matrix: m, size: 128)
    var px = [UInt8](repeating: 0, count: 128 * 128 * 3)
    for c in 0..<3 {
        for i in 0..<(128 * 128) {
            px[i * 3 + c] = UInt8(min(255, max(0, crop[c * 128 * 128 + i])))
        }
    }
    let out = SwapEngine.cgImage(from: SwapEngine.RGB(pixels: px, width: 128, height: 128))
    return NSImage(cgImage: out, size: NSSize(width: 128, height: 128))
}
