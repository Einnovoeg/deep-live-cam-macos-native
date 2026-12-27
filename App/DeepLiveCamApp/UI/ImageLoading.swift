import AppKit
import CoreGraphics
import DeepLiveCamCore

/// Render an NSImage to a CGImage with EXIF orientation baked into the pixels.
///
/// `NSImage.cgImage(forProposedRect:)` returns the RAW (often sideways)
/// sensor pixels for phone photos, while `NSImage` itself displays
/// EXIF-corrected — so picking "that face" processed a different image than
/// shown. Baking the orientation here makes the thumbnail and the pipeline
/// operate on identical pixels.
@available(macOS 15, *)
func bakedCGImage(from nsImage: NSImage) -> CGImage? {
    guard let rep = nsImage.bestRepresentation(
        for: NSRect(x: 0, y: 0, width: nsImage.size.width, height: nsImage.size.height),
        context: nil, hints: nil) else { return nil }
    let w = rep.pixelsWide, h = rep.pixelsHigh
    guard w > 0, h > 0 else { return nil }
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                              bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
        return nil
    }
    let gfx = NSGraphicsContext(cgContext: ctx, flipped: false)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = gfx
    nsImage.draw(in: NSRect(x: 0, y: 0, width: w, height: h))
    gfx.flushGraphics()
    NSGraphicsContext.restoreGraphicsState()
    return ctx.makeImage()
}

/// The exact 128×128 aligned crop the swap engine will embed.
/// Shows the user precisely which face (and framing) is "in use".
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
