import AppKit
import CoreGraphics

/// Render an NSImage to a CGImage with EXIF orientation baked into the pixels.
///
/// `NSImage.cgImage(forProposedRect:)` returns the RAW (often sideways)
/// sensor pixels for phone photos, while `NSImage` itself displays
/// EXIF-corrected — so picking "that face" processed a different image than
/// shown. Baking the orientation here makes the thumbnail and the pipeline
/// operate on identical pixels. Shared by single image jobs, batch jobs, and
/// the Comparison Matrix.
///
/// NSImage drawing is AppKit work, so call this on the main thread.
@available(macOS 15, *)
public func bakedCGImage(from nsImage: NSImage) -> CGImage? {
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
