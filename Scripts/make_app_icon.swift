#!/usr/bin/env swift
//
//  make_app_icon.swift — renders "Deep Live Cam"'s app icon.
//
//  Usage: swift Scripts/make_app_icon.swift Packaging/AppIcon.icns
//
//  The icon is drawn as vectors at every size the bundle needs (rather than
//  downscaling one render), so the 16pt version stays legible. `iconutil`
//  turns the temporary .iconset into the final .icns.
//
//  Artwork: two portrait silhouettes swapping places — teal face on the left,
//  warm face on the right, double arrow between them — on a violet squircle.
//
import AppKit
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// MARK: - Colour helpers

func srgb(_ hex: UInt32, _ alpha: Double = 1) -> CGColor {
    CGColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
            green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255,
            alpha: CGFloat(alpha))
}

// MARK: - Artwork

/// Normalised top-left coordinates → CoreGraphics points (origin bottom-left).
func pt(_ x: CGFloat, _ y: CGFloat, _ s: CGFloat) -> CGPoint {
    CGPoint(x: x * s, y: (1 - y) * s)
}

func drawPortrait(_ ctx: CGContext, cx: CGFloat, s: CGFloat, fill: CGColor) {
    let headR = 0.105 * s
    let head = pt(cx, 0.435, s)
    let bodyR = 0.170 * s
    let body = pt(cx, 0.800, s)

    ctx.setFillColor(fill)
    ctx.fillEllipse(in: CGRect(x: head.x - headR, y: head.y - headR,
                               width: 2 * headR, height: 2 * headR))
    // Shoulders: the upper half of a disc, clipped at the body's centre line.
    ctx.saveGState()
    ctx.addRect(CGRect(x: body.x - bodyR, y: body.y,
                       width: 2 * bodyR, height: bodyR * 1.05))
    ctx.clip()
    ctx.fillEllipse(in: CGRect(x: body.x - bodyR, y: body.y - bodyR,
                               width: 2 * bodyR, height: 2 * bodyR))
    ctx.restoreGState()
}

func drawSwapArrow(_ ctx: CGContext, s: CGFloat) {
    let y = pt(0.5, 0.245, s).y
    let halfBar = 0.045 * s
    let left = 0.415 * s, right = 0.585 * s
    let headW = 0.058 * s, headH = 0.078 * s

    ctx.setFillColor(srgb(0xFFFFFF, 0.97))
    ctx.fill(CGRect(x: left, y: y - halfBar, width: right - left, height: 2 * halfBar))
    // Right-pointing head.
    ctx.beginPath()
    ctx.move(to: CGPoint(x: right + headW, y: y))
    ctx.addLine(to: CGPoint(x: right - 0.012 * s, y: y + headH))
    ctx.addLine(to: CGPoint(x: right - 0.012 * s, y: y - headH))
    ctx.closePath()
    ctx.fillPath()
    // Left-pointing head.
    ctx.beginPath()
    ctx.move(to: CGPoint(x: left - headW, y: y))
    ctx.addLine(to: CGPoint(x: left + 0.012 * s, y: y + headH))
    ctx.addLine(to: CGPoint(x: left + 0.012 * s, y: y - headH))
    ctx.closePath()
    ctx.fillPath()
}

func drawIcon(_ ctx: CGContext, size s: CGFloat) {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let squircle = CGPath(roundedRect: CGRect(x: 0, y: 0, width: s, height: s),
                          cornerWidth: 0.2237 * s, cornerHeight: 0.2237 * s,
                          transform: nil)

    ctx.saveGState()
    ctx.addPath(squircle)
    ctx.clip()
    // Violet body.
    if let body = CGGradient(colorsSpace: space,
                             colors: [srgb(0x8B7BFF), srgb(0x3A2A8C), srgb(0x1C1547)] as CFArray,
                             locations: [0, 0.58, 1]) {
        ctx.drawLinearGradient(body, start: CGPoint(x: 0, y: s), end: CGPoint(x: 0, y: 0),
                               options: [])
    }
    // Soft highlight so the squircle does not read as flat.
    if let glow = CGGradient(colorsSpace: space,
                             colors: [srgb(0xFFFFFF, 0.26), srgb(0xFFFFFF, 0)] as CFArray,
                             locations: [0, 1]) {
        let c = pt(0.26, 0.16, s)
        ctx.drawRadialGradient(glow, startCenter: c, startRadius: 0,
                               endCenter: c, endRadius: 0.72 * s, options: [])
    }
    ctx.restoreGState()

    // Portraits, painted back-to-front with a dark rim so they separate.
    ctx.setShadow(offset: CGSize(width: 0, height: -0.012 * s), blur: 0.05 * s,
                  color: srgb(0x120C33, 0.45))
    drawPortrait(ctx, cx: 0.290, s: s, fill: srgb(0x4EE3C8))
    drawPortrait(ctx, cx: 0.710, s: s, fill: srgb(0xFF9ED2))
    ctx.setShadow(offset: .zero, blur: 0, color: nil)

    drawSwapArrow(ctx, s: s)
}

// MARK: - Rendering

func render(size: Int) -> CGImage? {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(data: nil, width: size, height: size,
                              bitsPerComponent: 8, bytesPerRow: 0, space: space,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
        return nil
    }
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.interpolationQuality = .high
    drawIcon(ctx, size: CGFloat(size))
    return ctx.makeImage()
}

func writePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "icon", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.path)"])
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw NSError(domain: "icon", code: 2,
                      userInfo: [NSLocalizedDescriptionKey: "cannot finalize \(url.path)"])
    }
}

// MARK: - Main

let args = CommandLine.arguments
let output = args.count > 1 ? URL(fileURLWithPath: args[1]) : URL(fileURLWithPath: "AppIcon.icns")
let fm = FileManager.default
let iconset = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("DLC-\(UUID().uuidString).iconset", isDirectory: true)
try fm.createDirectory(at: iconset, withIntermediateDirectories: true)
defer { try? fm.removeItem(at: iconset) }

// (point size, scale) pairs iconutil expects.
let variants: [(point: Int, scale: Int)] = [
    (16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2),
    (256, 1), (256, 2), (512, 1), (512, 2),
]
for variant in variants {
    let pixels = variant.point * variant.scale
    guard let image = render(size: pixels) else {
        FileHandle.standardError.write("icon: render failed at \(pixels)px\n".data(using: .utf8)!)
        exit(1)
    }
    let suffix = variant.scale == 1 ? "" : "@2x"
    let name = "icon_\(variant.point)x\(variant.point)\(suffix).png"
    try writePNG(image, to: iconset.appendingPathComponent(name))
    print("[icon] \(name) — \(pixels)x\(pixels)")
}

let iconutil = Process()
iconutil.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
iconutil.arguments = ["-c", "icns", iconset.path, "-o", output.path]
try iconutil.run()
iconutil.waitUntilExit()
guard iconutil.terminationStatus == 0 else {
    FileHandle.standardError.write("icon: iconutil failed\n".data(using: .utf8)!)
    exit(1)
}
let attrs = try? fm.attributesOfItem(atPath: output.path)
let bytes = (attrs?[.size] as? NSNumber)?.intValue ?? 0
print("[icon] wrote \(output.path) (\(bytes) bytes)")
