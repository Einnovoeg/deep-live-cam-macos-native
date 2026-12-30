import AppKit
import DeepLiveCamCore
import Foundation

// Unbuffered stdout so progress is visible when piped to logs.
import Darwin
setbuf(stdout, nil)

/// Swap settings from the persisted picks, overridable per run with
/// `--swapper <file>` and `--enhancer <file>`.
private func swapSettings(manyFaces: Bool) -> SwapSettings {
    var settings = ModelSelection.apply(to: SwapSettings(manyFaces: manyFaces))
    if let swapper = argValue("--swapper") { settings.swapModel = swapper }
    if let enhancer = argValue("--enhancer") { settings.enhancerModel = enhancer }
    if let upscaler = argValue("--upscaler") { settings.upscalerModel = upscaler }
    // 0 = full forehead swap, 1 = keep the original hairline (upstream 2.2).
    if let forehead = argValue("--forehead"), let value = Float(forehead) {
        settings.foreheadHeight = value
    }
    return settings
}

/// Thin CLI over DeepLiveCamCore. The SwiftUI app in App/ is Xcode-only;
/// this target verifies the fork with the CLT toolchain.
///
/// Usage:
///   swift run DeepLiveCamNative --check-foundation
///   swift run DeepLiveCamNative --list-models
///   swift run DeepLiveCamNative --smoke
private func modelsDir() -> URL {
    // macos-native/../models — references the installed Python-app models.
    URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // main.swift -> DeepLiveCamNative
        .deletingLastPathComponent() // -> Sources
        .deletingLastPathComponent() // -> macos-native
        .deletingLastPathComponent() // -> repo root (Deep-Live-Cam)
        .appendingPathComponent("models", isDirectory: true)
}

private func listModels() {
    let fm = FileManager.default
    let dirs = [
        ModelStore.modelsRoot(),
        ModelStore.insightfaceRoot(),
    ]
    for dir in dirs {
        print("== \(dir.path) ==")
        guard let items = try? fm.contentsOfDirectory(atPath: dir.path).sorted() else {
            print("  (missing)")
            continue
        }
        for item in items where item.hasSuffix(".onnx") || item.hasSuffix(".mlpackage") {
            let url = dir.appendingPathComponent(item)
            let size = (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int) ?? -1
            print("  \(item)  (\(size) bytes)")
        }
    }
}

private func detect(imagePath: String) {
    guard let nsImage = NSImage(contentsOfFile: imagePath) else {
        print("[detect] cannot read \(imagePath)"); return
    }
    var rect = NSRect.zero
    guard let cg = nsImage.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
        print("[detect] cannot decode \(imagePath)"); return
    }
    print("[detect] size=\(cg.width)x\(cg.height)")
    do {
        let faces = try FaceDetectionService().detect(in: cg)
        print("[detect] vision faces=\(faces.count)")
        for (i, f) in faces.enumerated() {
            print("[detect] face\(i) bbox=\(f.boundingBox)")
            if let lm = f.landmarks {
                func centroid(_ pts: [CGPoint]) -> CGPoint {
                    CGPoint(x: pts.map(\.x).reduce(0, +) / CGFloat(pts.count),
                            y: pts.map(\.y).reduce(0, +) / CGFloat(pts.count))
                }
                print("[detect]   leftEye=\(centroid(lm.leftEye?.normalizedPoints ?? [])) rightEye=\(centroid(lm.rightEye?.normalizedPoints ?? [])) nose=\(centroid(lm.nose?.normalizedPoints ?? [])) mouth=\(centroid(lm.outerLips?.normalizedPoints ?? []))")
                print("[detect]   bbox-relative check: leftEye-inside-bbox=\(f.boundingBox.contains(centroid(lm.leftEye?.normalizedPoints ?? [])))")
            } else {
                print("[detect]   no landmarks")
            }
        }
    } catch {
        print("[detect] error: \(error)")
    }
    guard let dir = InstalledModels.modelsDir() else {
        print("[detect] models folder not found")
        return
    }
    _ = dir
    if let retina = try? RetinaFaceService(insightDir: InstalledModels.insightfaceDir()),
       let dets = try? retina.detect(in: cg) {
        print("[detect] retina faces=\(dets.count)")
        for (i, d) in dets.enumerated() {
            let k = d.kps.map { String(format: "(%.0f,%.0f)", $0.x, $0.y) }.joined(separator: " ")
            print("[detect]   r\(i) box=\(d.box) score=\(String(format: "%.2f", d.score)) kps=\(k)")
        }
    } else {
        print("[detect] retina unavailable")
    }
}
private func swapFiles(source: String, target: String, out: String, many: Bool) {
    func cg(_ path: String) -> CGImage? {
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        var rect = NSRect.zero
        return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
    }
    guard let srcCG = cg(source) else { print("[swap] cannot read \(source)"); return }
    let tgtURL = URL(fileURLWithPath: (target as NSString).expandingTildeInPath)
    guard let dir = InstalledModels.modelsDir() else {
        print("[swap] models folder not found"); return
    }
    do {
        let engine = try SwapEngine(modelsDir: dir,
                                    insightDir: InstalledModels.insightfaceDir(),
                                    settings: swapSettings(manyFaces: many))
        print("[swap] backend: \(engine.backendSummary)")
        let emb = try engine.sourceEmbedding(from: srcCG)
        if GIFProcessor.isGIF(tgtURL) {
            // Animated GIF target: swap every frame and keep delays/looping.
            // The CLI writes to the explicit path the caller gave.
            _ = try GIFProcessor.process(targetURL: tgtURL,
                                         outputURL: URL(fileURLWithPath: out),
                                         sourceEmbedding: emb,
                                         engine: engine) { fraction in
                print(String(format: "[swap-gif] %.0f%%", fraction * 100))
            }
            print("[swap] wrote \(out)")
        } else {
            try processImageJob(targetURL: tgtURL, outputURL: URL(fileURLWithPath: out),
                                sourceEmbedding: emb, engine: engine)
            print("[swap] wrote \(out)")
        }
    } catch {
        print("[swap] error: \(error.localizedDescription)")
    }
}

/// Upscale one image with the selected upscaler (tiled CPU pipeline, same as
/// the app's Image job). Prints progress every 10%.
private final class UpscalePrinter: @unchecked Sendable {
    private let lock = NSLock()
    private var lastStep = -1
    func update(_ fraction: Double) {
        let step = Int(fraction * 10)
        lock.lock()
        let emit = step > lastStep
        if emit { lastStep = step }
        lock.unlock()
        if emit { print("[upscale] \(min(100, step * 10))%") }
    }
}

private func upscaleImage(input: String, out: String) {
    func cg(_ path: String) -> CGImage? {
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        var rect = NSRect.zero
        return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
    }
    guard let inputCG = cg(input) else { print("[upscale] cannot read \(input)"); return }
    var settings = swapSettings(manyFaces: false)
    if let up = argValue("--upscaler") { settings.upscalerModel = up }
    guard let model = settings.upscalerModel, !model.isEmpty else {
        print("[upscale] no upscaler selected (pass --upscaler <file> or pick one in Model Manager)")
        return
    }
    guard let dir = InstalledModels.modelsDir() else {
        print("[upscale] models folder not found"); return
    }
    do {
        let engine = try SwapEngine(modelsDir: dir,
                                    insightDir: InstalledModels.insightfaceDir(),
                                    settings: settings)
        print("[upscale] model=\(model)")
        let start = Date()
        let printer = UpscalePrinter()
        let result = try engine.upscale(inputCG) { printer.update($0) }
        guard let result else {
            print("[upscale] failed (model incompatible or cancelled)"); return
        }
        try writePNG(result, to: URL(fileURLWithPath: out))
        print(String(format: "[upscale] wrote %@ (%dx%d -> %dx%d) in %.1fs",
                     out, inputCG.width, inputCG.height,
                     result.width, result.height, Date().timeIntervalSince(start)))
    } catch {
        print("[upscale] error: \(error.localizedDescription)")
    }
}

private func landmarkOverlay(image path: String, out: String) {
    guard let img = NSImage(contentsOfFile: path) else { print("[lm] cannot read"); return }
    var rect = NSRect.zero
    guard let cg = img.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { return }
    let w = cg.width, h = cg.height
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    do {
        let faces = try FaceDetectionService().detect(in: cg)
        print("[lm] faces=\(faces.count)")
        for f in faces {
            // bbox: Vision normalized (origin lower-left) → CG pixels (origin upper-left)
            let bx = f.boundingBox.origin.x * CGFloat(w)
            let bw = f.boundingBox.width * CGFloat(w)
            let byTop = (1 - f.boundingBox.origin.y - f.boundingBox.height) * CGFloat(h)
            let bh = f.boundingBox.height * CGFloat(h)
            ctx.setStrokeColor(CGColor(red: 0, green: 1, blue: 0, alpha: 1))
            ctx.setLineWidth(2)
            ctx.stroke(CGRect(x: bx, y: byTop, width: bw, height: bh))
            if let pts = FaceAligner.fivePoints(for: f, imageSize: CGSize(width: w, height: h)) {
                ctx.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
                for p in pts { ctx.fillEllipse(in: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)) }
            }
        }
        if let outCG = ctx.makeImage() {
            let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL,
                                                      "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, outCG, nil)
            CGImageDestinationFinalize(dest)
            print("[lm] wrote \(out)")
        }
    } catch {
        print("[lm] error: \(error)")
    }
}

private func swapVideo(source: String, input: String, out: String) async {
    func cg(_ path: String) -> CGImage? {
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        var rect = NSRect.zero
        return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
    }
    guard let srcCG = cg(source) else { print("[swap-video] cannot read \(source)"); return }
    guard let dir = InstalledModels.modelsDir() else {
        print("[swap-video] models folder not found"); return
    }
    do {
        let engine = try SwapEngine(modelsDir: dir,
                                    insightDir: InstalledModels.insightfaceDir(),
                                    settings: SwapSettings(manyFaces: true))
        print("[swap-video] backend: \(engine.backendSummary)")
        let emb = try engine.sourceEmbedding(from: srcCG)
        let final = try await VideoProcessor().process(
            input: URL(fileURLWithPath: input),
            output: URL(fileURLWithPath: out),
            sourceEmbedding: emb, engine: engine, settings: SwapSettings(manyFaces: true)
        ) { frac in print(String(format: "[swap-video] %.0f%%", frac * 100)) }
        print("[swap-video] wrote \(final.path)")
    } catch {
        print("[swap-video] error: \(error.localizedDescription)")
    }
}

private func debugSwap(source: String, target: String, prefix: String) {
    func cg(_ path: String) -> CGImage? {
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        var rect = NSRect.zero
        return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
    }
    func save(_ rgbCHW01: [Float], path: String) {
        // CHW [0,1] → RGB bytes → PNG
        var px = [UInt8](repeating: 0, count: 128 * 128 * 3)
        for c in 0..<3 {
            for i in 0..<(128 * 128) {
                px[i * 3 + c] = UInt8(min(255, max(0, rgbCHW01[c * 128 * 128 + i] * 255)))
            }
        }
        let rgb = SwapEngine.RGB(pixels: px, width: 128, height: 128)
        let cg = SwapEngine.cgImage(from: rgb)
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL,
                                                  "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
    }
    guard let srcCG = cg(source), let tgtCG = cg(target),
          let dir = InstalledModels.modelsDir() else {
        print("[debug] bad inputs"); return
    }
    do {
        let engine = try SwapEngine(modelsDir: dir,
                                    insightDir: InstalledModels.insightfaceDir(),
                                    settings: SwapSettings())
        let emb = try engine.sourceEmbedding(from: srcCG)
        print("[debug] emb norm=\(sqrt(emb.reduce(0) { $0 + $1 * $1 })) first5=\(emb.prefix(5).map { String(format: "%.3f", $0) })")
        let faces = try FaceDetectionService().detect(in: tgtCG)
        guard let face = faces.max(by: {
            $0.boundingBox.width * $0.boundingBox.height <
            $1.boundingBox.width * $1.boundingBox.height
        }),
        let pts = FaceAligner.fivePoints(
            for: face, imageSize: CGSize(width: tgtCG.width, height: tgtCG.height)),
        let m = FaceAligner.alignTransform(fivePoints: pts, size: 128) else {
            print("[debug] no face/landmarks"); return
        }
        let rgb = SwapEngine.rgbBytes(from: tgtCG)
        let crop = SwapEngine.sampleAligned(rgb: rgb, matrix: m, size: 128).map { $0 / 255 }
        save(crop, path: prefix + "_crop.png")
        // Does the identity embedding actually reach the graph? Run the same
        // crop with the source embedding, a zero embedding and the target's
        // own — on the CoreML EP and on the CPU EP. Identical outputs mean the
        // embedding is being dropped somewhere in the binding.
        // Probe with the *latents the pipeline actually feeds the model*, i.e.
        // after the InsightFace emap projection.
        let targetEmb = try engine.sourceEmbedding(from: tgtCG)
        let zeroEmb = [Float](repeating: 0, count: emb.count)
        let probes: [(String, [Float])] = [("source", engine.projectedLatent(emb)),
                                           ("target", engine.projectedLatent(targetEmb)),
                                           ("zero", zeroEmb)]
        print("[debug] emap=\(engine.usesEmbeddingMap) "
              + "latent norm=\(sqrt(probes[0].1.reduce(0) { $0 + $1 * $1 }))")
        let rawProbes: [(String, [Float])] = [("rawsource", emb), ("rawtarget", targetEmb)]
        let swapPath = dir.appendingPathComponent("inswapper_128_coreml.onnx").path
        for useCoreML in [true, false] {
            let swap = try OrtSession(modelPath: swapPath, useCoreML: useCoreML)
            let tag = useCoreML ? "ane" : "cpu"
            var results: [[Float]] = []
            for (name, e) in (probes + (useCoreML ? rawProbes : [])) {
                let raw = try swap.run(input0: "target", data: crop, shape: [1, 3, 128, 128],
                                       input1: ("source", e, [1, 512]),
                                       outputName: "output", outputCount: 3 * 128 * 128)
                results.append(raw)
                save(raw, path: "\(prefix)_raw_\(tag)_\(name).png")
                print("[debug] \(tag)/\(name) raw min=\(String(format: "%.4f", raw.min()!)) "
                      + "max=\(String(format: "%.4f", raw.max()!)) "
                      + "mean=\(String(format: "%.4f", raw.reduce(0,+)/Float(raw.count)))")
            }
            let names = (probes + (useCoreML ? rawProbes : [])).map(\.0)
            for i in 1..<results.count {
                let d = zip(results[0], results[i]).map { abs($0 - $1) }.reduce(0, +) / Float(results[0].count)
                print("[debug] \(tag): mean|\(names[0]) - \(names[i])| = \(String(format: "%.5f", d))")
            }
        }
    } catch {
        print("[debug] error: \(error.localizedDescription)")
    }
}

/// Cosine similarity between prominent-face embeddings of two images.
/// Same person across frames should score high (>0.4); different people low.
private func cosineCheck(imageA: String, imageB: String) {
    func cg(_ path: String) -> CGImage? {
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        var rect = NSRect.zero
        return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
    }
    guard let a = cg(imageA), let b = cg(imageB),
          let dir = InstalledModels.modelsDir() else {
        print("[cosine] bad inputs"); return
    }
    do {
        let engine = try SwapEngine(modelsDir: dir,
                                    insightDir: InstalledModels.insightfaceDir(),
                                    settings: SwapSettings())
        let ea = try engine.sourceEmbedding(from: a)
        let eb = try engine.sourceEmbedding(from: b)
        print("[cosine] similarity=\(SwapSettings.cosineSimilarity(ea, eb))")
    } catch {
        print("[cosine] error: \(error.localizedDescription)")
    }
}

private func smoke() {
    // Model-free self-check: math, alignment, model resolution.
    let v: [Float] = [0.6, 0.8]
    print("[smoke] cosine=\(SwapSettings.cosineSimilarity(v, v))")
    let pts = FaceAligner.template(forSize: 128)
    print("[smoke] identity-fit=\(FaceAligner.similarityFit(from: pts, to: pts) != nil)")
    print("[smoke] models=\(InstalledModels.modelsDir()?.path ?? "missing")")
    print("[smoke] \(InstalledModels.summary())")
}

// MARK: - Model management (shared with the SwiftUI Model Manager)

/// Value following `flag` on the command line, if present.
private func argValue(_ flag: String) -> String? {
    guard let i = CommandLine.arguments.firstIndex(of: flag),
          i + 1 < CommandLine.arguments.count else { return nil }
    return CommandLine.arguments[i + 1]
}

private func expand(_ path: String) -> URL {
    URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
}

/// Progress printer throttled to ~10% steps (stdout is unbuffered).
private final class ProgressPrinter: @unchecked Sendable {
    private let lock = NSLock()
    private var lastStep = -1
    private let name: String
    init(_ name: String) { self.name = name }
    func update(_ received: Int64, _ expected: Int64) {
        guard expected > 0 else { return }
        let step = Int(Double(received) / Double(expected) * 10)
        lock.lock()
        let emit = step > lastStep
        if emit { lastStep = step }
        lock.unlock()
        if emit { print("[download] \(name) \(min(100, step * 10))%") }
    }
}

private func printCatalog(verbose: Bool) {
    let statuses = InstalledModels.status()
    let usage = InstalledModels.storage()
    print("Models root:      \(ModelStore.modelsRoot().path)")
    print("InsightFace root: \(ModelStore.insightfaceRoot().path)")
    print("Storage:          \(InstalledModels.locationSummary())")
    print("Folder sizes:     models \(ModelCatalog.sizeText(usage.modelsBytes)) "
          + "in \(usage.modelsFiles) files, insightface "
          + "\(ModelCatalog.sizeText(usage.insightfaceBytes)) in \(usage.insightfaceFiles) files, "
          + "total \(ModelCatalog.sizeText(usage.totalBytes))")
    if let free = usage.freeBytes {
        print("Free space:       \(ModelCatalog.sizeText(free)) on the models volume")
    }
    let installed = statuses.filter(\.installed).count
    print("Installed:        \(installed)/\(statuses.count) catalog files "
          + "(repo holds \(ModelCatalog.sizeText(ModelCatalog.totalSize)); "
          + "\(ModelCatalog.sizeText(usage.catalogInstalledBytes)) present on disk)")
    print("")
    for category in ModelCategory.allCases {
        let rows = statuses.filter { $0.entry.category == category }
        guard !rows.isEmpty else { continue }
        print("== \(category.title) == — \(category.detail)")
        for row in rows {
            let mark = row.installed ? "x" : " "
            let runnable = row.entry.isRunnable ? "runnable" : "down-only"
            var line = "  [\(mark)] \(pad(row.entry.name, 48)) \(pad(row.entry.sizeText, 9)) \(runnable)"
            if row.sizeMismatch { line += "  [SIZE MISMATCH \(row.bytes)]" }
            print(line)
            if verbose { print("        \(row.entry.summary)") }
        }
    }
    print("")
    print("Download one with: --download <name> [--dest DIR]")
}

private func pad(_ s: String, _ width: Int) -> String {
    s.count >= width ? s : s + String(repeating: " ", count: width - s.count)
}

/// Download entries, optionally into a flat alternate folder (`--dest`).
private func runDownload(_ entries: [CatalogEntry]) {
    guard !entries.isEmpty else {
        print("[download] nothing to fetch")
        return
    }
    let force = CommandLine.arguments.contains("--force")
    let dest = argValue("--dest").map(expand)
    let modelsRoot = dest ?? ModelStore.modelsRoot()
    let insightRoot = dest ?? ModelStore.insightfaceRoot()
    if let dest {
        try? FileManager.default.createDirectory(at: dest, withIntermediateDirectories: true)
        print("[download] alternate destination: \(dest.path)")
    }
    let downloader = ModelDownloader()
    let sema = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            _ = try await downloader.download(entries, modelsRoot: modelsRoot,
                                              insightfaceRoot: insightRoot,
                                              skipExisting: !force) { progress in
                ProgressPrinter(progress.file).update(progress.received, progress.expected)
            }
            for entry in entries {
                let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                                insightfaceRoot: insightRoot)
                let bytes = InstalledModels.fileBytes(url)
                print("[download] ok \(entry.name) -> \(url.path) (\(bytes) bytes)")
            }
        } catch {
            print("[download] error: \(error.localizedDescription)")
        }
        sema.signal()
    }
    sema.wait()
}

private func entriesForSelector(_ selector: String) -> [CatalogEntry] {
    switch selector {
    case "__required__": return ModelCatalog.requiredModels
    case "__missing__": return InstalledModels.missing(runnableOnly: true)
    default:
        if let e = ModelCatalog.entry(id: selector) ?? ModelCatalog.entry(named: selector) {
            return [e]
        }
        return []
    }
}

private func printLocation(_ label: String, _ url: URL) {
    let free = ModelStore.freeSpace(at: url).map(ModelCatalog.sizeText) ?? "?"
    let count = (try? FileManager.default.contentsOfDirectory(atPath: url.path).count) ?? 0
    print("[store] \(label): \(url.path)  (\(count) items, \(free) free)")
}

private func printIO(modelPath: String) {
    do {
        let session = try OrtSession(modelPath: modelPath, useCoreML: false)
        let info = try session.ioInfo()
        print("[io] \(modelPath)")
        print("[io] \(info.summary)")
        if let img = info.imageInput {
            print("[io] image input  : \(img.name) \(img.shape) size=\(img.spatialSize.map(String.init) ?? "dynamic")")
        } else {
            print("[io] image input  : none (not a swapper/enhancer)")
        }
        if let emb = info.embeddingInput {
            print("[io] embedding    : \(emb.name) \(emb.shape)")
        }
    } catch {
        print("[io] error: \(error.localizedDescription)")
    }
}

/// Report the InsightFace embedding map buried in a swapper's .onnx file, and
/// the latent a fixed probe embedding projects to — the reference values come
/// from `insightface/model_zoo/inswapper.py` + numpy.
private func printEmap(modelPath: String) {
    let url = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath)
    guard let map = OnnxWeights.embeddingMap(at: url) else {
        print("[emap] no \(512)x\(512) float32 initializer in \(url.lastPathComponent)")
        return
    }
    let v = map.values
    print("[emap] \(url.lastPathComponent): \(map.rows)x\(map.columns) count=\(v.count)")
    print("[emap] v[0]=\(v[0]) v[1]=\(v[1]) v[512]=\(v[512]) v[last]=\(v[v.count - 1])")
    print("[emap] min=\(v.min()!) max=\(v.max()!)")
    // Deterministic probe: emb[i] = sin(Double(i) * 0.5), L2-normalized.
    var probe = (0..<map.rows).map { Float(sin(Double($0) * 0.5)) }
    let pn = sqrt(probe.reduce(0) { $0 + $1 * $1 })
    probe = probe.map { $0 / pn }
    var latent = [Float](repeating: 0, count: map.columns)
    for i in 0..<map.rows {
        for j in 0..<map.columns { latent[j] += probe[i] * v[i * map.columns + j] }
    }
    let n = sqrt(latent.reduce(0) { $0 + $1 * $1 })
    latent = latent.map { $0 / n }
    print("[emap] probe latent[0..4]=" + latent.prefix(5).map { String(format: "%.9f", $0) }.joined(separator: ","))
    print("[emap] probe latent norm=\(sqrt(latent.reduce(0) { $0 + $1 * $1 }))")
}

/// What the Model Manager shows in its storage box: measured folder sizes,
/// where each root came from, and free space.
private func printStorage() {
    let s = InstalledModels.storage()
    print("[storage] models folder      \(s.modelsRoot.path)")
    print("[storage]   \(ModelCatalog.sizeText(s.modelsBytes)) in \(s.modelsFiles) files "
          + "· \(s.modelsOrigin.lowercased())")
    print("[storage] insightface folder \(s.insightfaceRoot.path)")
    print("[storage]   \(ModelCatalog.sizeText(s.insightfaceBytes)) in \(s.insightfaceFiles) files "
          + "· \(s.insightfaceOrigin.lowercased())")
    print("[storage] total on disk      \(ModelCatalog.sizeText(s.totalBytes)) "
          + "in \(s.totalFiles) files")
    print("[storage] catalog files      \(ModelCatalog.sizeText(s.catalogInstalledBytes))")
    if let free = s.freeBytes {
        print("[storage] free on volume     \(ModelCatalog.sizeText(free))")
    }
    for category in ModelCategory.allCases {
        let bytes = InstalledModels.installedBytes(in: category)
        print("[storage]   \(pad(category.title, 24)) \(pad(ModelCatalog.sizeText(bytes), 9)) installed")
    }
    print("[storage] \(s.sizeText)")
}

private func verifyCatalog() {
    var verified = 0, sizeBad = 0, hashBad = 0, unreadable = 0, unchecked = 0
    for status in InstalledModels.status() where status.installed {
        let entry = status.entry
        if entry.size > 0, status.bytes != entry.size {
            print("[verify] BAD \(entry.name): wrong size \(status.bytes) bytes, "
                  + "expected \(entry.size) bytes — download again")
            sizeBad += 1
            continue
        }
        guard let expected = entry.sha256, !expected.isEmpty else {
            print("[verify] SKIP \(entry.name): no SHA-256 checksum in the catalog (size only)")
            unchecked += 1
            continue
        }
        guard let actual = ModelIntegrity.sha256(of: status.url) else {
            print("[verify] BAD \(entry.name): couldn't read the file to check its SHA-256 — download again")
            unreadable += 1
            continue
        }
        if actual.lowercased() == expected.lowercased() {
            print("[verify] OK \(entry.name) (\(entry.sizeText), SHA-256 matches)")
            verified += 1
        } else {
            print("[verify] BAD \(entry.name): SHA-256 mismatch (got \(actual.prefix(12))…, "
                  + "expected \(expected.prefix(12))…) — download again")
            hashBad += 1
        }
    }
    let damaged = sizeBad + hashBad + unreadable
    print("[verify] \(verified) verified, \(damaged) damaged, \(unchecked) without checksum, "
          + "\(InstalledModels.missing(runnableOnly: true).count) runnable missing")
    if damaged > 0 {
        print("[verify] Re-download damaged files with: --download <name> --force")
    }
}

let args = Set(CommandLine.arguments.dropFirst())
if args.contains("--check-foundation") {
    let service = ContentSafetyService()
    print("[foundation] available=\(service.foundationModelAvailable)")
    exit(service.foundationModelAvailable ? 0 : 2)
} else if args.contains("--list-models") {
    listModels()
} else if args.contains("--catalog") {
    printCatalog(verbose: args.contains("--verbose") || args.contains("-v"))
} else if args.contains("--storage") {
    printStorage()
} else if args.contains("--verify") {
    verifyCatalog()
} else if let io = argValue("--io") {
    printIO(modelPath: (io as NSString).expandingTildeInPath)
} else if let emap = argValue("--emap") {
    printEmap(modelPath: emap)
} else if args.contains("--download-required") {
    runDownload(ModelCatalog.requiredModels)
} else if args.contains("--download-missing") {
    runDownload(InstalledModels.missing(runnableOnly: true))
} else if let selector = argValue("--download") {
    let entries = entriesForSelector(selector)
    if entries.isEmpty {
        print("[download] unknown model '\(selector)'. Run --catalog to list them.")
    } else {
        runDownload(entries)
    }
} else if let root = argValue("--use-root") {
    let url = expand(root)
    if ModelStore.adoptSharedRoot(url) {
        print("[store] everything now under \(url.path)")
    } else {
        print("[store] could not create \(url.path)")
    }
    printLocation("models", ModelStore.modelsRoot())
    printLocation("insightface", ModelStore.insightfaceRoot())
} else if args.contains("--models-dir") {
    if let path = argValue("--models-dir"), !path.hasPrefix("--") {
        ModelStore.customModelsRoot = expand(path)
    }
    printLocation("models", ModelStore.modelsRoot())
} else if args.contains("--insightface-dir") {
    if let path = argValue("--insightface-dir"), !path.hasPrefix("--") {
        ModelStore.customInsightfaceRoot = expand(path)
    }
    printLocation("insightface", ModelStore.insightfaceRoot())
} else if args.contains("--reset-locations") {
    ModelStore.resetToDefaults()
    printLocation("models", ModelStore.modelsRoot())
    printLocation("insightface", ModelStore.insightfaceRoot())
} else if args.contains("--smoke") {
    smoke()
} else if let idx = CommandLine.arguments.firstIndex(of: "--detect"),
          idx + 1 < CommandLine.arguments.count {
    detect(imagePath: CommandLine.arguments[idx + 1])
} else if let idx = CommandLine.arguments.firstIndex(of: "--swap"),
          idx + 3 < CommandLine.arguments.count {
    swapFiles(source: CommandLine.arguments[idx + 1],
              target: CommandLine.arguments[idx + 2],
              out: CommandLine.arguments[idx + 3], many: false)
} else if let idx = CommandLine.arguments.firstIndex(of: "--swap-many"),
          idx + 3 < CommandLine.arguments.count {
    swapFiles(source: CommandLine.arguments[idx + 1],
              target: CommandLine.arguments[idx + 2],
              out: CommandLine.arguments[idx + 3], many: true)
} else if let idx = CommandLine.arguments.firstIndex(of: "--upscale"),
          idx + 2 < CommandLine.arguments.count {
    upscaleImage(input: CommandLine.arguments[idx + 1],
                 out: CommandLine.arguments[idx + 2])
} else if let idx = CommandLine.arguments.firstIndex(of: "--landmarks"),
          idx + 2 < CommandLine.arguments.count {
    landmarkOverlay(image: CommandLine.arguments[idx + 1],
                    out: CommandLine.arguments[idx + 2])
} else if let idx = CommandLine.arguments.firstIndex(of: "--debug-swap"),
          idx + 3 < CommandLine.arguments.count {
    debugSwap(source: CommandLine.arguments[idx + 1],
              target: CommandLine.arguments[idx + 2],
              prefix: CommandLine.arguments[idx + 3])
} else if let idx = CommandLine.arguments.firstIndex(of: "--cosine"),
          idx + 2 < CommandLine.arguments.count {
    cosineCheck(imageA: CommandLine.arguments[idx + 1],
                imageB: CommandLine.arguments[idx + 2])
} else if let idx = CommandLine.arguments.firstIndex(of: "--swap-video"),
          idx + 3 < CommandLine.arguments.count {
    let sema = DispatchSemaphore(value: 0)
    // Detached: top-level CLI code is MainActor-isolated in Swift 6, and a
    // plain Task would inherit that and deadlock against sema.wait() below.
    Task.detached {
        await swapVideo(source: CommandLine.arguments[idx + 1],
                        input: CommandLine.arguments[idx + 2],
                        out: CommandLine.arguments[idx + 3])
        sema.signal()
    }
    sema.wait()
} else {
    print("""
    DeepLiveCamNative (macOS-native fork core)
      --check-foundation   exit 0 iff the built-in Foundation Model is reachable
      --list-models        show installed .onnx models referenced by the fork
      --catalog [-v]       full HuggingFace catalog with installed status
      --storage            model folder sizes, free space, per-category totals
      --verify             size + SHA-256 check every installed catalog file
      --io <model.onnx>    print a model's input/output names and shapes
      --emap <model.onnx>  dump the InsightFace embedding map + a probe latent
      --download <name> [--dest DIR] [--force]   fetch one catalog file
      --download-required  fetch the minimum set for a swap
      --download-missing   fetch every runnable file that is missing
      --use-root <DIR>     keep models + insightface under DIR (e.g. a drive)
      --models-dir [DIR]   show (or set) the models folder
      --insightface-dir [DIR]  show (or set) the InsightFace folder
      --reset-locations    forget custom folders
      --smoke              run model-free pipeline smoke test
      --detect <image>     print Vision faces + landmark coordinates
      --swap <src> <tgt> <out>  real face swap (still image or animated GIF)
      --forehead <0..1>   forehead mask: 0 full swap, 1 keep original hairline
      --swap-many <s> <t> <o>  swap every face in the target
      --landmarks <in> <out> draw Vision boxes + 5 points for inspection
      --swap-video <src> <in> <out> swap a video file (H.264, keeps audio)
      --upscale <in> <out> [--upscaler <file>]  tile-upscale an image 4x (CPU)
      --debug-swap <src> <tgt> <prefix> save aligned crop + raw model output
      --cosine <imgA> <imgB> embedding cosine: same vs different person check
    SwiftUI app: open App/ in Xcode (full Xcode required, not CLT).
    """)
}
