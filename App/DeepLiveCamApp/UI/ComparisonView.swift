import AppKit
import CoreGraphics
import DeepLiveCamCore
import SwiftUI

/// One model's comparison result (or its failure) for the selected target.
@available(macOS 15, *)
struct ComparisonOutput: Identifiable {
    let id: String
    let modelName: String
    let image: NSImage?
    /// Exact pixels produced by the engine (nil on failure); saved as-is.
    let cgImage: CGImage?
    /// Model files that made this result, from `SwapEngine.outputModelNames()`
    /// (selected swap model, then the enhancer when one is selected). Used for
    /// the model-tagged output file name, same as the main image job.
    let modelNames: [String?]
    let error: String?
}

/// Backing model for the comparison matrix: runs one source + target through
/// every selected installed swapper, keeps each result, and tracks which one
/// is shown in the before/after slider.
@available(macOS 15, *)
@MainActor
@Observable
final class ComparisonViewModel {
    let sourceCG: CGImage
    let targetCG: CGImage
    let originalImage: NSImage
    /// Target image file. Saved results go beside it with a model-tagged name.
    let targetURL: URL
    let settings: SwapSettings
    /// Installed runnable face-swapper files the user can compare.
    let availableModels: [String]

    var selectedModels: Set<String>
    var results: [ComparisonOutput] = []
    /// Model file currently shown in the slider; nil shows the original only.
    var selectedResultID: String?
    /// Last saved comparison result (enables "Show in Finder"); nil until a save.
    var savedURL: URL?
    var busy = false
    var progressText = ""
    var progressFraction = 0.0
    var etaText: String?

    /// Message shown under the grid (e.g. nothing selected yet).
    var statusMessage = "Pick two or more installed models, then press Compare."

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var eta = ProgressETA()

    init(sourceCG: CGImage, targetCG: CGImage, originalImage: NSImage,
         targetURL: URL, settings: SwapSettings, availableModels: [String]) {
        self.sourceCG = sourceCG
        self.targetCG = targetCG
        self.originalImage = originalImage
        self.targetURL = targetURL
        self.settings = settings
        self.availableModels = availableModels
        self.selectedModels = Set(availableModels)
    }

    var selectedOutput: ComparisonOutput? {
        guard let selectedResultID else { return nil }
        return results.first { $0.id == selectedResultID }
    }

    func cancel() {
        task?.cancel()
        task = nil
        busy = false
        progressText = ""
        etaText = nil
    }

    /// Process the target with each selected model. The source embedding is
    /// computed once and reused across models (same identity, same crop), so
    /// each extra model only costs its own swap inference.
    func run() {
        guard !busy else { return }
        let models = availableModels.filter { selectedModels.contains($0) }
        guard !models.isEmpty else {
            statusMessage = "Select at least one installed model."
            return
        }
        results = []
        selectedResultID = nil
        savedURL = nil
        busy = true
        progressFraction = 0
        progressText = "Loading models…"
        statusMessage = ""
        eta = ProgressETA()
        etaText = nil

        let sourceCG = self.sourceCG
        let targetCG = self.targetCG
        let snap = self.settings
        let total = models.count

        task = Task { @MainActor [weak self] in
            guard let self else { return }
            let raw = await Task.detached(priority: .userInitiated) {
                Self.compute(models: models, sourceCG: sourceCG, targetCG: targetCG,
                             settings: snap) { done in
                    Task { @MainActor [weak self] in
                        self?.noteProgress(done: done, total: total)
                    }
                }
            }.value
            guard !Task.isCancelled else { return }
            self.results = raw.map { out in
                let image = out.image.map {
                    NSImage(cgImage: $0, size: NSSize(width: $0.width, height: $0.height))
                }
                return ComparisonOutput(id: out.model, modelName: out.model,
                                        image: image, cgImage: out.image,
                                        modelNames: out.modelNames, error: out.error)
            }
            if self.selectedResultID == nil {
                self.selectedResultID = self.results.first { $0.image != nil }?.id
            }
            let failed = self.results.filter { $0.image == nil }.count
            self.statusMessage = failed == 0
                ? "Done — \(self.results.count) model(s) compared. Click a tile to compare with the slider."
                : "Done — \(failed) model(s) failed. \(self.results.count - failed) succeeded."
            self.busy = false
            self.progressText = ""
            self.etaText = nil
            self.progressFraction = 1
        }
    }

    private func noteProgress(done: Int, total: Int) {
        let fraction = Double(done) / Double(max(1, total))
        let now = ProcessInfo.processInfo.systemUptime
        eta.update(fraction: fraction, at: now)
        etaText = eta.label(at: now)
        progressFraction = fraction
        progressText = done < total ? "Comparing model \(done + 1) of \(total)…" : "Finishing…"
    }

    /// Sendable carrier for a detached result (CGImage is immutable).
    private struct RawOutput: @unchecked Sendable {
        let model: String
        let image: CGImage?
        let modelNames: [String?]
        let error: String?
    }

    /// Runs off the main actor: one engine per swapper, shared source embedding.
    nonisolated private static func compute(
        models: [String], sourceCG: CGImage, targetCG: CGImage,
        settings: SwapSettings, onStep: @escaping @Sendable (Int) -> Void
    ) -> [RawOutput] {
        var outputs: [RawOutput] = []
        guard let dir = InstalledModels.modelsDir() else {
            return models.map { RawOutput(model: $0, image: nil, modelNames: [],
                                          error: "Models folder not found.") }
        }
        var embedding: [Float]?
        for (index, model) in models.enumerated() {
            if Task.isCancelled { break }
            var modelSettings = settings
            modelSettings.swapModel = model
            do {
                let engine = try SwapEngine(modelsDir: dir,
                                            insightDir: InstalledModels.insightfaceDir(),
                                            settings: modelSettings)
                if embedding == nil {
                    embedding = try engine.sourceEmbedding(from: sourceCG)
                }
                guard let emb = embedding else {
                    outputs.append(RawOutput(model: model, image: nil, modelNames: [],
                                             error: "No face found in the source image."))
                    onStep(index + 1)
                    continue
                }
                let swapped = try engine.process(targetCG, sourceEmbedding: emb)
                // Capture the engine's own model list (swap model, then the
                // enhancer when one is selected) so the saved file name uses
                // the same rule as every other in-app save.
                outputs.append(RawOutput(model: model, image: swapped,
                                         modelNames: engine.outputModelNames(), error: nil))
            } catch is CancellationError {
                break
            } catch {
                outputs.append(RawOutput(model: model, image: nil, modelNames: [],
                                         error: error.localizedDescription))
            }
            onStep(index + 1)
        }
        return outputs
    }

    /// Save the selected model result as a PNG beside the target image.
    ///
    /// This uses the same naming rule and save counter as every other
    /// automatic save (see `OutputNaming`):
    ///
    ///     <target-stem>_swapped_<selected-model>[_<enhancer>][_N].png
    ///
    /// The selected matrix model is in the name, then the face enhancer when
    /// one is selected (the engine's own `outputModelNames()` list, so the
    /// tags match the main image job). The matrix does not upscale, so there
    /// is no upscaler tag. The first free name is reserved atomically (`_2`,
    /// `_3`, … when needed), the exact engine pixels are written as PNG to a
    /// hidden temp file, and a POSIX rename moves it onto the reserved path.
    /// An earlier result is never overwritten, and a failed save leaves no
    /// empty or partial file behind.
    func saveSelected() {
        guard let output = selectedOutput, let cg = output.cgImage else { return }
        let fm = FileManager.default
        let directory = targetURL.deletingLastPathComponent()
        let base = OutputNaming.outputBaseName(
            targetName: targetURL.lastPathComponent,
            models: output.modelNames)
        // Hidden temp file in the same folder so the final rename is atomic
        // and can never touch an earlier result.
        let tempURL = directory.appendingPathComponent(
            ".dlc-compare-\(UUID().uuidString).png")
        var reservedURL: URL?
        do {
            let url = try OutputNaming.reserveUniqueURL(in: directory, baseName: base,
                                                        fileExtension: "png")
            reservedURL = url
            try writePNG(cg, to: tempURL)
            try OutputNaming.replaceItem(at: url, with: tempURL)
            savedURL = url
            statusMessage = "Saved \(url.lastPathComponent)."
            AppLog.line("comparison save: \(url.lastPathComponent)")
        } catch {
            // Clean up the empty placeholder and any temp file on failure.
            if let reservedURL { try? fm.removeItem(at: reservedURL) }
            try? fm.removeItem(at: tempURL)
            statusMessage = error.localizedDescription
            AppLog.line("comparison save FAILED: \(error.localizedDescription)")
        }
    }
}

/// Sheet: pick models, process the image with each, view the grid, and use a
/// draggable slider to compare the original image with any selected result.
@available(macOS 15, *)
struct ComparisonView: View {
    @State private var model: ComparisonViewModel
    @Environment(\.dismiss) private var dismiss

    init(viewModel: ComparisonViewModel) {
        _model = State(initialValue: viewModel)
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            modelPicker
            Divider()
            ScrollView {
                VStack(spacing: 14) {
                    sliderArea
                    resultsGrid
                }
                .padding(14)
            }
        }
        .frame(minWidth: 900, minHeight: 680)
        .onDisappear { model.cancel() }
    }

    // MARK: - Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Comparison Matrix", systemImage: "square.grid.2x2")
                    .font(.title3.weight(.semibold))
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
                    .help("Close the comparison matrix.")
            }
            HStack(spacing: 10) {
                Button {
                    model.run()
                } label: {
                    Label("Compare selected (\(model.selectedModels.count))",
                          systemImage: "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.selectedModels.isEmpty || model.busy)
                .help("Run the target image through each selected model and fill the grid.")

                if model.busy {
                    Button("Cancel") { model.cancel() }
                        .help("Stop the comparison run.")
                }
                Button("Save selected") { model.saveSelected() }
                    .disabled(model.selectedOutput?.image == nil || model.busy)
                    .help("Save the selected model result as a PNG beside the target image. The name has the target name, the model, the enhancer when on, and a counter, so earlier saves are not overwritten.")
                if let savedURL = model.savedURL {
                    Button("Show in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([savedURL])
                    }
                    .help("Show the last saved comparison result in Finder.")
                }

                Spacer()
                Text(model.statusMessage)
                    .font(.caption).foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            if model.busy {
                ProgressView(value: model.progressFraction) {
                    HStack(spacing: 10) {
                        Text(model.progressText).font(.caption)
                        Spacer(minLength: 8)
                        if let eta = model.etaText {
                            Text(eta).font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .padding(14)
    }

    // MARK: - Model picker

    private var modelPicker: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                Text("Models:")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                ForEach(model.availableModels, id: \.self) { name in
                    let on = model.selectedModels.contains(name)
                    Button {
                        if on { model.selectedModels.remove(name) }
                        else { model.selectedModels.insert(name) }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: on ? "checkmark.circle.fill" : "circle")
                            Text(name.replacingOccurrences(of: ".onnx", with: ""))
                                .font(.caption)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(on ? Color.accentColor.opacity(0.22) : Color.gray.opacity(0.12),
                                    in: Capsule())
                    }
                    .buttonStyle(.plain)
                    .disabled(model.busy)
                    .help("Include \(name) in the comparison grid.")
                }
                Button("All") {
                    model.selectedModels = Set(model.availableModels)
                }
                .disabled(model.busy || model.selectedModels.count == model.availableModels.count)
                .help("Select every installed face-swap model.")
                Button("None") { model.selectedModels.removeAll() }
                    .disabled(model.busy || model.selectedModels.isEmpty)
                    .help("Clear the model selection.")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
        }
    }

    // MARK: - Before / after slider

    private var sliderArea: some View {
        VStack(spacing: 8) {
            HStack {
                Text("Original")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(model.selectedOutput?.modelName
                        .replacingOccurrences(of: ".onnx", with: "") ?? "Select a result below")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }
            if let output = model.selectedOutput, let result = output.image {
                SplitCompareView(original: model.originalImage, result: result)
                    .frame(minHeight: 300, maxHeight: 400)
                    .glassPanel()
            } else {
                Image(nsImage: model.originalImage)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(minHeight: 300, maxHeight: 400)
                    .glassPanel()
            }
        }
    }

    // MARK: - Results grid

    private var resultsGrid: some View {
        let columns = [GridItem(.adaptive(minimum: 170), spacing: 12)]
        return LazyVGrid(columns: columns, spacing: 12) {
            originalTile
            ForEach(model.results) { output in
                resultTile(output)
            }
        }
    }

    private var originalTile: some View {
        Button {
            model.selectedResultID = nil
        } label: {
            VStack(spacing: 4) {
                Image(nsImage: model.originalImage)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(height: 120)
                    .clipped()
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                Text("Original")
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
            }
            .padding(6)
            .background(RoundedRectangle(cornerRadius: 10)
                .stroke(model.selectedResultID == nil ? Color.accentColor : Color.clear, lineWidth: 2))
        }
        .buttonStyle(.plain)
        .help("Show the unmodified target image.")
    }

    private func resultTile(_ output: ComparisonOutput) -> some View {
        let selected = model.selectedResultID == output.id
        return Button {
            model.selectedResultID = output.id
        } label: {
            VStack(spacing: 4) {
                if let image = output.image {
                    Image(nsImage: image)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(height: 120)
                        .clipped()
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                } else {
                    ZStack {
                        RoundedRectangle(cornerRadius: 8).fill(.gray.opacity(0.15))
                        VStack(spacing: 4) {
                            Image(systemName: "exclamationmark.triangle")
                                .foregroundStyle(.orange)
                            Text(output.error ?? "Failed")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                                .padding(.horizontal, 4)
                        }
                    }
                    .frame(height: 120)
                }
                Text(output.modelName.replacingOccurrences(of: ".onnx", with: ""))
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .padding(6)
            .background(RoundedRectangle(cornerRadius: 10)
                .stroke(selected ? Color.accentColor : Color.clear, lineWidth: 2))
        }
        .buttonStyle(.plain)
        .disabled(output.image == nil)
        .help("Compare the original with \(output.modelName).")
    }
}

/// Draggable before/after comparison: the original shows on the left of the
/// divider, the model result on the right.
///
/// The divider, the round handle and one transparent interaction layer all
/// sit in the same coordinate space. The interaction layer is on top of the
/// handle, so pressing the handle (or anywhere on the image) starts a drag
/// immediately and the split follows the pointer both ways without jumping.
/// A single tooltip on the container is used instead of `.help` on the moving
/// handle, because a tooltip view under the pointer can steal mouse events.
@available(macOS 15, *)
struct SplitCompareView: View {
    let original: NSImage
    let result: NSImage
    @State private var split: CGFloat = 0.5

    var body: some View {
        GeometryReader { geo in
            let width = max(1, geo.size.width)
            let height = max(1, geo.size.height)
            ZStack(alignment: .topLeading) {
                Image(nsImage: original)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(width: width, height: height)
                Image(nsImage: result)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(width: width, height: height)
                    .mask(alignment: .leading) {
                        Rectangle().frame(width: width * split)
                    }
                // Divider line at the split position.
                Rectangle()
                    .fill(.white)
                    .frame(width: 2, height: height)
                    .shadow(radius: 2)
                    .position(x: width * split, y: height / 2)
                    .allowsHitTesting(false)
                // Round grab handle, positioned (not offset) so its center is
                // exactly on the divider. Non-interactive: the layer below
                // handles the drag, so clicking the circle always works.
                Circle()
                    .fill(.white)
                    .frame(width: 30, height: 30)
                    .overlay(
                        Image(systemName: "arrow.left.and.right")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(.black)
                    )
                    .shadow(radius: 3)
                    .position(x: width * split, y: height / 2)
                    .allowsHitTesting(false)
                // Full-size transparent drag surface above everything.
                Color.clear
                    .frame(width: width, height: height)
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: 0, coordinateSpace: .local)
                            .onChanged { value in
                                split = min(1, max(0, value.location.x / width))
                            }
                    )
            }
            .frame(width: width, height: height)
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .help("Click or drag left and right to compare the original with the model result.")
    }
}
