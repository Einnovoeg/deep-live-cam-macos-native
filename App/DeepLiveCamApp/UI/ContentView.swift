import DeepLiveCamCore
import SwiftUI
import UniformTypeIdentifiers

/// Shared engine cache used by image/GIF jobs and live mode.
@available(macOS 15, *)
extension EngineCache {
    static let shared = EngineCache()
}

/// Liquid-Glass panel: native `glassEffect` on macOS 26+, material fallback below.
@available(macOS 15, *)
extension View {
    @ViewBuilder func glassPanel(cornerRadius: CGFloat = 14) -> some View {
        if #available(macOS 26, *) {
            self.glassEffect(.regular, in: RoundedRectangle(cornerRadius: cornerRadius))
        } else {
            self.background(.thinMaterial, in: RoundedRectangle(cornerRadius: cornerRadius))
        }
    }
}

@available(macOS 15, *)
enum TargetMode: String, CaseIterable, Identifiable {
    case live, image, video, batch
    var id: String { rawValue }
    var title: String {
        switch self {
        case .live: return "Camera"
        case .image: return "Image"
        case .video: return "Video"
        case .batch: return "Batch"
        }
    }
    var icon: String {
        switch self {
        case .live: return "video"
        case .image: return "photo"
        case .video: return "film"
        case .batch: return "photo.stack"
        }
    }
}

@available(macOS 15, *)
enum SwapJobError: LocalizedError {
    case noModels
    public var errorDescription: String? {
        "Swap models not found — see Models."
    }
}
@available(macOS 15, *)
struct ModeButton: View {
    let mode: TargetMode
    @Binding var current: TargetMode

    var body: some View {
        Button {
            current = mode
        } label: {
            Label(mode.title, systemImage: mode.icon)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 5)
                .background(
                    mode == current ? Color.accentColor.opacity(0.22) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
        .controlSize(.regular)
        .help("Switch to \(mode.title) mode.")
    }
}
@available(macOS 15, *)
enum JobState: Equatable {
    case idle
    case working(progress: Double, label: String)
    case done(message: String)
    case failed(message: String)
}

/// Main window — same capabilities as the Python app: source face, live camera,
/// image and video targets, enhancement + video options, model management.
@available(macOS 15, *)
struct ContentView: View {
    /// Opens the Model Manager as soon as the window appears (`--models`).
    var openModelManagerAtLaunch = false

    @State private var feed = CameraFeed()
    @State private var settings = SwapSettingsViewModel()
    @State private var mode: TargetMode = .live

    @State private var sourceURL: URL?
    @State private var sourceImage: NSImage?
    @State private var sourceCropImage: NSImage?
    @State private var sourceCG: CGImage?
    @State private var sourceFaceCount = 0
    @State private var sourceStatus = "No source face selected."

    @State private var targetURL: URL?
    @State private var targetImage: NSImage?
    @State private var resultImage: NSImage?
    @State private var outputURL: URL?
    /// Faces detected in the target preview (Vision normalized, origin lower-left).
    @State private var targetFaces: [CGRect] = []
    /// Face clicked in the target preview (index into `targetFaces`). Nil uses
    /// the largest face, or every face when "Process every face" is on.
    @State private var pickedFaceIndex: Int?
    /// Token that drops stale async face detection results for an old target.
    @State private var targetAnalysisID = UUID()
    /// Batch queue: target photos, GIFs and videos picked one by one or from a folder.
    @State private var batchTargets: [URL] = []
    /// When on, Add folder scans subfolders too (off keeps the direct folder only).
    @State private var includeSubfolders = false
    /// Files saved by the latest finished batch run (for "Show in Finder").
    @State private var batchResults: [URL] = []

    @State private var job: JobState = .idle
    @State private var jobTask: Task<Void, Never>?
    @State private var videoProcessor: VideoProcessor?
    /// Time-remaining estimate for the running job (see `ProgressETA`).
    @State private var eta = ProgressETA()
    @State private var etaText: String?

    @State private var modelStatus = ""
    @State private var missingCount = 0
    @State private var showModelManager = false
    @State private var enhancerPick = ModelSelection.enhancerModel ?? ""
    @State private var enhancerOptions: [CatalogEntry] = []
    @State private var swapperPick = ModelSelection.swapModel ?? ""
    @State private var swapperOptions: [CatalogEntry] = []
    /// Companion files (e.g. CSCS ArcFace + adapter) missing for the picked swapper.
    @State private var missingCompanions: [CatalogEntry] = []
    /// Selected swap, its CSCS companion files, enhancer or upscaler files
    /// that failed the startup size / SHA-256 check. Shown as a red
    /// download-again warning.
    @State private var selectedModelProblems: [SelectedModelProblem] = []
    /// Token that drops a stale startup check when the selection changes.
    @State private var selectedModelCheckID = UUID()
    /// Debounced background task for the selected-model check.
    @State private var selectedModelCheckTask: Task<Void, Never>?
    /// True after the first model refresh; guards picker writers from
    /// erasing saved picks before the option lists are filled.
    @State private var modelsLoaded = false
    /// Identifies the current batch run so a stale cancelled task cannot
    /// overwrite the state of a newer run.
    @State private var batchRunID = UUID()
    @State private var showComparison = false
    /// Background worker for async live mode (upstream 2.2 AsyncLiveSwapper).
    @State private var asyncSwapper: AsyncLiveSwapper?

    var body: some View {
        NavigationSplitView {
            Form {
                Section("Mode") {
                    // Two columns keep all four mode buttons readable in the
                    // narrow sidebar.
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 8),
                                        GridItem(.flexible(), spacing: 8)],
                              spacing: 6) {
                        ForEach(TargetMode.allCases) { item in
                            ModeButton(mode: item, current: $mode)
                        }
                    }
                    .disabled(isWorking)
                }
                Section("Source face") {
                    HStack(spacing: 12) {
                        sourceThumbnail
                        if let crop = sourceCropImage {
                            VStack(spacing: 2) {
                                Image(nsImage: crop)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: 56, height: 56)
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                Text("in use")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                Button("Choose source face…", action: chooseSourceFace)
                                    .help("Pick a photo with the face to swap.")
                                if sourceImage != nil {
                                    Button("Remove") {
                                        setSource(nil, nil, nil, 0, "No source face selected.")
                                    }
                                    .help("Clear the source face and its result.")
                                }
                            }
                            Text(sourceStatus)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Section("Enhancement") {
                    Picker("Enhancer", selection: $enhancerPick) {
                        Text("None").tag("")
                        ForEach(enhancerOptions, id: \.id) { entry in
                            Text(entry.name).tag(entry.name)
                        }
                    }
                    .onChange(of: enhancerPick) { _, value in
                        // Ignore picker writes that arrive before the model
                        // lists load, so a saved enhancer is not erased on
                        // launch/re-render. A loaded list can still clear a
                        // stale pick to None.
                        guard modelsLoaded else { return }
                        ModelSelection.enhancerModel = value.isEmpty ? nil : value
                        checkSelectedModels()
                    }
                    .help("Choose which installed face-enhancement model sharpens the swapped face.")
                    Text("Install more enhancers from the Model Manager.")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                Section("Options") {
                    Toggle("Process every face", isOn: $settings.manyFaces)
                        .help("Swap every detected face. When off, click a face in the target preview to swap only that face; otherwise the largest face is used.")
                    Toggle("Mouth mask", isOn: $settings.mouthMask)
                        .help("Keep the target's original mouth region for natural mouth movement.")
                    Picker("Face mask", selection: $settings.faceMask) {
                        ForEach(FaceMask.allCases) { mask in
                            Text(mask.title).tag(mask)
                        }
                    }
                    .onChange(of: settings.faceMask) { _, value in
                        guard modelsLoaded else { return }
                        ModelSelection.faceMask = value
                        checkSelectedModels()
                    }
                    .help("Choose a segmentation mask for cleaner edges. XSeg keeps hair, hands and glasses in front of the face. MODNet keeps the background outside the person's outline. Download either mask in the Model Manager.")
                    Text(settings.faceMask == .none
                         ? "Optional: download XSeg or MODNet in the Model Manager."
                         : settings.faceMask.detail)
                        .font(.caption2).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Slider(value: Binding(get: { settings.opacity }, set: { settings.opacity = $0 }),
                           in: 0...1) { Text("Opacity") }
                        .help("Blend the swapped face with the original. 1.0 is fully swapped.")
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text("Forehead (keep original)")
                            Spacer()
                            Text("\(Int(settings.foreheadPercent))%")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $settings.foreheadPercent, in: 0...100, step: 1)
                            .help("Move right to keep more of the original hairline and forehead. "
                                  + "0% swaps the full forehead, 100% fades in at the eyebrows.")
                    }
                    if mode == .live {
                        Toggle("Async live swap", isOn: $settings.liveAsyncSwap)
                            .help("Run the swap model off the camera loop so the preview "
                                  + "stays responsive on slower hardware.")
                    }
                }
                if mode == .video {
                    Section("Video") {
                        Toggle("Keep audio", isOn: $settings.keepAudio)
                            .help("Keep the target video's original audio in the saved video.")
                        Toggle("Keep frame rate", isOn: $settings.keepFPS)
                            .help("Use the target video's own frame rate for the saved video.")
                        Picker("Format", selection: $settings.useHEVC) {
                            Text("H.264").tag(false)
                            Text("HEVC").tag(true)
                        }
                        .help("Choose H.264 for compatibility or HEVC for smaller files.")
                        Slider(value: $settings.videoBitrateMbps, in: 4...30, step: 1) {
                            Text("Quality")
                        }
                        .help("Set the video bit rate. Higher is better quality and larger files.")
                        Text("\(Int(settings.videoBitrateMbps)) Mbps")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Section("Models") {
                    Text(modelStatus).font(.caption).foregroundStyle(.secondary)
                    if !selectedModelProblems.isEmpty {
                        Label(selectedModelSidebarWarning,
                              systemImage: "exclamationmark.triangle.fill")
                            .font(.caption2)
                            .foregroundStyle(.red)
                            .help(selectedModelProblems.map(\.text).joined(separator: "\n"))
                    }
                    Picker("Swapper", selection: $swapperPick) {
                        Text("Auto (best installed)").tag("")
                        ForEach(swapperOptions, id: \.id) { entry in
                            Text(entry.name).tag(entry.name)
                        }
                    }
                    .onChange(of: swapperPick) { _, value in
                        // Same guard as the enhancer picker: ignore writes
                        // before the model lists are loaded.
                        guard modelsLoaded else { return }
                        ModelSelection.swapModel = value.isEmpty ? nil : value
                        missingCompanions = value.isEmpty
                            ? [] : InstalledModels.missingCompanions(for: value)
                        checkSelectedModels()
                    }
                    .help("Choose which installed face-swap model the pipeline uses.")
                    if !missingCompanions.isEmpty {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.caption2).foregroundStyle(.orange)
                            Text("Also needs: \(missingCompanions.map(\.name).joined(separator: ", "))")
                                .font(.caption2).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            Button("Install") { showModelManager = true }
                                .controlSize(.small)
                                .help("Open the Model Manager to download the missing companion files.")
                        }
                    }
                    Text("Swap: \(ModelSelection.swapModel ?? "auto") · "
                         + "Enhancer: \(ModelSelection.enhancerModel ?? "none")")
                        .font(.caption2).foregroundStyle(.secondary).lineLimit(2)
                    HStack(spacing: 8) {
                        Button("Manage models…") { showModelManager = true }
                            .help("Open the Model Manager to download, remove, and pick models.")
                        if missingCount > 0 {
                            Button("\(missingCount) required missing")
                                { showModelManager = true }
                                .help("Some required models are missing. Open the Model Manager to download them.")
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .navigationTitle("Deep Live Cam")
            .navigationSplitViewColumnWidth(min: 300, ideal: 340, max: 400)
        } detail: {
            VStack(spacing: 12) {
                if !selectedModelProblems.isEmpty { selectedModelWarning }
                previewArea
                jobStatusView
                actionBar
            }
            .padding(16)
        }
        .onAppear {
            AppLog.line("launch: \(InstalledModels.summary())")
            refreshModels()
            // Check the selected swap, its CSCS companion files, enhancer
            // and upscaler against their SHA-256 at startup, not only when
            // the Model Manager opens.
            checkSelectedModels()
            if openModelManagerAtLaunch { showModelManager = true }
        }
        .onChange(of: mode) { _, _ in resetTarget() }
        .onChange(of: settings.manyFaces) { _, all in
            // "Process every face" and a picked single face are exclusive:
            // turning the toggle on clears the pick and swaps all faces.
            if all { pickedFaceIndex = nil }
        }
        .sheet(isPresented: $showModelManager, onDismiss: {
            refreshModels()
            checkSelectedModels()
        }) {
            ModelManagerView(initialCategory: selectedModelManagerCategory)
        }
        .sheet(isPresented: $showComparison) {
            if let targetImage, let sourceCG, let targetURL,
               let targetCG = bakedCGImage(from: targetImage) {
                ComparisonView(viewModel: ComparisonViewModel(
                    sourceCG: sourceCG, targetCG: targetCG, originalImage: targetImage,
                    targetURL: targetURL,
                    settings: currentSnapshot,
                    availableModels: swapperOptions.map(\.name)))
            } else {
                Text("Choose a source face and a target image first.")
                    .padding(24)
            }
        }
    }

    /// Saved files that the current preview or status stands for. "Show in
    /// Finder" is offered only for these files, so it never points at an
    /// earlier result: choosing a new target or source face clears them.
    private var shownResultURLs: [URL] {
        guard !isWorking else { return [] }
        switch mode {
        case .live:
            return []
        case .image:
            // The preview shows a result only while `resultImage` is set.
            guard let outputURL, resultImage != nil else { return [] }
            return [outputURL]
        case .video:
            // The preview shows "Saved: <file>" only when the job is done.
            guard let outputURL, case .done = job else { return [] }
            return [outputURL]
        case .batch:
            // The batch list shows the saved count only for a finished batch.
            guard case .done = job, !batchResults.isEmpty else { return [] }
            return batchResults
        }
    }

    /// Animated GIF for the preview when the target or result is a GIF.
    private var previewGIFURL: URL? {
        if resultImage != nil {
            guard let outputURL,
                  outputURL.pathExtension.lowercased() == "gif" else { return nil }
            return outputURL
        }
        guard let targetURL,
              targetURL.pathExtension.lowercased() == "gif" else { return nil }
        return targetURL
    }

    // MARK: - Face picking

    /// Normalized top-left click point for the face picked in the preview.
    /// Still images match the point once; videos and GIFs use it only on the
    /// first frame to lock identity, then follow the same person across
    /// frames. Nil while "Process every face" is on, outside image/video
    /// modes, or when no face was picked.
    private var pickedFacePick: FacePick? {
        guard mode == .image || mode == .video, !settings.manyFaces,
              let index = pickedFaceIndex, targetFaces.indices.contains(index) else {
            return nil
        }
        let box = targetFaces[index] // Vision normalized, origin lower-left
        return FacePick(x: Float(box.midX), y: Float(1 - box.midY))
    }

    /// Settings snapshot with the picked face attached. Jobs and the
    /// Comparison Matrix use this so the engine swaps the face clicked in the
    /// target preview. Batch and live mode do not use a target pick.
    private var currentSnapshot: SwapSettings {
        var snap = settings.snapshot
        snap.facePick = pickedFacePick
        return snap
    }

    /// Instruction pill shown over a multi-face target preview.
    private var facePickHint: String? {
        guard targetFaces.count > 1, mode == .image || mode == .video else { return nil }
        if settings.manyFaces {
            return "Swapping every face — click one face to swap only that face."
        }
        if let index = pickedFaceIndex, targetFaces.indices.contains(index) {
            return "Swapping face \(index + 1) of \(targetFaces.count) — click it again to use the largest face."
        }
        return "\(targetFaces.count) faces — click the face you want to swap."
    }

    /// Detect faces in a target preview frame off the main thread. The token
    /// drops the result if another target was chosen before detection ends.
    private func analyzeTargetFaces(_ cg: CGImage) {
        let token = UUID()
        targetAnalysisID = token
        targetFaces = []
        pickedFaceIndex = nil
        Task.detached(priority: .utility) {
            // Left-to-right order makes the box numbers read naturally.
            let faces = ((try? FaceDetectionService().detect(in: cg))?
                .map(\.boundingBox) ?? []).sorted { $0.minX < $1.minX }
            await MainActor.run {
                guard self.targetAnalysisID == token else { return }
                self.targetFaces = faces
                AppLog.line("target preview: \(faces.count) face(s) detected")
            }
        }
    }

    /// Pick (or unpick) the face clicked in the target preview. Clicking the
    /// selected face again goes back to the automatic choice (largest face);
    /// clicking a face while "Process every face" is on switches to only that
    /// face. A new pick clears the old result so the preview shows the target.
    private func pickFace(_ index: Int) {
        guard !isWorking, mode == .image || mode == .video,
              targetFaces.indices.contains(index) else { return }
        if settings.manyFaces { settings.manyFaces = false }
        pickedFaceIndex = pickedFaceIndex == index ? nil : index
        if resultImage != nil || outputURL != nil {
            resultImage = nil
            outputURL = nil
        }
        if case .done = job { job = .idle }
        let choice = pickedFaceIndex.map { "face \($0 + 1) of \(targetFaces.count)" }
            ?? "auto (largest or all)"
        AppLog.line("face pick: \(choice)")
    }

    // MARK: - Preview

    @ViewBuilder
    private var previewArea: some View {
        switch mode {
        case .live:
            CameraPreview(frame: feed.frame, faces: feed.faces, cameraOn: feed.running)
                .frame(minWidth: 480, minHeight: 270)
                .glassPanel()
        case .image:
            if let shown = resultImage ?? targetImage {
                TargetFacePreview(image: shown, gifURL: previewGIFURL,
                                  faces: targetFaces, pickedIndex: pickedFaceIndex,
                                  interactive: !isWorking && targetFaces.count > 1,
                                  hint: facePickHint, onPick: pickFace)
            } else {
                emptyPreview(icon: "photo", text: "Choose a target image to begin.")
            }
        case .video:
            if let url = targetURL {
                if let poster = targetImage {
                    TargetFacePreview(image: poster, faces: targetFaces,
                                      pickedIndex: pickedFaceIndex,
                                      interactive: !isWorking && targetFaces.count > 1,
                                      hint: facePickHint, onPick: pickFace)
                        .overlay(alignment: .topLeading) {
                            Text(url.lastPathComponent)
                                .font(.caption2)
                                .foregroundStyle(.white)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(.black.opacity(0.58), in: Capsule())
                                .padding(10)
                                .help(url.path)
                        }
                } else {
                    VStack(spacing: 6) {
                        Image(systemName: "film")
                            .font(.system(size: 44))
                            .foregroundStyle(.secondary)
                        Text(url.lastPathComponent).font(.headline)
                        if let outputURL, case .done = job {
                            Text("Saved: \(outputURL.lastPathComponent)")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .frame(minWidth: 480, minHeight: 270)
                    .glassPanel()
                }
            } else {
                emptyPreview(icon: "film", text: "Choose a target video to begin.")
            }
        case .batch:
            if batchTargets.isEmpty {
                emptyPreview(icon: "photo.stack",
                             text: "Add photos, GIFs, videos or a folder to begin.")
            } else {
                batchPreview
            }
        }
    }

    /// Batch preview: the queue of target files in the order they will run.
    private var batchPreview: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "photo.stack").foregroundStyle(.secondary)
                Text(batchTargets.count == 1
                     ? "1 file in the batch"
                     : "\(batchTargets.count) files in the batch")
                    .font(.headline)
                Spacer()
                if !batchResults.isEmpty, !isWorking {
                    Text("\(batchResults.count) saved")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(batchTargets.enumerated()), id: \.element) { item in
                        let url = item.element
                        HStack(spacing: 6) {
                            Text("\(item.offset + 1).")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Image(systemName: BatchImages.isVideo(url) ? "video"
                                  : (GIFProcessor.isGIF(url) ? "film" : "photo"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Text(url.lastPathComponent)
                                .font(.callout)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 0)
                        }
                        .help(url.path)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(16)
        .frame(minWidth: 480, minHeight: 270, maxHeight: 560, alignment: .topLeading)
        .glassPanel()
    }

    private func emptyPreview(icon: String, text: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon).font(.system(size: 44)).foregroundStyle(.secondary)
            Text(text).foregroundStyle(.secondary)
        }
        .frame(minWidth: 480, minHeight: 270)
        .glassPanel()
    }

    // MARK: - Status + actions

    @ViewBuilder
    private var jobStatusView: some View {
        switch job {
        case .idle:
            Text(mode == .live ? feed.status : sourceStatus)
                .font(.caption).foregroundStyle(.secondary)
        case .working(let progress, let label):
            ProgressView(value: progress) {
                HStack(spacing: 10) {
                    Text(label).font(.caption)
                    Spacer(minLength: 8)
                    if let etaText {
                        Text(etaText)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: 420)
            }
            .frame(maxWidth: 420)
        case .done(let message):
            Text(message).font(.caption).foregroundStyle(.secondary)
        case .failed(let message):
            Text(message).font(.caption).foregroundStyle(.red)
        }
    }

    private var isWorking: Bool {
        if case .working = job { return true }
        return false
    }

    @ViewBuilder
    private var actionBar: some View {
        HStack(spacing: 10) {
            switch mode {
            case .live:
                Button(feed.running ? "Stop" : "Start Live") {
                    feed.running ? stopLive() : startLive()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(sourceCG == nil && !feed.running)
                .help(feed.running ? "Stop the live camera swap."
                      : "Start the live camera swap with the chosen source face.")
            case .image:
                Button("Choose target image…", action: chooseTargetImage)
                    .disabled(isWorking)
                    .help("Pick a target photo or animated GIF.")
                if targetURL != nil, sourceURL != nil {
                    Button {
                        swapSourceAndTarget()
                    } label: {
                        Label("Swap source & target", systemImage: "arrow.left.arrow.right")
                    }
                    .help("Exchange the source face and the target image.")
                    .disabled(isWorking)
                }
                if targetURL != nil {
                    Button("Remove") { resetTarget() }
                        .disabled(isWorking)
                        .help("Clear the target image and its result.")
                }
                Button("Swap Image") { runImageJob() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(targetURL == nil || sourceCG == nil || isWorking)
                    .help("Swap the source face onto the target photo or GIF (only the face picked in the preview when one is picked).")
                Button {
                    showComparison = true
                } label: {
                    Label("Compare models…", systemImage: "square.grid.2x2")
                }
                .disabled(targetURL == nil || sourceCG == nil || isWorking)
                .help("Run this image through several installed models and compare the results in a grid.")
                if isWorking { Button("Cancel", action: cancelJob).help("Stop the current job.") }
            case .video:
                Button("Choose target video…", action: chooseTargetVideo)
                    .disabled(isWorking)
                    .help("Pick a target video file.")
                if targetURL != nil {
                    Button("Remove") { resetTarget() }
                        .disabled(isWorking)
                        .help("Clear the target video and its result.")
                }
                Button("Swap Video") { runVideoJob() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(targetURL == nil || sourceCG == nil || isWorking)
                    .help("Swap the source face onto every frame of the target video (only the face picked in the preview when one is picked).")
                if isWorking { Button("Cancel", action: cancelJob).help("Stop the current job.") }
            case .batch:
                Button("Add files…", action: chooseBatchImages)
                    .disabled(isWorking)
                    .help("Pick one or more target photos, GIFs or videos for the batch.")
                Button("Add folder…", action: chooseBatchFolder)
                    .disabled(isWorking)
                    .help(includeSubfolders
                          ? "Add supported photos, GIFs and videos in this folder and all its subfolders. Files with `_swapped_` in the name are skipped."
                          : "Add supported photos, GIFs and videos directly in this folder. Turn on Include subfolders to scan subfolders too. Files with `_swapped_` in the name are skipped.")
                Toggle("Include subfolders", isOn: $includeSubfolders)
                    .toggleStyle(.checkbox)
                    .disabled(isWorking)
                    .help("When on, Add folder scans every subfolder inside the chosen folder and adds supported photos, GIFs and videos from all levels.")
                if !batchTargets.isEmpty {
                    Button("Clear") { resetTarget() }
                        .disabled(isWorking)
                        .help("Remove all targets from the batch.")
                }
                Button("Swap Files") { runBatchJob() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(batchTargets.isEmpty || sourceCG == nil || isWorking)
                    .help("Swap the source face onto every photo, GIF and video in the batch "
                          + "with the current swapper, enhancer, upscaler, and options. "
                          + "GIFs and videos are not upscaled.")
                if isWorking { Button("Cancel", action: cancelJob)
                    .help("Stop the batch after the current step.") }
            }
            let resultURLs = shownResultURLs
            if !resultURLs.isEmpty {
                Button("Show in Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting(resultURLs)
                }
                .help(resultURLs.count > 1
                      ? "Reveal the saved results in Finder."
                      : "Reveal this result in Finder.")
            }
        }
    }

    private var sourceThumbnail: some View {
        Group {
            if let sourceImage {
                Image(nsImage: sourceImage)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: "person.crop.square")
                    .font(.system(size: 32))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 72, height: 72)
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .glassPanel(cornerRadius: 10)
    }

    // MARK: - Source

    private func chooseSourceFace() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .bmp, .heic]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Select a source face image"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        loadSourceFace(from: url)
    }

    private func loadSourceFace(from url: URL) {
        guard let image = NSImage(contentsOf: url),
              let cg = bakedCGImage(from: image) else {
            setSource(nil, nil, nil, 0, "Couldn't read that file.")
            return
        }
        sourceURL = url
        AppLog.line("source: \(url.lastPathComponent) baked \(cg.width)x\(cg.height)")
        // Thumbnail from the same baked pixels the pipeline uses.
        let thumb = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        let faces: [FaceDetectionService.DetectedFace]
        do {
            faces = try FaceDetectionService().detect(in: cg)
        } catch {
            setSource(nil, nil, url, 0, "Detection failed.")
            return
        }
        let count = faces.count
        setSource(thumb, cg, url, count, count == 0
            ? "No face found — pick another image."
            : count == 1 ? "1 face detected." : "\(count) faces detected.")
        // Attribute estimate (genderage model) off the main thread.
        if let box = faces.max(by: {
            $0.boundingBox.width * $0.boundingBox.height <
            $1.boundingBox.width * $1.boundingBox.height
        })?.boundingBox {
            Task.detached(priority: .utility) {
                guard let est = GenderAge.estimate(
                    cgImage: cg, bbox: box,
                    insightDir: InstalledModels.insightfaceDir()) else { return }
                let base = count == 1 ? "1 face detected." : "\(count) faces detected."
                Task { @MainActor in
                    // Only apply if the user hasn't picked another source meanwhile.
                    if self.sourceCG === cg {
                        self.sourceStatus = "\(base) \(est.label) (est.)"
                    }
                }
            }
        }
    }

    private func setSource(_ image: NSImage?, _ cg: CGImage?, _ url: URL?,
                           _ count: Int, _ status: String) {
        sourceImage = image
        sourceCG = cg
        sourceURL = url
        sourceCropImage = cg.flatMap { alignedFaceCropImage(from: $0) }
        sourceFaceCount = count
        sourceStatus = status
        resultImage = nil
        outputURL = nil
        batchResults = []
        if case .done = job { job = .idle }
    }

    /// Exchange the source face and the target image: the current target
    /// becomes the identity, and the current source becomes the picture it is
    /// swapped onto. Both pixels and file URLs move together, so the output
    /// name still follows the (new) target file.
    private func swapSourceAndTarget() {
        guard mode == .image,
              let newSourceURL = targetURL,
              let newSourceImage = targetImage,
              let newSourceCG = bakedCGImage(from: newSourceImage),
              let oldSourceURL = sourceURL,
              let oldSourceImage = sourceImage,
              let oldSourceCG = sourceCG else { return }
        // Target <- the face that was in use.
        targetURL = oldSourceURL
        targetImage = oldSourceImage
        resultImage = nil
        outputURL = nil
        job = .idle
        // Detect faces on the new target so they can be clicked in the preview.
        analyzeTargetFaces(oldSourceCG)
        // Source <- the picture that was the target (re-detects + re-crops).
        loadSourceFace(from: newSourceURL)
        AppLog.line("swap source & target: source=\(newSourceURL.lastPathComponent) "
            + "target=\(oldSourceURL.lastPathComponent) "
            + "(new target \(oldSourceCG.width)x\(oldSourceCG.height), "
            + "new source \(newSourceCG.width)x\(newSourceCG.height))")
    }

    // MARK: - Target (image / video file)

    private func chooseTargetImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .bmp, .heic, .gif]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Select a target image"
        guard panel.runModal() == .OK, let url = panel.url,
              let image = NSImage(contentsOf: url),
              let cg = bakedCGImage(from: image) else { return }
        targetURL = url
        targetImage = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        resultImage = nil
        outputURL = nil
        job = .idle
        analyzeTargetFaces(cg)
    }

    // MARK: - Job progress

    /// Advance the progress bar and its remaining-time estimate together.
    private func report(_ fraction: Double, _ label: String) {
        let now = ProcessInfo.processInfo.systemUptime
        eta.update(fraction: fraction, at: now)
        etaText = eta.label(at: now)
        job = .working(progress: fraction, label: label)
    }

    private func resetJobProgress() {
        eta = ProgressETA()
        etaText = nil
    }

    private func chooseTargetVideo() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.mpeg4Movie, .movie, .video]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Select a target video"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        targetURL = url
        targetImage = nil
        resultImage = nil
        outputURL = nil
        job = .idle
        targetFaces = []
        pickedFaceIndex = nil
        let token = UUID()
        targetAnalysisID = token
        // Decode the first display-oriented frame for the poster preview and
        // detect its faces, so the user can click the face to swap.
        Task.detached(priority: .utility) {
            guard let frame = await videoFirstFrame(of: url) else { return }
            // Left-to-right order matches the still-photo preview boxes.
            let faces = ((try? FaceDetectionService().detect(in: frame))?
                .map(\.boundingBox) ?? []).sorted { $0.minX < $1.minX }
            await MainActor.run {
                guard self.mode == .video, self.targetURL == url,
                      self.targetAnalysisID == token else { return }
                self.targetImage = NSImage(cgImage: frame,
                                           size: NSSize(width: frame.width, height: frame.height))
                self.targetFaces = faces
                AppLog.line("video preview: poster \(frame.width)x\(frame.height), \(faces.count) face(s)")
            }
        }
    }

    private func resetTarget() {
        targetURL = nil
        targetImage = nil
        resultImage = nil
        outputURL = nil
        targetFaces = []
        pickedFaceIndex = nil
        targetAnalysisID = UUID()
        batchTargets = []
        batchResults = []
        batchRunID = UUID()
        job = .idle
        if mode != .live, feed.running { feed.stop() }
    }

    /// Reserve a free, model-tagged output path beside the target. The name
    /// has every model that made the file (swap, then enhancer, then upscaler)
    /// and a counter (`_2`, `_3`, …) when that name is already taken. The
    /// returned path is atomically created as an empty placeholder, so two
    /// jobs can never claim the same name; writers replace the placeholder
    /// once the result is complete (see `OutputNaming`).
    nonisolated private func reserveOutputFileURL(for target: URL, ext: String,
                                                  models: [String?]) throws -> URL {
        let base = OutputNaming.outputBaseName(targetName: target.lastPathComponent,
                                               models: models)
        return try OutputNaming.reserveUniqueURL(in: target.deletingLastPathComponent(),
                                                 baseName: base, fileExtension: ext)
    }

    // MARK: - Engine

    nonisolated private func makeEngine(settings snap: SwapSettings) -> SwapEngine? {
        guard let dir = InstalledModels.modelsDir() else { return nil }
        // Reuse warm ONNX/CoreML sessions for repeat jobs with the same
        // model and options (building an engine takes several seconds).
        return EngineCache.shared.engine(modelsDir: dir,
                                         insightDir: InstalledModels.insightfaceDir(),
                                         settings: snap)
    }

    // MARK: - Live

    private func startLive() {
        guard let sourceCG else { return }
        let snap = settings.snapshot
        feed.status = "Loading models…"
        AppLog.line("live: starting")
        // Session creation compiles CoreML graphs — keep it off the main thread.
        Task.detached(priority: .userInitiated) {
            guard let engine = self.makeEngine(settings: snap),
                  let embedding = try? engine.sourceEmbedding(from: sourceCG) else {
                AppLog.line("live: engine/embedding failed — preview only")
                Task { @MainActor in
                    self.feed.status = "Couldn't load swap models — preview only."
                    self.feed.processFrame = nil
                    self.feed.start()
                }
                return
            }
            let emb = embedding
            let label = engine.backendSummary
            AppLog.line("live: swapping (\(label)) async=\(snap.liveAsyncSwap)")
            if snap.liveAsyncSwap {
                // Upstream 2.2 async path: the camera loop only submits frames
                // and shows the newest completed swap, so preview stays smooth.
                let async = AsyncLiveSwapper(engine: engine, sourceEmbedding: emb)
                Task { @MainActor in
                    self.asyncSwapper?.close()
                    self.asyncSwapper = async
                    self.feed.processFrame = { [async] frame in
                        async.submit(frame)
                        return async.latest() ?? frame
                    }
                    self.feed.status = "Live — async swapping (\(label))"
                    self.feed.start()
                }
            } else {
                Task { @MainActor in
                    self.asyncSwapper?.close()
                    self.asyncSwapper = nil
                    self.feed.processFrame = { [engine] frame in
                        (try? engine.process(frame, sourceEmbedding: emb)) ?? frame
                    }
                    self.feed.status = "Live — swapping (\(label))"
                    self.feed.start()
                }
            }
        }
    }

    private func stopLive() {
        asyncSwapper?.close()
        asyncSwapper = nil
        feed.processFrame = nil
        feed.stop()
    }

    // MARK: - Image / video jobs

    private func runImageJob() {
        guard let targetURL else { return }
        if GIFProcessor.isGIF(targetURL) {
            runGIFJob(targetURL: targetURL)
            return
        }
        // Re-bake through NSImage so EXIF orientation matches the preview.
        guard let targetNS = NSImage(contentsOf: targetURL),
              let targetCG = bakedCGImage(from: targetNS),
              let sourceCG else { return }
        let snap = currentSnapshot
        resetJobProgress()
        report(0.05, "Loading models…")
        AppLog.line("image job: target=\(targetURL.lastPathComponent) baked \(targetCG.width)x\(targetCG.height)")
        // Detached: session creation compiles CoreML graphs and must stay
        // off the main thread. UI updates hop back via MainActor.
        jobTask = Task.detached(priority: .userInitiated) {
            do {
                guard let engine = self.makeEngine(settings: snap) else {
                    AppLog.line("image job: no engine (models missing?)")
                    throw SwapJobError.noModels
                }
                await MainActor.run { self.report(0.25, "Reading source face…") }
                let embedding = try engine.sourceEmbedding(from: sourceCG)
                await MainActor.run { self.report(0.45, "Swapping face…") }
                var output = try engine.process(targetCG, sourceEmbedding: embedding,
                                                facePick: snap.facePick)
                // Optional whole-image upscale (image output only). Runs in
                // small CPU tiles with progress so the app stays responsive
                // and Cancel stops between tiles.
                var appliedUpscaler: String?
                if let upscaler = snap.upscalerModel, !upscaler.isEmpty {
                    await MainActor.run { self.report(0.55, "Upscaling image…") }
                    let upscaled = try engine.upscale(output) { fraction in
                        Task { @MainActor in
                            if case .working = self.job {
                                self.report(0.55 + fraction * 0.3,
                                            "Upscaling image… \(Int(fraction * 100))%")
                            }
                        }
                    }
                    if let upscaled {
                        output = upscaled
                        appliedUpscaler = upscaler
                    } else {
                        AppLog.line("image job: upscaler \(upscaler) returned no image (kept un-upscaled)")
                    }
                }
                // A cancel during upscaling must not save a partial result.
                try Task.checkCancellation()
                // Model tags in pipeline order. The upscaler goes in the name
                // only when it really produced the pixels being saved.
                let models = engine.outputModelNames(upscalerApplied: appliedUpscaler)
                let outURL = try self.reserveOutputFileURL(for: targetURL, ext: "png",
                                                          models: models)
                do {
                    // Re-check after reserving so a cancel removes the empty
                    // placeholder instead of leaving a 0-byte file behind.
                    try Task.checkCancellation()
                    await MainActor.run { self.report(0.9, "Writing \(outURL.lastPathComponent)…") }
                    try writePNG(output, to: outURL)
                } catch {
                    try? FileManager.default.removeItem(at: outURL)
                    throw error
                }
                guard !Task.isCancelled else {
                    // A late cancel must not leave an unreported result behind.
                    try? FileManager.default.removeItem(at: outURL)
                    throw CancellationError()
                }
                await MainActor.run {
                    self.outputURL = outURL
                    self.resultImage = NSImage(contentsOf: outURL)
                    self.resetJobProgress()
                    self.job = .done(message: "Saved \(outURL.lastPathComponent)")
                }
                AppLog.line("image job: done \(outURL.lastPathComponent)")
            } catch is CancellationError {
                await MainActor.run { self.resetJobProgress(); self.job = .idle }
            } catch {
                AppLog.line("image job FAILED: \(error.localizedDescription)")
                await MainActor.run {
                    self.resetJobProgress()
                    self.job = .failed(message: error.localizedDescription)
                }
            }
        }
    }

    private func runVideoJob() {
        guard let targetURL, let sourceCG else { return }
        let snap = currentSnapshot
        let processor = VideoProcessor()
        videoProcessor = processor
        resetJobProgress()
        report(0, "Loading models…")
        AppLog.line("video job: target=\(targetURL.lastPathComponent)")
        jobTask = Task.detached(priority: .userInitiated) {
            var reservedURL: URL?
            do {
                guard let engine = self.makeEngine(settings: snap) else {
                    AppLog.line("video job: no engine (models missing?)")
                    throw SwapJobError.noModels
                }
                let embedding = try engine.sourceEmbedding(from: sourceCG)
                // `engine.settings` comes from the engine cache, which strips
                // the preview pick. Put the picked face back so video jobs
                // swap the face the user clicked and the identity tracker can
                // lock onto that person on the first frame.
                var videoSettings = engine.settings
                videoSettings.facePick = snap.facePick
                // Reserve a unique, model-tagged name beside the target. The
                // empty placeholder is replaced atomically when encoding ends;
                // the catch blocks remove it on error or cancel.
                let outURL = try self.reserveOutputFileURL(
                    for: targetURL, ext: "mp4", models: engine.outputModelNames())
                reservedURL = outURL
                let final = try await processor.process(
                    input: targetURL, output: outURL,
                    sourceEmbedding: embedding, engine: engine, settings: videoSettings
                ) { fraction in
                    Task { @MainActor in
                        if case .working = self.job {
                            self.report(fraction, "Swapping video… \(Int(fraction * 100))%")
                        }
                    }
                }
                guard !Task.isCancelled else {
                    // A late cancel removes the unreported result and its name.
                    try? FileManager.default.removeItem(at: outURL)
                    reservedURL = nil
                    throw CancellationError()
                }
                reservedURL = nil // the finished video now owns the path
                await MainActor.run {
                    self.outputURL = final
                    self.resetJobProgress()
                    self.job = .done(message: "Saved \(final.lastPathComponent)")
                }
                AppLog.line("video job: done \(final.lastPathComponent)")
            } catch is CancellationError {
                if let reservedURL { try? FileManager.default.removeItem(at: reservedURL) }
                await MainActor.run { self.resetJobProgress(); self.job = .idle }
            } catch {
                if let reservedURL { try? FileManager.default.removeItem(at: reservedURL) }
                AppLog.line("video job FAILED: \(error.localizedDescription)")
                await MainActor.run {
                    self.resetJobProgress()
                    self.job = .failed(message: error.localizedDescription)
                }
            }
            await MainActor.run { self.videoProcessor = nil }
        }
    }

    /// Animated GIF job: swap every frame and write a model-tagged, unique
    /// `<name>_swapped_<models>[_N].gif` beside the target.
    private func runGIFJob(targetURL: URL) {
        guard let sourceCG else { return }
        let snap = currentSnapshot
        resetJobProgress()
        report(0.02, "Loading models…")
        AppLog.line("gif job: target=\(targetURL.lastPathComponent)")
        jobTask = Task.detached(priority: .userInitiated) {
            var reservedURL: URL?
            do {
                guard let engine = self.makeEngine(settings: snap) else {
                    throw SwapJobError.noModels
                }
                await MainActor.run { self.report(0.08, "Reading source face…") }
                let embedding = try engine.sourceEmbedding(from: sourceCG)
                // Reserve a unique, model-tagged GIF name beside the target;
                // GIFProcessor replaces the placeholder after all frames encode.
                let targetOutURL = try self.reserveOutputFileURL(
                    for: targetURL, ext: "gif", models: engine.outputModelNames())
                reservedURL = targetOutURL
                let outURL = try GIFProcessor.process(
                    targetURL: targetURL, outputURL: targetOutURL,
                    sourceEmbedding: embedding, engine: engine,
                    facePick: snap.facePick
                ) { fraction in
                    Task { @MainActor in
                        if case .working = self.job {
                            self.report(0.1 + fraction * 0.85,
                                        "Swapping GIF frames… \(Int(fraction * 100))%")
                        }
                    }
                }
                guard !Task.isCancelled else {
                    // A late cancel removes the unreported result and its name.
                    try? FileManager.default.removeItem(at: outURL)
                    reservedURL = nil
                    throw CancellationError()
                }
                reservedURL = nil // the finished GIF now owns the path
                await MainActor.run {
                    self.outputURL = outURL
                    self.resultImage = NSImage(contentsOf: outURL)
                    self.resetJobProgress()
                    self.job = .done(message: "Saved \(outURL.lastPathComponent)")
                }
                AppLog.line("gif job: done \(outURL.lastPathComponent)")
            } catch is CancellationError {
                if let reservedURL { try? FileManager.default.removeItem(at: reservedURL) }
                await MainActor.run { self.resetJobProgress(); self.job = .idle }
            } catch {
                if let reservedURL { try? FileManager.default.removeItem(at: reservedURL) }
                AppLog.line("gif job FAILED: \(error.localizedDescription)")
                await MainActor.run {
                    self.resetJobProgress()
                    self.job = .failed(message: error.localizedDescription)
                }
            }
        }
    }

    private func cancelJob() {
        videoProcessor?.cancel()
        jobTask?.cancel()
        jobTask = nil
        resetJobProgress()
        job = .idle
    }

    // MARK: - Batch image job

    /// Pick several target photos, GIFs or videos at once and add them to the
    /// batch.
    private func chooseBatchImages() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .bmp, .heic, .gif,
                                     .mpeg4Movie, .movie, .video]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Select target photos, GIFs or videos"
        guard panel.runModal() == .OK else { return }
        addBatchTargets(panel.urls)
    }

    /// Add supported photos, GIFs and videos inside a chosen folder, except
    /// files whose names contain `_swapped_` (earlier app results). With
    /// Include subfolders on, every subfolder is scanned too.
    private func chooseBatchFolder() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = false
        panel.message = includeSubfolders
            ? "Select a folder (subfolders included)"
            : "Select a folder of target files"
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        let files = BatchImages.targetFiles(in: folder,
                                            includeSubfolders: includeSubfolders)
        guard !files.isEmpty else {
            batchResults = []
            let whereText = includeSubfolders
                ? "that folder or its subfolders" : "that folder"
            job = .failed(message: "No new target files in \(whereText) "
                          + "(files with `_swapped_` in the name are skipped).")
            return
        }
        addBatchTargets(files)
    }

    /// Add picked files to the batch queue, keeping the current order and
    /// skipping files that are already queued. Any earlier batch result is
    /// dropped so "Show in Finder" never points at an old run.
    private func addBatchTargets(_ urls: [URL]) {
        let merged = BatchImages.merge(existing: batchTargets, adding: urls)
        guard merged.count != batchTargets.count else { return }
        batchTargets = merged
        batchResults = []
        job = .idle
    }

    /// Swap every queued photo, GIF and video with the same source face,
    /// swapper, enhancer, and upscaler. Each file is saved beside its target
    /// with its own model-tagged name and save counter. A file that cannot be
    /// read or saved is logged and skipped; the rest of the batch still runs.
    /// Videos use the batch's video settings (audio, frame rate, codec,
    /// bitrate); GIFs and videos are not upscaled.
    private func runBatchJob() {
        guard let sourceCG, !batchTargets.isEmpty else { return }
        let targets = batchTargets
        let snap = settings.snapshot
        // Identifies this run so a cancelled or stale task cannot overwrite
        // the state of a newer batch run.
        let runID = UUID()
        batchRunID = runID
        resetJobProgress()
        report(0, "Loading models…")
        AppLog.line("batch job: \(targets.count) targets")
        jobTask = Task.detached(priority: .userInitiated) {
            var saved: [URL] = []
            var failedNames: [String] = []
            var firstFailure: String?
            do {
                guard let engine = self.makeEngine(settings: snap) else {
                    AppLog.line("batch job: no engine (models missing?)")
                    throw SwapJobError.noModels
                }
                await MainActor.run { self.report(0.02, "Reading source face…") }
                // One embedding for the whole batch: every target uses the
                // same source face.
                let embedding = try engine.sourceEmbedding(from: sourceCG)
                let total = Double(targets.count)
                for (index, target) in targets.enumerated() {
                    try Task.checkCancellation()
                    // Map this file's 0…1 progress onto the batch progress.
                    let base = Double(index) / total
                    let span = 1 / total
                    let prefix = "\(index + 1) of \(targets.count)"
                    let advance: @Sendable (Double, String) -> Void = { fraction, detail in
                        Task { @MainActor in
                            guard self.batchRunID == runID,
                                  case .working = self.job else { return }
                            self.report(base + fraction * span,
                                        "\(prefix): \(detail)")
                        }
                    }
                    do {
                        // Same pipeline, naming, and counter rules as a
                        // single image job (see BatchImageProcessor).
                        let outURL = try await BatchImageProcessor.process(
                            target: target, engine: engine,
                            sourceEmbedding: embedding, settings: snap,
                            onProgress: advance)
                        saved.append(outURL)
                        AppLog.line("batch job: saved \(outURL.lastPathComponent) "
                            + "(\(index + 1)/\(targets.count))")
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        failedNames.append(target.lastPathComponent)
                        if firstFailure == nil {
                            firstFailure = "\(target.lastPathComponent) — "
                                + error.localizedDescription
                        }
                        AppLog.line("batch job: FAILED \(target.lastPathComponent): "
                            + error.localizedDescription)
                    }
                }
                try Task.checkCancellation()
                let savedCount = saved.count
                let failedCount = failedNames.count
                let failure = firstFailure
                let failedList = failedNames.prefix(3).joined(separator: ", ")
                    + (failedNames.count > 3 ? ", …" : "")
                await MainActor.run {
                    // A newer run (or another mode) owns the UI now.
                    guard self.batchRunID == runID, self.mode == .batch else { return }
                    self.batchResults = saved
                    self.resetJobProgress()
                    if savedCount == 0 {
                        self.job = .failed(message: failure
                            ?? "No files were saved.")
                    } else if failedCount == 0 {
                        self.job = .done(message: savedCount == 1
                            ? "Saved 1 file."
                            : "Saved \(savedCount) files.")
                    } else if failedCount == 1, let failure {
                        self.job = .done(message:
                            "Saved \(savedCount) of \(targets.count) files. "
                            + "Failed: \(failure)")
                    } else {
                        self.job = .done(message:
                            "Saved \(savedCount) of \(targets.count) files. "
                            + "Failed: \(failedList).")
                    }
                }
                AppLog.line("batch job: done saved=\(savedCount) failed=\(failedCount)")
            } catch is CancellationError {
                let savedCount = saved.count
                await MainActor.run {
                    guard self.batchRunID == runID, self.mode == .batch else { return }
                    self.batchResults = saved
                    self.resetJobProgress()
                    self.job = savedCount == 0 ? .idle : .done(message:
                        "Stopped. Saved \(savedCount) of \(targets.count) files.")
                }
                AppLog.line("batch job: cancelled after \(savedCount) files")
            } catch {
                let savedCount = saved.count
                AppLog.line("batch job FAILED: \(error.localizedDescription)")
                await MainActor.run {
                    guard self.batchRunID == runID, self.mode == .batch else { return }
                    self.batchResults = saved
                    self.resetJobProgress()
                    self.job = savedCount == 0
                        ? .failed(message: error.localizedDescription)
                        : .done(message: "Saved \(savedCount) of \(targets.count) files. "
                            + "Stopped: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - Models

    private func refreshModels() {
        modelStatus = InstalledModels.summary()
        missingCount = InstalledModels.missingRequired().count
        enhancerPick = ModelSelection.enhancerModel ?? ""
        enhancerOptions = InstalledModels.status()
            .filter { $0.installed && $0.entry.category == .enhancer && $0.entry.isRunnable }
            .map(\.entry)
        swapperPick = ModelSelection.swapModel ?? ""
        swapperOptions = InstalledModels.status()
            .filter { $0.installed && $0.entry.category == .swap && $0.entry.isRunnable }
            .map(\.entry)
        settings.faceMask = ModelSelection.faceMask
        missingCompanions = swapperPick.isEmpty
            ? [] : InstalledModels.missingCompanions(for: swapperPick)
        modelsLoaded = true
    }

    /// Category the Model Manager should open on so the damaged selected or
    /// companion file's Download again row is visible immediately.
    private var selectedModelManagerCategory: ModelCategory {
        selectedModelProblems.first?.role.category ?? .swap
    }

    /// True when every startup problem is a CSCS companion file rather than a
    /// model the user picked directly.
    private var selectedModelProblemsAreCompanionsOnly: Bool {
        !selectedModelProblems.isEmpty
            && selectedModelProblems.allSatisfy { $0.role == .companion }
    }

    /// Sidebar warning text: companion-only problems name the companion file.
    private var selectedModelSidebarWarning: String {
        selectedModelProblemsAreCompanionsOnly
            ? "Companion file damaged — download it again."
            : "Selected model damaged — download it again."
    }

    /// Banner title that is accurate for companion-only problems too.
    private var selectedModelWarningTitle: String {
        let count = selectedModelProblems.count
        if selectedModelProblemsAreCompanionsOnly {
            return count == 1
                ? "A companion file for the selected swapper failed its check."
                : "\(count) companion files for the selected swapper failed their checks."
        }
        return count == 1
            ? "A selected model file failed its check."
            : "\(count) selected model files failed their checks."
    }

    /// Red warning above the preview when a selected model file or CSCS
    /// companion file failed the startup size / SHA-256 check. It shows the
    /// same clear download-again text as the Model Manager and opens the
    /// manager on that file's category.
    private var selectedModelWarning: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.title3)
                .foregroundStyle(.red)
            VStack(alignment: .leading, spacing: 3) {
                Text(selectedModelWarningTitle)
                    .font(.callout.weight(.semibold))
                ForEach(selectedModelProblems) { problem in
                    Text(problem.text)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(nil)
                        .multilineTextAlignment(.leading)
                        .textSelection(.enabled)
                }
            }
            Spacer(minLength: 8)
            Button("Open Model Manager…") { showModelManager = true }
                .help("Open the Model Manager and click Download again in the red row.")
        }
        .padding(10)
        .frame(maxWidth: 720, alignment: .leading)
        .background(Color.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.red.opacity(0.45), lineWidth: 1))
    }

    /// Hash the selected swap, its CSCS companion files, enhancer and
    /// upscaler files off the main thread. A 150 ms delay lets back-to-back
    /// triggers settle first; the token drops any result that belongs to an
    /// older selection.
    private func checkSelectedModels() {
        selectedModelCheckTask?.cancel()
        selectedModelProblems = []
        let token = UUID()
        selectedModelCheckID = token
        selectedModelCheckTask = Task.detached(priority: .utility) {
            try? await Task.sleep(for: .milliseconds(150))
            if Task.isCancelled { return }
            let result = ModelIntegrity.checkSelectedModels()
            if Task.isCancelled { return }
            await MainActor.run {
                guard self.selectedModelCheckID == token else { return }
                self.selectedModelProblems = result.problems
                if let summary = result.summary {
                    AppLog.line("selected model check: "
                        + summary.replacingOccurrences(of: "\n", with: " | "))
                } else {
                    AppLog.line("selected model check: selected model files OK")
                }
            }
        }
    }
}

/// NSImageView wrapper so animated GIFs actually animate in SwiftUI previews.
@available(macOS 15, *)
struct AnimatedImage: NSViewRepresentable {
    let url: URL

    final class Coordinator {
        var loadedURL: URL?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSImageView {
        let view = NSImageView()
        view.imageScaling = .scaleProportionallyUpOrDown
        view.animates = true
        view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        view.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        return view
    }

    func updateNSView(_ view: NSImageView, context: Context) {
        if context.coordinator.loadedURL != url {
            view.image = NSImage(contentsOf: url)
            view.animates = true
            context.coordinator.loadedURL = url
        }
    }
}

@available(macOS 15, *)
@Observable
final class SwapSettingsViewModel {
    var opacity: Float = 1.0
    var manyFaces = false
    var mouthMask = false
    var faceMask: FaceMask = .none
    var poissonBlend = false
    var enhancerGFPGAN = false
    var enhancerGPEN = false
    var enhancerGPEN256 = false
    /// 0 = full forehead swap; 100 = keep the original hairline/forehead.
    /// Maps to `forehead_height = (100 - percent) / 100` like upstream 2.2.
    var foreheadPercent: Double = 0
    var liveAsyncSwap = false
    var keepAudio = true
    var keepFPS = true
    var useHEVC = false
    var videoBitrateMbps = 12.0

    var snapshot: SwapSettings {
        // Persisted picks from the Model Manager win over the legacy toggles.
        ModelSelection.apply(to: SwapSettings(
            opacity: opacity, manyFaces: manyFaces, mouthMask: mouthMask,
            faceMask: faceMask,
            poissonBlend: poissonBlend,
            enhancerGFPGAN: enhancerGFPGAN, enhancerGPEN: enhancerGPEN,
            enhancerGPEN256: enhancerGPEN256,
            foreheadHeight: Float(1 - foreheadPercent / 100),
            liveAsyncSwap: liveAsyncSwap,
            keepAudio: keepAudio, keepFPS: keepFPS,
            useHEVC: useHEVC, videoBitrateMbps: videoBitrateMbps))
    }
}
