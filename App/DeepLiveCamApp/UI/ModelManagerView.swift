import AppKit
import DeepLiveCamCore
import SwiftUI

/// Backing state for the Model Manager sheet: catalog status, storage
/// locations, selection and download state.
@available(macOS 15, *)
@MainActor
@Observable
final class ModelManagerViewModel {
    var statuses: [InstalledModels.ModelStatus] = []
    var category: ModelCategory = .swap
    var search = ""
    var runnableOnly = false
    var selection: Set<String> = []

    var busy = false
    var progressText = ""
    var progressFraction = 0.0
    var etaText: String?
    var message: String?

    var modelsRootPath = ""
    var insightfaceRootPath = ""
    var storageSummary = ""
    var freeSpaceText = ""
    /// Measured on-disk usage of both roots (nil until the first refresh).
    var storage: InstalledModels.Storage?
    /// Result of the last HuggingFace update check, shown in the header.
    var updateReport: CatalogUpdateReport?
    var checkingUpdates = false
    var updateMessage: String?

    private var task: Task<Void, Never>?
    private var updateTask: Task<Void, Never>?
    private var eta = ProgressETA()

    var installedCount: Int { statuses.filter(\.installed).count }
    var selectedEntries: [CatalogEntry] {
        statuses.filter { selection.contains($0.entry.id) }.map(\.entry)
    }

    // MARK: - Sizes

    /// "2.2 GB · 12 files" for the models folder.
    var modelsSizeText: String {
        guard let storage else { return "—" }
        return "\(ModelCatalog.sizeText(storage.modelsBytes)) · \(storage.modelsFiles) files"
    }

    /// "342 MB · 6 files" for the InsightFace folder.
    var insightfaceSizeText: String {
        guard let storage else { return "—" }
        return "\(ModelCatalog.sizeText(storage.insightfaceBytes)) · \(storage.insightfaceFiles) files"
    }

    /// Whole-disk summary line: both roots, how much of it the catalog
    /// verifies, and free space on the models volume.
    var totalSizeText: String {
        guard let storage else { return "Measuring…" }
        return "On disk \(ModelCatalog.sizeText(storage.totalBytes)) in "
            + "\(storage.totalFiles) files · "
            + "\(ModelCatalog.sizeText(storage.catalogInstalledBytes)) catalog-verified · "
            + "\(freeSpaceText) free"
    }

    /// Catalog bytes already on disk for the category being listed.
    var categoryInstalledBytes: Int64 {
        statuses
            .filter { $0.installed && $0.entry.category == category }
            .reduce(Int64(0)) { $0 + $1.entry.size }
    }

    /// Bytes that still need downloading for the listed category.
    var categoryMissingBytes: Int64 {
        visibleStatuses.filter { !$0.installed }.reduce(Int64(0)) { $0 + $1.entry.size }
    }

    var categorySizeText: String {
        let shown = visibleStatuses.count
        return "\(shown) file(s) · \(ModelCatalog.sizeText(categoryInstalledBytes)) installed"
            + " · \(ModelCatalog.sizeText(categoryMissingBytes)) to download"
    }

    var visibleStatuses: [InstalledModels.ModelStatus] {
        statuses.filter { status in
            status.entry.category == category
                && (!runnableOnly || status.entry.isRunnable)
                && (search.isEmpty
                    || status.entry.name.localizedCaseInsensitiveContains(search)
                    || status.entry.summary.localizedCaseInsensitiveContains(search))
        }
    }

    // MARK: - Refresh

    func refresh() {
        statuses = InstalledModels.status()
        let usage = InstalledModels.storage()
        storage = usage
        modelsRootPath = ModelStore.modelsRoot().path
        insightfaceRootPath = ModelStore.insightfaceRoot().path
        storageSummary = InstalledModels.locationSummary()
        if let free = usage.freeBytes {
            freeSpaceText = ModelCatalog.sizeText(free)
        } else {
            freeSpaceText = "unknown"
        }
        // Drop selections for files that no longer exist.
        let ids = Set(statuses.map(\.entry.id))
        selection.formIntersection(ids)
        AppLog.line("model manager: \(statuses.count) catalog entries, "
            + "\(installedCount) installed, models=\(modelsRootPath), "
            + "insightface=\(insightfaceRootPath), free=\(freeSpaceText)")
    }

    // MARK: - Upstream model updates

    /// Ask the HuggingFace repository for its current file list and compare it
    /// to the bundled catalog. New models are listed with a Download button.
    func checkForUpdates() {
        guard !checkingUpdates else { return }
        checkingUpdates = true
        updateMessage = "Checking HuggingFace for model updates…"
        updateTask = Task {
            let report = await ModelCatalogUpdates.check()
            await MainActor.run {
                self.updateReport = report
                self.checkingUpdates = false
                if let error = report.error {
                    self.updateMessage = error
                } else if report.hasUpdates {
                    self.updateMessage = "Found \(report.newFiles.count) new file(s) and "
                        + "\(report.sizeChanges.count) size change(s) upstream."
                } else {
                    self.updateMessage = "Up to date — all \(report.remoteCount) upstream files are in the catalog."
                }
            }
        }
    }

    /// Download one newly discovered upstream file into the current roots.
    func downloadNew(_ file: RemoteModelFile) {
        guard let entry = file.entry else {
            updateMessage = "\(file.name) is not an ONNX model and cannot be downloaded here."
            return
        }
        download([entry])
    }

    // MARK: - Downloads

    func download(_ entries: [CatalogEntry]) {
        guard !entries.isEmpty, !busy else { return }
        let downloader = ModelDownloader()
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        busy = true
        message = nil
        progressFraction = 0
        progressText = "Starting…"
        eta = ProgressETA()
        etaText = nil
        task = Task {
            do {
                try await downloader.download(entries, modelsRoot: modelsRoot,
                                              insightfaceRoot: insightRoot) { progress in
                    Task { @MainActor in
                        self.progressFraction = progress.overallFraction
                        self.progressText = "\(progress.file) — "
                            + "\(progress.doneFiles + 1)/\(progress.totalFiles)"
                        self.noteETA(progress.overallFraction)
                    }
                }
                await MainActor.run {
                    self.finishDownload("Downloaded \(entries.count) file(s) — now "
                        + "\(ModelCatalog.sizeText(self.storage?.totalBytes ?? 0)) on disk.")
                }
            } catch is CancellationError {
                await MainActor.run { self.finishDownload("Download cancelled.") }
            } catch {
                await MainActor.run { self.finishDownload(error.localizedDescription) }
            }
        }
    }

    /// Record a progress reading and refresh the remaining-time text.
    private func noteETA(_ fraction: Double) {
        let now = ProcessInfo.processInfo.systemUptime
        eta.update(fraction: fraction, at: now)
        etaText = eta.label(at: now)
    }

    /// Clear the progress bar, re-measure the folders, then describe the
    /// outcome (the message is built after the refresh, so it can quote the
    /// new on-disk total).
    private func finishDownload(_ message: @autoclosure () -> String?) {
        busy = false
        progressText = ""
        eta = ProgressETA()
        etaText = nil
        refresh()
        self.message = message()
    }

    func downloadMissing() {
        download(InstalledModels.missing(runnableOnly: runnableOnly))
    }

    func downloadRequired() {
        download(ModelCatalog.requiredModels)
    }

    /// Companion files a swapper needs (CSCS: ArcFace model + identity adapter)
    /// that are not installed yet.
    func missingCompanions(for entry: CatalogEntry) -> [CatalogEntry] {
        InstalledModels.missingCompanions(for: entry.name)
    }

    /// Download the missing companion files for a swapper entry.
    func downloadCompanions(for entry: CatalogEntry) {
        let missing = missingCompanions(for: entry)
        guard !missing.isEmpty else { return }
        download(missing)
    }

    func cancel() {
        task?.cancel()
        task = nil
        busy = false
    }

    func remove(_ entry: CatalogEntry) {
        do {
            try ModelDownloader().remove(entry, modelsRoot: ModelStore.modelsRoot(),
                                         insightfaceRoot: ModelStore.insightfaceRoot())
            refresh()
        } catch {
            message = error.localizedDescription
        }
    }

    // MARK: - Storage location

    func chooseModelsFolder() {
        guard let url = Self.pickFolder(message: "Choose the folder that holds the "
            + "swap / enhancer models (you can pick an external drive).") else { return }
        ModelStore.customModelsRoot = url
        refresh()
    }

    func chooseInsightfaceFolder() {
        guard let url = Self.pickFolder(message: "Choose the InsightFace buffalo_l folder "
            + "(you can pick an external drive).") else { return }
        ModelStore.customInsightfaceRoot = url
        refresh()
    }

    func chooseSharedRoot() {
        guard let url = Self.pickFolder(message: "Choose one folder for everything — "
            + "models/ and insightface/buffalo_l/ are created inside it.") else { return }
        if !ModelStore.adoptSharedRoot(url) {
            message = "Couldn't create folders in \(url.path)."
        }
        refresh()
    }

    func useDefaults() {
        ModelStore.resetToDefaults()
        message = "Using the auto-detected locations."
        refresh()
    }

    func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    private static func pickFolder(message: String) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = "Use Folder"
        panel.message = message
        return panel.runModal() == .OK ? panel.url : nil
    }
}

/// Sheet listing the whole HuggingFace collection, with per-file download,
/// storage-location controls, and pickers for the models the pipeline uses.
@available(macOS 15, *)
struct ModelManagerView: View {
    @State private var model = ModelManagerViewModel()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            HSplitView {
                catalogList
                    .frame(minWidth: 460)
                enginePickers
                    .frame(minWidth: 300, idealWidth: 340)
            }
        }
        .frame(minWidth: 900, minHeight: 580)
        .onAppear { model.refresh() }
    }

    // MARK: - Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Model Manager", systemImage: "shippingbox")
                    .font(.title3.weight(.semibold))
                Spacer()
                Text("\(model.installedCount)/\(ModelCatalog.all.count) installed")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
                    .help("Close the Model Manager.")
            }
            storageBox
            updatesBox
            if model.busy {
                ProgressView(value: model.progressFraction) {
                    HStack(spacing: 10) {
                        Text(model.progressText).font(.caption)
                        Spacer(minLength: 8)
                        Text("\(Int(model.progressFraction * 100))%")
                            .font(.caption.monospacedDigit())
                        if let eta = model.etaText {
                            Text(eta)
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity)
                }
                Button("Cancel download") { model.cancel() }
                    .help("Stop the current model download.")
            } else if let message = model.message {
                Text(message).font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(14)
    }

    /// Live check against HuggingFace: lists models the repository has that
    /// the bundled catalog does not (or whose size changed), with a direct
    /// download button for each new `.onnx` file.
    private var updatesBox: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Label("Model updates", systemImage: "arrow.triangle.2.circlepath")
                    .font(.body.weight(.medium))
                Button(model.checkingUpdates ? "Checking…" : "Check for model updates") {
                    model.checkForUpdates()
                }
                .disabled(model.checkingUpdates || model.busy)
                .help("Ask HuggingFace whether new models were published or a catalog size changed.")
                if model.checkingUpdates { ProgressView().controlSize(.small) }
                Spacer()
                if let message = model.updateMessage {
                    Text(message)
                        .font(.caption).foregroundStyle(.secondary)
                        .lineLimit(2)
                }
            }
            if let report = model.updateReport, report.error == nil {
                ForEach(report.newFiles.prefix(8), id: \.path) { file in
                    HStack(spacing: 8) {
                        Image(systemName: "sparkles")
                            .font(.caption).foregroundStyle(.orange)
                        Text(file.path)
                            .font(.caption.monospaced())
                            .lineLimit(1).truncationMode(.middle)
                        Text(ModelCatalog.sizeText(file.size))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Spacer()
                        if file.entry != nil {
                            Button("Download") { model.downloadNew(file) }
                                .disabled(model.busy)
                                .help("Download \(file.name) from HuggingFace into the models folder.")
                        } else {
                            Text("not downloadable here")
                                .font(.caption2).foregroundStyle(.tertiary)
                        }
                    }
                }
                if report.newFiles.count > 8 {
                    Text("+ \(report.newFiles.count - 8) more new file(s)")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                ForEach(report.sizeChanges.prefix(4), id: \.self) { change in
                    Text("Size change: \(change)")
                        .font(.caption2).foregroundStyle(.orange)
                }
            }
        }
        .padding(10)
        .glassPanel()
    }

    /// One configured root: where it is, how much it holds, and whether it is
    /// the auto-detected default or a folder the user picked.
    private func rootRow(icon: String, label: String, path: String,
                         size: String, origin: String,
                         change: @escaping () -> Void) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                Text(label).font(.body.weight(.medium))
                Text(origin)
                    .font(.caption2)
                    .padding(.horizontal, 5).padding(.vertical, 1)
                    .background(origin == "Custom"
                                ? Color.accentColor.opacity(0.22)
                                : Color.gray.opacity(0.15),
                                in: Capsule())
                    .help(origin == "Custom"
                          ? "A folder you picked — the engine reads models from here."
                          : "Auto-detected. Change… points it somewhere else.")
                Spacer(minLength: 8)
                Text(size)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .help("Everything in this folder, measured on disk.")
                Button("Reveal") { model.reveal(path) }
                    .help("Show this folder in Finder.")
                Button("Change…", action: change)
                    .help("Pick a different folder for this model root.")
            }
            // The path gets its own line: it is long and worth reading whole.
            Text(path)
                .font(.caption.monospaced())
                .lineLimit(1).truncationMode(.middle)
                .foregroundStyle(.secondary)
                .help(path)
                .padding(.leading, 24)
        }
    }

    private var storageBox: some View {
        VStack(alignment: .leading, spacing: 6) {
            rootRow(icon: "externaldrive", label: "Models folder",
                    path: model.modelsRootPath, size: model.modelsSizeText,
                    origin: model.storage?.modelsOrigin ?? "Default",
                    change: model.chooseModelsFolder)
            rootRow(icon: "person.crop.circle", label: "InsightFace folder",
                    path: model.insightfaceRootPath, size: model.insightfaceSizeText,
                    origin: model.storage?.insightfaceOrigin ?? "Default",
                    change: model.chooseInsightfaceFolder)
            HStack(spacing: 10) {
                Button("Use one folder for everything…") { model.chooseSharedRoot() }
                    .help("Create models/ and insightface/buffalo_l/ inside one folder you pick.")
                Button("Pick a models folder…") { model.chooseModelsFolder() }
                    .help("Choose the folder that holds the swap, enhancer and upscaler models.")
                Button("Reset to defaults") { model.useDefaults() }
                    .help("Go back to auto-detected model folders.")
                Spacer()
                Text(model.totalSizeText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .disabled(model.busy)
            Text(model.storageSummary)
                .font(.caption2).foregroundStyle(.tertiary)
        }
        .padding(10)
        .glassPanel()
    }

    // MARK: - Catalog

    private var catalogList: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Picker("", selection: $model.category) {
                    ForEach(ModelCategory.allCases) { category in
                        Text(category.title).tag(category)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 180)
                TextField("Search", text: $model.search)
                    .textFieldStyle(.roundedBorder)
                Toggle("Runnable only", isOn: $model.runnableOnly)
                    .toggleStyle(.checkbox)
            }
            .padding(10)

            HStack(spacing: 8) {
                Button("Download selected (\(model.selection.count))") {
                    model.download(model.selectedEntries)
                }
                .disabled(model.selection.isEmpty || model.busy)
                .help("Download the checked files into the models folder.")
                Button("Download required") { model.downloadRequired() }
                    .disabled(model.busy)
                    .help("Download the minimum set needed for a face swap.")
                Button("Download all missing") { model.downloadMissing() }
                    .disabled(model.busy)
                    .help("Download every runnable file that is not installed yet.")
                Spacer()
                Text(ModelCategory.allCases.first { $0 == model.category }?.detail ?? "")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            .padding(.horizontal, 10)

            HStack(spacing: 8) {
                Text(model.categorySizeText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                Text("Folder total \(ModelCatalog.sizeText(model.storage?.totalBytes ?? 0)) · "
                     + "\(model.freeSpaceText) free")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 8)
            .help("Installed bytes for this category, and what the models folders "
                  + "occupy on disk in total.")

            List(model.visibleStatuses) { status in
                row(status)
            }
            .listStyle(.inset)
        }
    }

    private func row(_ status: InstalledModels.ModelStatus) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Toggle("", isOn: Binding(
                get: { model.selection.contains(status.entry.id) },
                set: { on in
                    if on { model.selection.insert(status.entry.id) }
                    else { model.selection.remove(status.entry.id) }
                }))
                .labelsHidden()
                .toggleStyle(.checkbox)

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(status.entry.name).font(.body.weight(.medium))
                    if status.installed {
                        Label("installed", systemImage: "checkmark.circle.fill")
                            .labelStyle(.titleAndIcon)
                            .font(.caption2)
                            .foregroundStyle(.green)
                    }
                    if status.sizeMismatch {
                        Text("size mismatch").font(.caption2).foregroundStyle(.orange)
                    }
                }
                Text(status.entry.summary)
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                // Swappers that need extra files (CSCS needs its own ArcFace
                // model and identity adapter) show their dependency state here.
                if !InstalledModels.companionEntries(for: status.entry.name).isEmpty {
                    let missing = model.missingCompanions(for: status.entry)
                    HStack(spacing: 6) {
                        Image(systemName: missing.isEmpty
                              ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                            .font(.caption2)
                            .foregroundStyle(missing.isEmpty ? Color.green : Color.orange)
                        Text(missing.isEmpty
                             ? "Companion files installed"
                             : "Also needs: \(missing.map(\.name).joined(separator: ", "))")
                            .font(.caption2).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        if !missing.isEmpty {
                            Button("Install companion files") {
                                model.downloadCompanions(for: status.entry)
                            }
                            .controlSize(.small)
                            .disabled(model.busy)
                            .help("Download the CSCS ArcFace model and identity adapter "
                                  + "that cscs_256 needs to run.")
                        }
                    }
                }
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 1) {
                Text(status.entry.sizeText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                if status.installed, status.sizeMismatch {
                    // What the file really occupies when it drifted from the
                    // catalog size (partial or replaced by hand).
                    Text("on disk \(ModelCatalog.sizeText(status.bytes))")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.orange)
                }
            }
            if status.installed {
                Button("Delete") { model.remove(status.entry) }
                    .disabled(model.busy)
                    .help("Remove \(status.entry.name) from disk.")
            } else {
                Button("Download") { model.download([status.entry]) }
                    .disabled(model.busy)
                    .help("Download \(status.entry.name) from HuggingFace.")
            }
        }
        .padding(.vertical, 3)
    }

    // MARK: - Engine pickers

    private var enginePickers: some View {
        Form {
            Section("Face swapper") {
                Picker("Model", selection: swapBinding) {
                    Text("Auto (best installed)").tag("")
                    ForEach(installedRunnable(.swap), id: \.id) { entry in
                        Text(entry.name).tag(entry.name)
                    }
                }
                .help("Choose the installed face-swap model used by the pipeline.")
                Text("The swap engine reads each model's own input/output names, so any "
                     + "installed swapper can be selected.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Face enhancer") {
                Picker("Model", selection: enhancerBinding) {
                    Text("None").tag("")
                    ForEach(installedRunnable(.enhancer), id: \.id) { entry in
                        Text(entry.name).tag(entry.name)
                    }
                }
                .help("Choose the installed face enhancer, or None.")
            }
            Section("Upscaler (image output)") {
                Picker("Model", selection: upscalerBinding) {
                    Text("None").tag("")
                    ForEach(installedRunnable(.upscaler), id: \.id) { entry in
                        Text(entry.name).tag(entry.name)
                    }
                }
                .help("Choose the installed whole-image upscaler, or None.")
                Text("Runs on the finished image only — far too slow for live or video.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Where models are read from") {
                Text(model.modelsRootPath).font(.caption.monospaced()).textSelection(.enabled)
                Text(model.insightfaceRootPath).font(.caption.monospaced()).textSelection(.enabled)
            }
        }
        .formStyle(.grouped)
    }

    private func installedRunnable(_ category: ModelCategory) -> [CatalogEntry] {
        model.statuses
            .filter { $0.installed && $0.entry.category == category && $0.entry.isRunnable }
            .map(\.entry)
    }

    // Persist the picks so the engine uses them on the next run.
    private var swapBinding: Binding<String> {
        Binding(
            get: { ModelSelection.swapModel ?? "" },
            set: { ModelSelection.swapModel = $0.isEmpty ? nil : $0 })
    }
    private var enhancerBinding: Binding<String> {
        Binding(
            get: { ModelSelection.enhancerModel ?? "" },
            set: { ModelSelection.enhancerModel = $0.isEmpty ? nil : $0 })
    }
    private var upscalerBinding: Binding<String> {
        Binding(
            get: { ModelSelection.upscalerModel ?? "" },
            set: { ModelSelection.upscalerModel = $0.isEmpty ? nil : $0 })
    }
}
