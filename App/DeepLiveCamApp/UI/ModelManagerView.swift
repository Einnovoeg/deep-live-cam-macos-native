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
    var messageIsError = false
    var verifying = false
    var verifyText = ""
    var verifyingIDs: Set<String> = []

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
    private var verifyTask: Task<Void, Never>?
    private var eta = ProgressETA()

    private struct CachedCheck {
        let size: Int64
        let modified: Date?
        /// Expected SHA-256 this result was computed for.
        let sha256: String
        let state: ChecksumState
    }
    /// In-memory checksum results keyed by file path; reused only while the
    /// file's size, modification date and expected SHA-256 stay the same.
    private static var checksumCache: [String: CachedCheck] = [:]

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
            + "\(ModelCatalog.sizeText(storage.catalogInstalledBytes)) in catalog · "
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
        var fresh = InstalledModels.status()
        for index in fresh.indices {
            guard fresh[index].installed else { continue }
            let entry = fresh[index].entry
            guard let expected = entry.sha256, !expected.isEmpty else {
                fresh[index].checksum = .noChecksum
                continue
            }
            if fresh[index].sizeMismatch {
                fresh[index].checksum = .unchecked
                continue
            }
            let url = fresh[index].url
            let stamp = Self.stamp(url)
            if let cached = Self.checksumCache[url.path],
               cached.size == stamp.size, cached.modified == stamp.modified,
               cached.sha256 == expected.lowercased() {
                fresh[index].checksum = cached.state
            } else {
                fresh[index].checksum = .unchecked
            }
        }
        statuses = fresh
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
                    self.updateMessage = "Found \(report.newFiles.count) new file(s), "
                        + "\(report.sizeChanges.count) size change(s), "
                        + "\(report.checksumChanges.count) checksum change(s) upstream."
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

    // MARK: - Checksum verification

    /// Hash installed catalog files off the main thread and compare each one
    /// with the SHA-256 checksum HuggingFace stores. Files whose size and
    /// modification date match a cached result are skipped unless `force` is
    /// true (the "Verify checksums" button always re-hashes).
    func verifyChecksums(force: Bool = false) {
        guard !busy, !verifying else { return }
        let targets = statuses.filter { status in
            guard status.installed, !status.sizeMismatch,
                  let sha = status.entry.sha256, !sha.isEmpty else { return false }
            return force || status.checksum == .unchecked
        }
        let priorMessage = message
        let priorIsError = messageIsError
        guard !targets.isEmpty else {
            finishVerification(hashed: 0, priorMessage: priorMessage, priorIsError: priorIsError)
            return
        }
        verifying = true
        verifyingIDs = Set(targets.map(\.entry.id))
        verifyText = "Checking SHA-256… 0/\(targets.count)"
        verifyTask = Task { [weak self] in
            guard let self else { return }
            var hashed = 0
            for (index, target) in targets.enumerated() {
                if Task.isCancelled { break }
                let url = target.url
                let expected = target.entry.sha256
                let state = await Task.detached(priority: .utility) {
                    ModelIntegrity.checksumState(of: url, expectedSHA256: expected)
                }.value
                if Task.isCancelled { break }
                hashed = index + 1
                self.applyChecksum(state, to: target.entry.id,
                                   sha256: expected ?? "", url: url)
                self.verifyText = "Checking SHA-256… \(hashed)/\(targets.count)"
            }
            guard !Task.isCancelled else { return }
            self.verifying = false
            self.verifyingIDs = []
            self.verifyText = ""
            self.verifyTask = nil
            self.finishVerification(hashed: hashed, priorMessage: priorMessage,
                                    priorIsError: priorIsError)
        }
    }

    func cancelVerification() {
        guard verifying || verifyTask != nil else { return }
        verifyTask?.cancel()
        verifyTask = nil
        verifying = false
        verifyingIDs = []
        verifyText = ""
    }

    private func applyChecksum(_ state: ChecksumState, to id: String,
                               sha256: String, url: URL) {
        if let index = statuses.firstIndex(where: { $0.entry.id == id }) {
            statuses[index].checksum = state
            let value = Self.stamp(url)
            Self.checksumCache[url.path] = CachedCheck(size: value.size,
                                                       modified: value.modified,
                                                       sha256: sha256.lowercased(),
                                                       state: state)
        }
        verifyingIDs.remove(id)
    }

    private func finishVerification(hashed: Int, priorMessage: String?, priorIsError: Bool) {
        if let summary = ModelIntegrity.damagedSummary(for: statuses) {
            message = summary
            messageIsError = true
            return
        }
        if hashed > 0, priorMessage == nil {
            message = "All installed model files match their SHA-256 checksums."
            messageIsError = false
        } else {
            message = priorMessage
            messageIsError = priorIsError
        }
    }

    private static func stamp(_ url: URL) -> (size: Int64, modified: Date?) {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        let modified = attrs?[.modificationDate] as? Date
        return (size, modified)
    }

    // MARK: - Downloads

    func download(_ entries: [CatalogEntry], force: Bool = false) {
        guard !entries.isEmpty, !busy else { return }
        cancelVerification()
        let downloader = ModelDownloader()
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        busy = true
        message = nil
        messageIsError = false
        progressFraction = 0
        progressText = "Starting…"
        eta = ProgressETA()
        etaText = nil
        task = Task {
            do {
                try await downloader.download(entries, modelsRoot: modelsRoot,
                                              insightfaceRoot: insightRoot,
                                              skipExisting: !force) { progress in
                    Task { @MainActor in
                        self.progressFraction = progress.overallFraction
                        self.progressText = "\(progress.file) — "
                            + "\(progress.doneFiles + 1)/\(progress.totalFiles)"
                        self.noteETA(progress.overallFraction)
                    }
                }
                await MainActor.run {
                    self.cacheDownloaded(entries, modelsRoot: modelsRoot,
                                         insightfaceRoot: insightRoot)
                    self.finishDownload("Downloaded \(entries.count) file(s) — now "
                        + "\(ModelCatalog.sizeText(self.storage?.totalBytes ?? 0)) on disk.")
                    self.verifyChecksums()
                }
            } catch is CancellationError {
                await MainActor.run { self.finishDownload("Download cancelled.") }
            } catch {
                await MainActor.run {
                    self.finishDownload(error.localizedDescription, isError: true)
                }
            }
        }
    }

    /// Remember that freshly downloaded files passed the SHA-256 check, so
    /// the background verification does not hash them a second time.
    private func cacheDownloaded(_ entries: [CatalogEntry], modelsRoot: URL,
                                 insightfaceRoot: URL) {
        for entry in entries {
            guard let sha = entry.sha256, !sha.isEmpty else { continue }
            let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                            insightfaceRoot: insightfaceRoot)
            let value = Self.stamp(url)
            guard value.size > 0 else { continue }
            Self.checksumCache[url.path] = CachedCheck(size: value.size,
                                                       modified: value.modified,
                                                       sha256: sha.lowercased(),
                                                       state: .verified)
        }
    }

    /// Download a fresh copy for a damaged file. The old file stays on disk
    /// until the new copy passes its size and SHA-256 checks and replaces it
    /// in one atomic step, so a failed or blocked download keeps the damaged
    /// row and its Download again button ready for a retry.
    func redownload(_ entry: CatalogEntry) {
        download([entry], force: true)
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
    private func finishDownload(_ message: @autoclosure () -> String?, isError: Bool = false) {
        busy = false
        messageIsError = isError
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
    /// that are missing, have the wrong size, or failed their SHA-256 check.
    /// Uses the verified row statuses, so the background checksum pass is
    /// reused and no extra hashing runs on the main thread.
    func companionNeeds(for entry: CatalogEntry) -> [CatalogEntry] {
        InstalledModels.companionEntries(for: entry.name).filter { companion in
            guard let status = statuses.first(where: { $0.entry.id == companion.id }) else {
                return false
            }
            return !status.installed || status.damaged
        }
    }

    /// Companion files for `entry` that are not installed at all.
    func missingCompanions(for entry: CatalogEntry) -> [CatalogEntry] {
        InstalledModels.companionEntries(for: entry.name).filter { companion in
            statuses.first(where: { $0.entry.id == companion.id })?.installed != true
        }
    }

    /// Companion files for `entry` that are on disk but failed their size or
    /// SHA-256 check (the background verification fills in the checksum).
    func damagedCompanions(for entry: CatalogEntry) -> [CatalogEntry] {
        InstalledModels.companionEntries(for: entry.name).filter { companion in
            statuses.first(where: { $0.entry.id == companion.id })?.damaged == true
        }
    }

    /// Download the missing or damaged companion files for a swapper entry.
    /// A damaged file stays on disk until the new copy passes its checks.
    func downloadCompanions(for entry: CatalogEntry) {
        let needs = companionNeeds(for: entry)
        guard !needs.isEmpty else { return }
        download(needs)
    }

    func cancel() {
        task?.cancel()
        task = nil
        busy = false
    }

    func remove(_ entry: CatalogEntry) {
        cancelVerification()
        let modelsRoot = ModelStore.modelsRoot()
        let insightRoot = ModelStore.insightfaceRoot()
        do {
            try ModelDownloader().remove(entry, modelsRoot: modelsRoot,
                                         insightfaceRoot: insightRoot)
            let url = ModelCatalog.localURL(entry, modelsRoot: modelsRoot,
                                            insightfaceRoot: insightRoot)
            Self.checksumCache[url.path] = nil
            refresh()
        } catch {
            message = error.localizedDescription
            messageIsError = true
        }
    }

    // MARK: - Storage location

    func chooseModelsFolder() {
        guard let url = Self.pickFolder(message: "Choose the folder that holds the "
            + "swap / enhancer models (you can pick an external drive).") else { return }
        ModelStore.customModelsRoot = url
        cancelVerification()
        refresh()
        verifyChecksums()
    }

    func chooseInsightfaceFolder() {
        guard let url = Self.pickFolder(message: "Choose the InsightFace buffalo_l folder "
            + "(you can pick an external drive).") else { return }
        ModelStore.customInsightfaceRoot = url
        cancelVerification()
        refresh()
        verifyChecksums()
    }

    func chooseSharedRoot() {
        guard let url = Self.pickFolder(message: "Choose one folder for everything — "
            + "models/ and insightface/buffalo_l/ are created inside it.") else { return }
        if !ModelStore.adoptSharedRoot(url) {
            message = "Couldn't create folders in \(url.path)."
            messageIsError = true
        }
        cancelVerification()
        refresh()
        verifyChecksums()
    }

    func useDefaults() {
        ModelStore.resetToDefaults()
        message = "Using the auto-detected locations."
        messageIsError = false
        cancelVerification()
        refresh()
        verifyChecksums()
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
    /// Category shown first; the startup warning opens the category of the
    /// damaged selected file so its Download again row is visible at once.
    var initialCategory: ModelCategory = .swap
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
        .onAppear {
            model.category = initialCategory
            model.refresh()
            model.verifyChecksums()
        }
        .onDisappear { model.cancelVerification() }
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
                Button(model.verifying ? "Checking…" : "Verify checksums") {
                    model.verifyChecksums(force: true)
                }
                .disabled(model.busy || model.verifying)
                .help("Check every installed model file against the SHA-256 checksum HuggingFace stores.")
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
            } else if model.verifying {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(model.verifyText).font(.caption).foregroundStyle(.secondary)
                }
            } else if let message = model.message {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(model.messageIsError ? Color.red : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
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
                .help("Ask HuggingFace whether new models were published or a catalog size or checksum changed.")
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
                ForEach(report.checksumChanges.prefix(4), id: \.self) { change in
                    Text("Checksum change: \(change)")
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
                        if model.verifyingIDs.contains(status.entry.id) {
                            HStack(spacing: 4) {
                                ProgressView().controlSize(.mini)
                                Text("checking SHA-256…")
                                    .font(.caption2).foregroundStyle(.secondary)
                            }
                        } else {
                            switch status.checksum {
                            case .verified:
                                Label("SHA-256 OK", systemImage: "checkmark.shield.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.green)
                                    .help("Matches the SHA-256 checksum HuggingFace stores for this file.")
                            case .mismatch:
                                Label("SHA-256 mismatch", systemImage: "xmark.shield.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.red)
                                    .help("The file on disk does not match the checksum HuggingFace stores.")
                            case .unreadable:
                                Label("SHA-256 unreadable", systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                            case .unchecked, .noChecksum:
                                EmptyView()
                            }
                        }
                    }
                    if status.sizeMismatch {
                        Text("size mismatch").font(.caption2).foregroundStyle(.orange)
                    }
                }
                Text(status.entry.summary)
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let problem = ModelIntegrity.problemDescription(for: status) {
                    Label(problem, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                        .help("This file is bad. Use Download again to replace it with a fresh copy from HuggingFace.")
                }
                // Swappers that need extra files (CSCS needs its own ArcFace
                // model and identity adapter) show their dependency state here.
                if status.entry.category == .swap,
                   !InstalledModels.companionEntries(for: status.entry.name).isEmpty {
                    let needs = model.companionNeeds(for: status.entry)
                    let missing = model.missingCompanions(for: status.entry)
                    let damaged = model.damagedCompanions(for: status.entry)
                    HStack(spacing: 6) {
                        Image(systemName: needs.isEmpty
                              ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                            .font(.caption2)
                            .foregroundStyle(needs.isEmpty ? Color.green : Color.orange)
                        Text(companionStatusText(missing: missing, damaged: damaged))
                            .font(.caption2).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        if !needs.isEmpty {
                            Button(damaged.isEmpty ? "Install companion files"
                                                   : "Download companion files") {
                                model.downloadCompanions(for: status.entry)
                            }
                            .controlSize(.small)
                            .disabled(model.busy)
                            .help(damaged.isEmpty
                                  ? "Download the CSCS ArcFace model and identity adapter "
                                    + "that cscs_256 needs to run."
                                  : "Download the missing or damaged CSCS ArcFace model and "
                                    + "identity adapter that cscs_256 needs to run.")
                        }
                    }
                }
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 4) {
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
                HStack(spacing: 6) {
                    if status.installed, status.damaged {
                        Button("Download again") { model.redownload(status.entry) }
                            .disabled(model.busy)
                            .help("Download a fresh copy from HuggingFace. The current file stays until the new copy passes its SHA-256 check, then it is replaced.")
                    } else if !status.installed {
                        Button("Download") { model.download([status.entry]) }
                            .disabled(model.busy)
                            .help("Download \(status.entry.name) from HuggingFace and check its SHA-256.")
                    }
                    if status.installed {
                        Button("Delete") { model.remove(status.entry) }
                            .disabled(model.busy)
                            .help("Remove \(status.entry.name) from disk.")
                    }
                }
            }
        }
        .padding(.vertical, 3)
    }

    /// Dependency line for a swapper that needs companion files. Missing and
    /// damaged companions get different wording so the install hint stays the
    /// same and a damaged companion gets the download-again warning.
    private func companionStatusText(missing: [CatalogEntry],
                                     damaged: [CatalogEntry]) -> String {
        let missingNames = missing.map(\.name).joined(separator: ", ")
        let damagedNames = damaged.map(\.name).joined(separator: ", ")
        switch (missing.isEmpty, damaged.isEmpty) {
        case (true, true):
            return "Companion files installed"
        case (false, true):
            return "Also needs: \(missingNames)"
        case (true, false):
            return "Damaged companion files — download again: \(damagedNames)"
        case (false, false):
            return "Also needs: \(missingNames) · Damaged — download again: \(damagedNames)"
        }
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
            Section("Face mask") {
                Picker("Model", selection: faceMaskBinding) {
                    Text("Off").tag(FaceMask.none)
                    ForEach(installedRunnable(.matting), id: \.id) { entry in
                        if let mask = FaceMask(rawValue: entry.name) {
                            Text(mask.title).tag(mask)
                        }
                    }
                    // Keep a selected mask that is not installed visible so
                    // the picker never shows an empty value; the row above
                    // has the Download button for it.
                    if ModelSelection.faceMask != .none,
                       !installedRunnable(.matting).contains(where: {
                           $0.name == ModelSelection.faceMask.rawValue
                       }) {
                        Text("\(ModelSelection.faceMask.title) (not installed)")
                            .tag(ModelSelection.faceMask)
                    }
                }
                .help("Choose an installed face mask for cleaner edges, or Off. XSeg keeps hair, hands and glasses in front of the face. MODNet keeps the background outside the person's outline.")
                Text(ModelSelection.faceMask.detail)
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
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
    private var faceMaskBinding: Binding<FaceMask> {
        Binding(
            get: { ModelSelection.faceMask },
            set: { ModelSelection.faceMask = $0 })
    }
}
