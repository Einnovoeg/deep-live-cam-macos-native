import Foundation

/// Small in-memory cache of `SwapEngine` instances.
///
/// Building an engine loads the ONNX sessions and compiles the CoreML graphs,
/// which takes several seconds. Repeat image/GIF jobs with the same model and
/// option set can reuse the warm engine instead. The cache key includes every
/// setting that changes inference (swapper, enhancer, upscaler, forehead,
/// opacity, sharpness, face flags), so a settings change never reuses a stale
/// engine. The clicked face is not part of the engine identity: cached engines
/// are built without a pick and callers pass `facePick` to `process`, so
/// switching faces in the preview keeps the warm engine. Kept small (two
/// engines) so RAM stays bounded.
@available(macOS 15, *)
public final class EngineCache: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(key: String, engine: SwapEngine)] = []
    private let capacity: Int

    public init(capacity: Int = 2) {
        self.capacity = max(1, capacity)
    }

    /// Cache key for the inference-affecting fields of `settings`.
    public static func key(for settings: SwapSettings) -> String {
        let parts: [String] = [
            settings.swapModel ?? "auto",
            settings.resolvedEnhancerModel ?? "none",
            settings.upscalerModel ?? "none",
            String(settings.foreheadHeight),
            String(settings.opacity),
            String(settings.sharpness),
            settings.manyFaces ? "many" : "one",
            settings.mouthMask ? "mouth" : "nomouth",
            settings.faceMask.file ?? "nomask",
        ]
        return parts.joined(separator: "|")
    }

    /// Return a cached engine for `settings`, or build one and cache it.
    /// Returns nil when the selected weights are missing or fail to load.
    public func engine(modelsDir: URL, insightDir: URL, settings: SwapSettings) -> SwapEngine? {
        let key = Self.key(for: settings)
        lock.lock()
        if let hit = entries.first(where: { $0.key == key }) {
            let engine = hit.engine
            lock.unlock()
            return engine
        }
        lock.unlock()
        // Face picking is a per-swap choice, not an inference option: build
        // the cached engine without a pick so any pick can reuse it. Callers
        // pass the pick to `SwapEngine.process(_:sourceEmbedding:facePick:)`.
        var buildSettings = settings
        buildSettings.facePick = nil
        guard let built = try? SwapEngine(modelsDir: modelsDir, insightDir: insightDir,
                                           settings: buildSettings) else { return nil }
        lock.lock()
        // Another thread may have built the same entry meanwhile.
        if let hit = entries.first(where: { $0.key == key }) {
            let engine = hit.engine
            lock.unlock()
            return engine
        }
        entries.append((key: key, engine: built))
        if entries.count > capacity { entries.removeFirst(entries.count - capacity) }
        lock.unlock()
        AppLog.line("engine cache: built \(key) (\(entries.count) cached)")
        return built
    }

    /// Forget every cached engine.
    public func clear() {
        lock.lock()
        entries.removeAll()
        lock.unlock()
    }
}
