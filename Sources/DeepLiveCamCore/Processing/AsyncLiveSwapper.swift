import CoreGraphics
import Foundation

/// Runs the live swap off the camera's preview loop, mirroring upstream
/// Deep-Live-Cam 2.2's `AsyncLiveSwapper` (`face_swapper.py`).
///
/// The camera thread only publishes the newest frame; a single background
/// worker swaps frames one at a time and publishes the latest result. The
/// preview keeps updating at camera speed while the swapped face refreshes as
/// fast as the model can run (one inference behind on slow hardware).
///
/// Unlike the Python class this keeps whole frames instead of splitting the
/// aligned crop/paste, so the camera image can briefly show the last swapped
/// frame while a new one is in progress. That keeps the pipeline identical to
/// the synchronous live path (enhancer, mouth mask, opacity all still apply).
@available(macOS 15, *)

public final class AsyncLiveSwapper: @unchecked Sendable {
    private let engine: SwapEngine
    private let sourceEmbedding: [Float]
    private let queue = DispatchQueue(label: "dlc.async-live-swap", qos: .userInitiated)
    private let lock = NSLock()
    private var pendingFrame: CGImage?
    private var workerBusy = false
    private var latestResult: CGImage?
    private var generation = 0
    private var closed = false

    public init(engine: SwapEngine, sourceEmbedding: [Float]) {
        self.engine = engine
        self.sourceEmbedding = sourceEmbedding
    }

    /// Drop the current result and any waiting frame (e.g. face lost, stop).
    public func clear() {
        lock.lock()
        generation += 1
        pendingFrame = nil
        latestResult = nil
        lock.unlock()
    }

    /// Stop the worker and drop queued work. A running inference finishes and
    /// its result is discarded.
    public func close() {
        lock.lock()
        closed = true
        generation += 1
        pendingFrame = nil
        latestResult = nil
        lock.unlock()
    }

    /// Submit the newest camera frame. Never blocks the camera thread.
    public func submit(_ frame: CGImage) {
        lock.lock()
        if closed { lock.unlock(); return }
        pendingFrame = frame
        let startWorker = !workerBusy
        if startWorker { workerBusy = true }
        let gen = generation
        lock.unlock()
        if startWorker { scheduleNext(generation: gen) }
    }

    /// The most recent swapped frame, or nil until the first swap finishes.
    public func latest() -> CGImage? {
        lock.lock()
        defer { lock.unlock() }
        return latestResult
    }

    /// Process at most one frame per dispatch, always the newest one.
    private func scheduleNext(generation gen: Int) {
        queue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            guard !self.closed, self.generation == gen, let frame = self.pendingFrame else {
                // Nothing to do: mark idle unless new work arrived meanwhile.
                self.workerBusy = false
                self.lock.unlock()
                return
            }
            self.pendingFrame = nil
            self.lock.unlock()

            let result = try? self.engine.process(frame, sourceEmbedding: self.sourceEmbedding)

            self.lock.lock()
            if self.generation == gen, !self.closed, let result {
                self.latestResult = result
            }
            let hasMore = self.pendingFrame != nil && self.generation == gen && !self.closed
            if !hasMore { self.workerBusy = false }
            self.lock.unlock()
            if hasMore { self.scheduleNext(generation: gen) }
        }
    }
}
