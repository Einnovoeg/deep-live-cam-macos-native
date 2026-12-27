import Foundation

/// Estimates the time left on a long job from its progress callbacks.
///
/// Downloads and video swaps report a fraction that keeps moving, so the
/// remaining time can be extrapolated from the recent rate. Three guards keep
/// it honest:
///
/// * nothing is reported until the job has run for a moment **and** moved off
///   zero, so the first callback cannot produce a wild number;
/// * only the last few seconds of history are kept, so a slow start (model
///   compilation, first-frame setup, a stalled connection that recovered)
///   stops skewing the estimate once real work begins;
/// * a job that stops moving reports nothing rather than a growing lie.
public struct ProgressETA: Sendable {
    private struct Sample: Sendable {
        var time: TimeInterval
        var fraction: Double
    }

    private var samples: [Sample] = []
    private let window: TimeInterval
    private let minimumElapsed: TimeInterval
    private let minimumFraction: Double

    /// - Parameters:
    ///   - window: how many seconds of history the rate is measured over.
    ///   - minimumElapsed: how long a job must have run before guessing.
    ///   - minimumFraction: how far it must have progressed before guessing.
    public init(window: TimeInterval = 20,
                minimumElapsed: TimeInterval = 1.5,
                minimumFraction: Double = 0.02) {
        self.window = window
        self.minimumElapsed = minimumElapsed
        self.minimumFraction = minimumFraction
    }

    /// Record a progress reading. Out-of-order or backwards readings are
    /// dropped: a restarted transfer must not look like negative progress.
    public mutating func update(fraction: Double, at time: TimeInterval) {
        let clamped = min(max(fraction, 0), 1)
        if let last = samples.last, clamped < last.fraction { samples.removeAll() }
        samples.append(Sample(time: time, fraction: clamped))
        // Keep the oldest sample inside the window (always at least one pair).
        while samples.count > 2,
              let first = samples.first,
              time - first.time > window {
            samples.removeFirst()
        }
    }

    /// Seconds still expected, or nil while the answer would be a guess.
    public func remaining(at time: TimeInterval) -> TimeInterval? {
        guard let first = samples.first, let last = samples.last else { return nil }
        guard last.fraction >= minimumFraction else { return nil }
        let elapsed = time - first.time
        guard elapsed >= minimumElapsed else { return nil }
        let done = last.fraction - first.fraction
        guard done > 0 else { return nil } // stalled, not "infinitely slow"
        let rate = done / elapsed // fraction per second
        let left = (1 - last.fraction) / rate
        // 0 is a real answer (the job is done); negative or infinite is not.
        guard left.isFinite, left >= 0 else { return nil }
        return left
    }

    /// "~2 min left", or nil when there is nothing trustworthy to say.
    public func label(at time: TimeInterval) -> String? {
        remaining(at: time).map(Self.text(for:))
    }

    /// Human-readable duration, rounded up so it never reads as faster than
    /// the job actually is.
    public static func text(for seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds > 0 else { return "almost done" }
        if seconds < 3 { return "almost done" }
        if seconds < 60 {
            let step = max(5, Int((seconds / 5).rounded(.up) * 5))
            // 58s rounds to 60s, which reads better as "~1m left".
            if step < 60 { return "~\(step)s left" }
        }
        let totalMinutes = Int((seconds / 60).rounded(.up))
        if totalMinutes < 60 { return "~\(totalMinutes)m left" }
        let hours = totalMinutes / 60
        let minutes = totalMinutes % 60
        return minutes == 0 ? "~\(hours)h left" : "~\(hours)h \(minutes)m left"
    }
}
