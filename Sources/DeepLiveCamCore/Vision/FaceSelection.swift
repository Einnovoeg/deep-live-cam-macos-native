import CoreGraphics
import Foundation

/// A picked point in a target image, normalized to 0…1 with the origin at the
/// top-left. This is the same space as a click in the preview (and the same
/// orientation as the image pixels, not Vision's lower-left space).
public struct FacePick: Sendable, Equatable {
    public var x: Float
    public var y: Float

    public init(x: Float, y: Float) {
        self.x = min(1, max(0, x))
        self.y = min(1, max(0, y))
    }
}

/// Matches the face the user clicked in the target preview to a detected face.
///
/// Preview boxes come from Vision (normalized, lower-left origin), while the
/// swap engine can use Vision or RetinaFace (pixel boxes, top-left origin).
/// Both are converted to top-left normalized boxes before matching, so the
/// same click works with either detector on the first frame.
public enum FaceSelection {
    /// Convert a Vision normalized rect (origin lower-left) to the preview's
    /// top-left normalized space.
    public static func topLeftRect(fromVision rect: CGRect) -> CGRect {
        CGRect(x: rect.minX, y: 1 - rect.maxY, width: rect.width, height: rect.height)
    }

    /// Index of the face the user clicked. Among boxes that contain the point,
    /// the one with the closest center wins, so overlapping boxes pick the
    /// face whose own center was clicked. If no box contains the point, the
    /// face with the closest center wins; this keeps a still-image click
    /// forgiving and chooses the face for the first tracked frame. Later
    /// video/GIF frames use `PickedFaceTracker` identity matching instead of
    /// this point. Returns nil for no faces.
    ///
    /// `boxes` must be top-left normalized rectangles.
    public static func pick(in boxes: [CGRect], at point: FacePick) -> Int? {
        guard !boxes.isEmpty else { return nil }
        let p = CGPoint(x: CGFloat(point.x), y: CGFloat(point.y))
        let hits = boxes.indices.filter { boxes[$0].contains(p) }
        let candidates = hits.isEmpty ? Array(boxes.indices) : hits
        var bestIndex: Int?
        var bestDistance = CGFloat.greatestFiniteMagnitude
        var bestArea = CGFloat.greatestFiniteMagnitude
        for index in candidates {
            let box = boxes[index]
            let dx = box.midX - p.x
            let dy = box.midY - p.y
            let distance = dx * dx + dy * dy
            let area = box.width * box.height
            let closer = distance < bestDistance - 1e-12
            let tiedButSmaller = abs(distance - bestDistance) <= 1e-12 && area < bestArea
            if bestIndex == nil || closer || tiedButSmaller {
                bestIndex = index
                bestDistance = distance
                bestArea = area
            }
        }
        return bestIndex
    }
}

/// Result of matching one frame's detected faces to the tracked person.
public struct PickedFaceMatch: Sendable, Equatable {
    /// Index into the frame's detection list.
    public let index: Int
    /// Cosine similarity between the matched face and the tracked identity
    /// (1 = same embedding, 0 = unrelated, negative = opposite).
    public let similarity: Float

    public init(index: Int, similarity: Float) {
        self.index = index
        self.similarity = similarity
    }
}

/// Follows the face the user picked across a sequence of frames by identity,
/// not by where the click was.
///
/// A still image only needs `FaceSelection.pick(in:at:)`. Video and animated
/// GIF frames need more: if two people move or cross, the nearest face to the
/// original click becomes the other person and the swap jumps. This tracker
/// solves that:
///
/// 1. The first frame where a face is at the clicked point locks onto that
///    person. The caller stores the face's identity embedding with
///    `remember(_:)`.
/// 2. Every later frame calls `match(_:)` with one identity embedding per
///    detected face (the same ArcFace or CSCS embedding the source face uses).
///    The face with the highest cosine similarity to the locked person wins,
///    but only if it reaches `similarityThreshold`.
/// 3. If no detected face reaches the threshold, `match(_:)` returns nil and
///    the caller swaps no face on that frame. The reference is kept, so the
///    swap resumes when the picked person comes back. Another person passing
///    through the old click point never takes over the swap.
///
/// On clear matches (`similarity >= adaptationThreshold`) the reference slowly
/// blends toward the new embedding. This keeps tracking through small pose
/// and lighting changes without letting one weak match pull it to a different
/// person. The tracker holds no image data, only one small embedding vector.
///
/// A tracker is meant for one job (one video or GIF). `NSLock` protects the
/// reference so passing frames between threads is safe.
public final class PickedFaceTracker: @unchecked Sendable {
    /// Minimum cosine similarity for a face to count as the same person.
    /// The default matches `SwapSettings.similarityThreshold` (0.35).
    public let similarityThreshold: Float
    /// Similarity at or above which the reference slowly adapts.
    public let adaptationThreshold: Float
    /// Fraction of the new embedding blended into the reference (0…1).
    public let adaptationRate: Float

    private let lock = NSLock()
    /// L2-normalised embedding of the picked person, or nil before lock-on.
    private var reference: [Float]?

    /// `adaptationThreshold` is kept at least 0.15 above the match threshold,
    /// so an accepted but weak match (for example 0.66 on the 0.65 CSCS
    /// cut-off) never pulls the reference toward another person.
    public init(similarityThreshold: Float = 0.35,
                adaptationThreshold: Float = 0.55,
                adaptationRate: Float = 0.15) {
        let matchThreshold = min(1, max(-1, similarityThreshold))
        self.similarityThreshold = matchThreshold
        self.adaptationThreshold = min(1, max(-1, adaptationThreshold,
                                                matchThreshold + 0.15))
        self.adaptationRate = min(1, max(0, adaptationRate))
    }

    /// True after a usable identity embedding has been stored.
    public var hasReference: Bool {
        lock.withLock { reference != nil }
    }

    /// Lock onto the picked person's identity embedding. Returns false when
    /// the vector is empty, has non-finite values, or has zero length; the
    /// reference is then left unchanged so the caller can retry next frame.
    @discardableResult
    public func remember(_ embedding: [Float]) -> Bool {
        guard let normalized = Self.normalized(embedding) else { return false }
        lock.withLock { reference = normalized }
        return true
    }

    /// Match a frame's detected faces to the tracked person.
    ///
    /// `embeddings` has one entry per detected face in detection order. A nil
    /// entry means that face could not be aligned or embedded and is skipped.
    /// Returns nil before a reference exists, or when the best face is below
    /// `similarityThreshold`. Otherwise returns the best index, and adapts the
    /// reference slightly when the match is strong.
    public func match(_ embeddings: [[Float]?]) -> PickedFaceMatch? {
        lock.lock()
        defer { lock.unlock() }
        guard let reference else { return nil }
        var bestIndex: Int?
        var bestScore = -Float.greatestFiniteMagnitude
        var bestEmbedding: [Float]?
        for (index, entry) in embeddings.enumerated() {
            guard let candidate = Self.normalized(entry),
                  candidate.count == reference.count else { continue }
            let score = Self.dot(reference, candidate)
            if bestIndex == nil || score > bestScore {
                bestIndex = index
                bestScore = score
                bestEmbedding = candidate
            }
        }
        guard let bestIndex, let bestEmbedding, bestScore >= similarityThreshold else {
            return nil
        }
        if bestScore >= adaptationThreshold {
            self.reference = Self.blend(reference, bestEmbedding, rate: adaptationRate)
        }
        return PickedFaceMatch(index: bestIndex, similarity: bestScore)
    }

    /// Forget the locked identity (for reusing the same tracker on a new job).
    public func reset() {
        lock.withLock { reference = nil }
    }

    /// Unit-length copy of a vector, or nil when it cannot be compared.
    private static func normalized(_ vector: [Float]?) -> [Float]? {
        guard let vector, vector.count >= 2 else { return nil }
        var sum: Float = 0
        for value in vector {
            guard value.isFinite else { return nil }
            sum += value * value
        }
        guard sum > 1e-12, sum.isFinite else { return nil }
        let inverse = 1 / sqrt(sum)
        return vector.map { $0 * inverse }
    }

    private static func dot(_ a: [Float], _ b: [Float]) -> Float {
        var total: Float = 0
        for index in a.indices { total += a[index] * b[index] }
        return total
    }

    /// Blend two unit vectors and normalise the result back to unit length.
    private static func blend(_ reference: [Float], _ new: [Float],
                              rate: Float) -> [Float] {
        let keep = 1 - rate
        var mixed = [Float](repeating: 0, count: reference.count)
        for index in reference.indices {
            mixed[index] = reference[index] * keep + new[index] * rate
        }
        return normalized(mixed) ?? reference
    }
}
