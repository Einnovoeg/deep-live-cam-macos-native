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
/// same click works with either detector and across video frames.
public enum FaceSelection {
    /// Convert a Vision normalized rect (origin lower-left) to the preview's
    /// top-left normalized space.
    public static func topLeftRect(fromVision rect: CGRect) -> CGRect {
        CGRect(x: rect.minX, y: 1 - rect.maxY, width: rect.width, height: rect.height)
    }

    /// Index of the face the user clicked. Among boxes that contain the point,
    /// the one with the closest center wins, so overlapping boxes pick the
    /// face whose own center was clicked. If no box contains the point, the
    /// face with the closest center wins; this keeps video swaps stable when
    /// the picked person moves a little between frames. Returns nil for no
    /// faces.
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
