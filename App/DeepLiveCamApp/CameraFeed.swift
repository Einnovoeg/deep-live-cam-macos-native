import CoreImage
import DeepLiveCamCore
import SwiftUI

/// Live camera feed: AVFoundation frames → Vision face detection → display.
/// Mirrors the Python webcam path (`capturer.py` + `face_swapper.process_frame`
/// detection stage), minus the swap until the CoreML packages are converted.
@available(macOS 15, *)
@Observable
final class CameraFeed: @unchecked Sendable {
    var frame: CGImage?
    var faces: [CGRect] = [] // normalized Vision rects (origin lower-left)
    var running = false
    var status = "Idle — pick a source face to begin."

    private let manager = CameraManager()
    private let detector = FaceDetectionService()
    private let ciContext = CIContext(options: [.cacheIntermediates: false])

    /// Optional per-frame transform (live swap) applied before display.
    /// Runs on the camera queue; set from the UI when a source + swap model exist.
    var processFrame: ((CGImage) -> CGImage)?

    func start() {
        guard !running else { return }
        do {
            try manager.start { [weak self] buffer in self?.handle(buffer) }
            running = true
            status = "Live"
        } catch {
            status = "Camera error: \(error.localizedDescription)"
        }
    }

    func stop() {
        manager.stop()
        running = false
        frame = nil
        faces = []
        status = "Stopped."
    }

    private func handle(_ buffer: CVPixelBuffer) {
        let boxes = (try? detector.detectBoxes(in: buffer)) ?? []
        let ciImage = CIImage(cvPixelBuffer: buffer)
        guard let cg = ciContext.createCGImage(ciImage, from: ciImage.extent) else { return }
        let shown = processFrame?(cg) ?? cg
        Task { @MainActor in
            self.frame = shown
            self.faces = boxes
        }
    }
}

/// Camera image with Vision face boxes overlaid (green rectangles).
@available(macOS 15, *)
struct CameraPreview: View {
    var frame: CGImage?
    var faces: [CGRect]
    var cameraOn: Bool

    var body: some View {
        GeometryReader { geo in
            ZStack {
                if let frame {
                    Image(decorative: frame, scale: 1.0)
                        .resizable()
                        .frame(width: geo.size.width, height: geo.size.height)
                } else {
                    Rectangle().fill(.black.opacity(0.85))
                    Text(cameraOn ? "Starting camera…" : "Camera off — press Start Live.")
                        .foregroundStyle(.white)
                }
                ForEach(faces.indices, id: \.self) { i in
                    FaceBox(rect: faces[i], size: geo.size)
                        .stroke(.green, lineWidth: 2)
                }
            }
        }
        .aspectRatio(16 / 9, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

/// Maps a normalized Vision rect (origin lower-left) to view coordinates.
@available(macOS 15, *)
struct FaceBox: Shape {
    var rect: CGRect
    var size: CGSize

    func path(in _: CGRect) -> Path {
        Path(CGRect(
            x: rect.minX * size.width,
            y: (1 - rect.maxY) * size.height,
            width: rect.width * size.width,
            height: rect.height * size.height
        ))
    }
}
