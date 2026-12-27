import AVFoundation
import CoreVideo
import Foundation

/// Camera capture — native analogue of `modules/capturer.py` +
/// `modules/video_capture.py` + `platform_info.camera_backends()`.
///
/// Python tries MSMF/DShow on Windows and `CAP_ANY` elsewhere (AVFoundation on
/// macOS). Native code talks to AVFoundation directly: zero-copy
/// `CVPixelBuffer` frames straight into Vision/CoreML, no screen-capture-via-OBS
/// workaround needed for preview (SwiftUI shows the processed buffers).
@available(macOS 15, *)
public final class CameraManager: NSObject, @unchecked Sendable {
    public typealias FrameHandler = @Sendable (CVPixelBuffer) -> Void

    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "cam.frames", qos: .userInteractive)
    private var handler: FrameHandler?

    public var isRunning: Bool { session.isRunning }

    public func start(onFrame: @escaping FrameHandler) throws {
        handler = onFrame
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .hd1280x720

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
                ?? AVCaptureDevice.default(for: .video) else {
            throw NSError(domain: "DeepLiveCamNative", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "No camera found"])
        }
        let input = try AVCaptureDeviceInput(device: device)
        if session.inputs.isEmpty { session.addInput(input) }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        if session.outputs.isEmpty { session.addOutput(output) }
        output.setSampleBufferDelegate(self, queue: queue)
        session.startRunning()
    }

    public func stop() {
        session.stopRunning()
    }
}

@available(macOS 15, *)
extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(_ output: AVCaptureOutput,
                              didOutput sampleBuffer: CMSampleBuffer,
                              from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        handler?(buffer)
    }
}
