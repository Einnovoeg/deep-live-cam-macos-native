import AppKit
import DeepLiveCamCore
import SwiftUI

/// Target preview with clickable face boxes.
///
/// When the target has more than one detected face, each face gets a numbered
/// box over the preview. Clicking a box picks that face for the swap. In a
/// still image the engine matches the clicked point once. In videos and GIFs
/// the engine locks onto that face's identity on the first frame and follows
/// the same person by identity across later frames, so the swap does not jump
/// when people move or cross. Single-face and faceless targets show no boxes.
/// Used for photos, GIF previews and the video poster frame.
@available(macOS 15, *)
struct TargetFacePreview: View {
    let image: NSImage
    /// Animated GIF shown instead of the still image when non-nil.
    var gifURL: URL? = nil
    /// Faces in Vision normalized coordinates (origin lower-left).
    let faces: [CGRect]
    /// Index into `faces` selected by the user; nil = automatic choice.
    let pickedIndex: Int?
    /// False while a job runs; boxes stay visible but ignore clicks.
    let interactive: Bool
    /// Short instruction shown over the bottom of the preview.
    var hint: String? = nil
    /// Called with the clicked face index.
    let onPick: (Int) -> Void

    @State private var hoveredIndex: Int?

    /// Pixel aspect ratio of the target; the preview keeps it so boxes map
    /// exactly onto the image (no letterbox offset).
    private var aspectRatio: CGFloat {
        let size = image.size
        guard size.width > 0, size.height > 0 else { return 16 / 9 }
        return size.width / size.height
    }

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .topLeading) {
                if let gifURL {
                    AnimatedImage(url: gifURL)
                        .frame(width: geo.size.width, height: geo.size.height)
                        .clipped()
                } else {
                    Image(nsImage: image)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: geo.size.width, height: geo.size.height)
                }
                if faces.count > 1 {
                    ForEach(Array(faces.enumerated()), id: \.offset) { item in
                        faceBox(visionRect: item.element, number: item.offset + 1,
                                index: item.offset, in: geo.size)
                    }
                }
                if let hint {
                    Text(hint)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white)
                        .multilineTextAlignment(.center)
                        .lineLimit(2)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.black.opacity(0.62), in: RoundedRectangle(cornerRadius: 10))
                        .padding(10)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
                        .allowsHitTesting(false)
                        .help(hint)
                }
            }
        }
        .aspectRatio(aspectRatio, contentMode: .fit)
        .frame(minWidth: 480, minHeight: 270, maxHeight: 560)
        .glassPanel()
        .onHover { inside in
            if !inside { hoveredIndex = nil }
        }
    }

    /// One numbered face box positioned over the preview. The Vision rect
    /// (origin lower-left) is flipped into SwiftUI's top-left coordinates.
    @ViewBuilder
    private func faceBox(visionRect: CGRect, number: Int, index: Int,
                         in size: CGSize) -> some View {
        let box = FaceSelection.topLeftRect(fromVision: visionRect)
        let rect = CGRect(
            x: box.minX * size.width,
            y: box.minY * size.height,
            width: box.width * size.width,
            height: box.height * size.height)
        let selected = pickedIndex == index
        let hovered = hoveredIndex == index
        let stroke = selected ? Color.accentColor
            : (hovered ? Color.accentColor : Color.white.opacity(0.92))
        Button {
            onPick(index)
        } label: {
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 6)
                    .fill(Color.accentColor.opacity(selected ? 0.18 : (hovered ? 0.10 : 0)))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(stroke, lineWidth: selected ? 3 : 2)
                            .shadow(color: .black.opacity(0.55), radius: 2, y: 1))
                Text("\(number)")
                    .font(.caption2.weight(.bold).monospacedDigit())
                    .foregroundStyle(.white)
                    .frame(width: 20, height: 20)
                    .background(selected ? Color.accentColor : Color.black.opacity(0.68),
                                in: Circle())
                    .overlay(Circle().stroke(.white.opacity(0.85), lineWidth: 1))
                    .offset(x: 4, y: 4)
            }
            .frame(width: max(rect.width, 12), height: max(rect.height, 12))
            .padding(6)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .allowsHitTesting(interactive)
        .opacity(interactive ? 1 : 0.8)
        .help(selected
              ? "Face \(number) is selected. In videos and GIFs this person is followed across frames. Click it again to swap the largest face instead."
              : "Swap only the face in box \(number) (face \(number) of \(faces.count)). In videos and GIFs this person is followed across frames.")
        .onHover { over in
            if over {
                hoveredIndex = index
            } else if hoveredIndex == index {
                hoveredIndex = nil
            }
        }
        .position(x: rect.midX, y: rect.midY)
        .zIndex(selected || hovered ? 2 : 1)
    }
}
