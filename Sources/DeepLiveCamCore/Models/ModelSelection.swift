import Foundation

/// Which installed models the pipeline should use. Persisted so a pick in the
/// Model Manager survives relaunches.
public enum ModelSelection {
    private static let swapKey = "DeepLiveCam.swapModel"
    private static let enhancerKey = "DeepLiveCam.enhancerModel"
    private static let upscalerKey = "DeepLiveCam.upscalerModel"
    private static let faceMaskKey = "DeepLiveCam.faceMask"

    private static var defaults: UserDefaults { .standard }

    public static var swapModel: String? {
        get {
            guard let name = defaults.string(forKey: swapKey), !name.isEmpty else { return nil }
            // Ignore stale/invalid picks: e.g. a CSCS companion file (adapter
            // or ArcFace model) that was briefly listed as a swapper in 1.0.0.
            // Only catalog entries in the face-swapper category are valid.
            guard ModelCatalog.entry(named: name)?.category == .swap else { return nil }
            return name
        }
        set { defaults.set(newValue, forKey: swapKey) }
    }

    public static var enhancerModel: String? {
        get { defaults.string(forKey: enhancerKey) }
        set { defaults.set(newValue, forKey: enhancerKey) }
    }

    public static var upscalerModel: String? {
        get { defaults.string(forKey: upscalerKey) }
        set { defaults.set(newValue, forKey: upscalerKey) }
    }

    /// Segmentation mask model pick. Missing or unknown values fall back to
    /// off, so older saved preferences keep the previous blend.
    public static var faceMask: FaceMask {
        get {
            guard let raw = defaults.string(forKey: faceMaskKey),
                  let mask = FaceMask(rawValue: raw) else { return .none }
            return mask
        }
        set { defaults.set(newValue.rawValue, forKey: faceMaskKey) }
    }

    /// Apply the persisted picks on top of a settings value.
    public static func apply(to settings: SwapSettings) -> SwapSettings {
        var copy = settings
        copy.swapModel = swapModel
        copy.enhancerModel = enhancerModel
        copy.upscalerModel = upscalerModel
        copy.faceMask = faceMask
        return copy
    }
}
