import Foundation

/// Which installed models the pipeline should use. Persisted so a pick in the
/// Model Manager survives relaunches.
public enum ModelSelection {
    private static let swapKey = "DeepLiveCam.swapModel"
    private static let enhancerKey = "DeepLiveCam.enhancerModel"
    private static let upscalerKey = "DeepLiveCam.upscalerModel"

    private static var defaults: UserDefaults { .standard }

    public static var swapModel: String? {
        get { defaults.string(forKey: swapKey) }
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

    /// Apply the persisted picks on top of a settings value.
    public static func apply(to settings: SwapSettings) -> SwapSettings {
        var copy = settings
        copy.swapModel = swapModel
        copy.enhancerModel = enhancerModel
        copy.upscalerModel = upscalerModel
        return copy
    }
}
