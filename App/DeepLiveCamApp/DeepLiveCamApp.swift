import DeepLiveCamCore
import SwiftUI

/// App entry.
@available(macOS 15, *)
@main
struct DeepLiveCamApp: App {
    var body: some Scene {
        WindowGroup("Deep Live Cam") {
            // `Deep Live Cam.app --args --models` opens the Model Manager.
            ContentView(openModelManagerAtLaunch: CommandLine.arguments.contains("--models"))
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1200, height: 780)
    }
}
