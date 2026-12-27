// swift-tools-version: 6.0
import Foundation
import PackageDescription

// NOTE: Build with the full Xcode toolchain if `xcode-select` points at the
// Command Line Tools stub:
//   export DEVELOPER_DIR="$(xcode-select -p)/../.."
//
// ONNX Runtime 1.28.0 (with the CoreML execution provider) is looked up in:
//   1. $ORT_HOME/lib
//   2. Frameworks/onnxruntime-osx-arm64-1.28.0/lib (next to this package)
// See README for the download link and setup.

import Foundation

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()

func directoryExists(_ path: String) -> Bool {
    var isDir: ObjCBool = false
    return FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
}

let ortLibDir: String = {
    if let env = ProcessInfo.processInfo.environment["ORT_HOME"] {
        let candidate = URL(fileURLWithPath: env).appendingPathComponent("lib").path
        if directoryExists(candidate) { return candidate }
    }
    let bundled = packageDir.appendingPathComponent("Frameworks/onnxruntime-osx-arm64-1.28.0/lib").path
    if directoryExists(bundled) { return bundled }
    return bundled
}()
let ortIncludeHint = URL(fileURLWithPath: ortLibDir).deletingLastPathComponent()
    .appendingPathComponent("include").path

let ortRPaths: [LinkerSetting] = [
    .unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path",
                  "-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks"]),
]

let package = Package(
    name: "DeepLiveCamNative",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "DeepLiveCamCore", targets: ["DeepLiveCamCore"]),
        .executable(name: "DeepLiveCamNative", targets: ["DeepLiveCamNative"]),
        .executable(name: "DeepLiveCamApp", targets: ["DeepLiveCamApp"]),
    ],
    targets: [
        // Tiny C bridge over the vendored ONNX Runtime dylib
        // (Frameworks/ — same 1.28.0 the Python app uses, with CoreML EP).
        .target(
            name: "CORT",
            path: "Sources/CORT",
            publicHeadersPath: "include",
            cSettings: [
                .unsafeFlags(["-I", ortIncludeHint]),
            ],
            linkerSettings: [
                .unsafeFlags(["-L", ortLibDir, "-lonnxruntime"]),
            ]
        ),
        .target(
            name: "DeepLiveCamCore",
            dependencies: ["CORT"],
            path: "Sources/DeepLiveCamCore"
        ),
        .executableTarget(
            name: "DeepLiveCamNative",
            dependencies: ["DeepLiveCamCore"],
            path: "Sources/DeepLiveCamNative",
            linkerSettings: ortRPaths
        ),
        .executableTarget(
            name: "DeepLiveCamApp",
            dependencies: ["DeepLiveCamCore"],
            path: "App/DeepLiveCamApp",
            linkerSettings: ortRPaths
        ),
        // Tests/ (XCTest, no macro plugins) runs once the full Xcode
        // toolchain is selected (see DEVELOPER_DIR above).
        .testTarget(
            name: "DeepLiveCamNativeTests",
            dependencies: ["DeepLiveCamCore"],
            path: "Tests"
        ),
    ]
)
