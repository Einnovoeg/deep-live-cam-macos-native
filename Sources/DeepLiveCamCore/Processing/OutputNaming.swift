import Darwin
import Foundation

/// Builds descriptive, collision-free output file names for saved results.
///
/// Auto-saved app results use this base name (extension not shown):
///
///     <target-stem>_swapped_<swap-model>[_<enhancer>][_<upscaler>]
///
/// - Every model picked for the job is in the name: the face-swap model
///   first, then the face enhancer if one is selected, then the whole-image
///   upscaler if the image job applied one.
/// - `.onnx` is removed and unsafe file-name characters become `-`.
/// - If that name already exists, `_2`, `_3`, `_4`, … is added before the
///   extension so an earlier result is never overwritten.
///
/// `reserveUniqueURL` creates the chosen path atomically (`O_CREAT|O_EXCL`),
/// so two windows or app instances can never claim the same file name.
/// Writers finish in a hidden temp file and call `replaceItem` (POSIX
/// `rename`) to swap the complete result onto the reserved path.
public enum OutputNaming {
    /// Errors from reserving or replacing an output file.
    public enum NamingError: LocalizedError {
        /// The kernel refused to create the reserved placeholder file.
        case reserveFailed(path: String, code: Int32)
        /// The finished temp file could not be renamed onto the output path.
        case replaceFailed(path: String, code: Int32)

        public var errorDescription: String? {
            switch self {
            case .reserveFailed(let path, let code):
                return "Couldn't reserve \(path): \(String(cString: strerror(code)))"
            case .replaceFailed(let path, let code):
                return "Couldn't save \(path): \(String(cString: strerror(code)))"
            }
        }
    }

    /// Longest allowed model tag, so file names stay easy to read.
    private static let maxTagLength = 64

    /// Word placed between the target stem and model tags in every auto-saved
    /// result name. Batch folder scans use it to recognize earlier results.
    private static let swappedWord = "swapped"

    /// True when `fileName` looks like an auto-saved result, for example
    /// `photo_swapped_cscs_256.png` (case-insensitive). Folder scans use this
    /// check so adding a folder again does not re-swap earlier outputs.
    public static func isSavedResultName(_ fileName: String) -> Bool {
        let stem = (fileName as NSString).deletingPathExtension
        return stem.range(of: "_\(swappedWord)_",
                          options: [.caseInsensitive]) != nil
    }

    /// Edge characters trimmed from a model tag (`_`, `.`, `-`).
    private static let edgeTrimCharacters = CharacterSet(charactersIn: "-._")

    /// Convert a model file name into a safe tag for an output file name.
    ///
    /// Examples:
    /// - `"hyperswap_1a_256.onnx"` becomes `"hyperswap_1a_256"`
    /// - `"Real-ESRGAN-x4plus.onnx"` becomes `"Real-ESRGAN-x4plus"`
    /// - `"  weird/name: v2.onnx "` becomes `"weird-name-v2"`
    ///
    /// Returns nil for an empty or missing model name.
    public static func modelTag(_ model: String?) -> String? {
        guard let model else { return nil }
        var text = model.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.lowercased().hasSuffix(".onnx") {
            text.removeLast(5)
        }
        // Keep letters, numbers, `_`, `-`, and `.`. Collapse any other run
        // (spaces, slashes, colons, …) into one hyphen.
        var tag = ""
        var lastWasDash = false
        for character in text {
            let safe = character.isLetter || character.isNumber
                || character == "_" || character == "-" || character == "."
            if safe {
                tag.append(character)
                lastWasDash = false
            } else if !lastWasDash {
                tag.append("-")
                lastWasDash = true
            }
        }
        tag = tag.trimmingCharacters(in: edgeTrimCharacters)
        if tag.count > maxTagLength {
            tag = String(tag.prefix(maxTagLength)).trimmingCharacters(in: edgeTrimCharacters)
        }
        return tag.isEmpty ? nil : tag
    }

    /// Base file name (without extension) for a job output.
    ///
    /// `targetName` may be a bare file name or a path; only the last path
    /// component without its extension is used. Nil, empty, and duplicate
    /// model tags are skipped.
    public static func outputBaseName(targetName: String, models: [String?]) -> String {
        let last = (targetName as NSString).lastPathComponent
        let stem = (last as NSString).deletingPathExtension
        var parts = [stem.isEmpty ? "output" : stem, swappedWord]
        var seen = Set<String>()
        for model in models {
            guard let tag = modelTag(model), seen.insert(tag).inserted else { continue }
            parts.append(tag)
        }
        return parts.joined(separator: "_")
    }

    /// Atomically reserve the first free output path in `directory`.
    ///
    /// Tries `baseName.ext`, then `baseName_2.ext`, `baseName_3.ext`, … and
    /// creates an empty file at the first free name with `O_CREAT|O_EXCL`.
    /// The kernel makes the existence check and the create one atomic step,
    /// so an existing file is never returned or overwritten, even when two
    /// jobs race for the same name. Callers replace the empty placeholder
    /// with `replaceItem` once the result is ready, or remove it on failure.
    public static func reserveUniqueURL(in directory: URL, baseName: String,
                                        fileExtension: String) throws -> URL {
        let base = baseName.isEmpty ? "output" : baseName
        let ext = fileExtension.hasPrefix(".")
            ? String(fileExtension.dropFirst()) : fileExtension
        var counter = 1
        while true {
            let suffix = counter == 1 ? "" : "_\(counter)"
            let fileName = ext.isEmpty ? "\(base)\(suffix)" : "\(base)\(suffix).\(ext)"
            let url = directory.appendingPathComponent(fileName)
            let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL, mode_t(0o644))
            if fd >= 0 {
                close(fd)
                return url
            }
            let code = errno
            if code == EEXIST {
                counter += 1
                continue
            }
            throw NamingError.reserveFailed(path: url.path, code: code)
        }
    }

    /// Atomically replace `destination` with the finished file at `source`.
    ///
    /// POSIX `rename` swaps the directory entry in one step, so readers see
    /// either the old file or the complete new file. `source` must be in the
    /// same folder (same volume) as `destination`.
    public static func replaceItem(at destination: URL, with source: URL) throws {
        if rename(source.path, destination.path) != 0 {
            throw NamingError.replaceFailed(path: destination.path, code: errno)
        }
    }
}
