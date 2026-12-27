import CORT
import Foundation

/// Swift wrapper over the vendored ONNX Runtime (same 1.28.0 the Python app
/// uses) via the tiny `CORT` C bridge. `useCoreML` appends the CoreML
/// execution provider with the Python app's options (MLProgram, ALL units),
/// so the installed `_coreml.onnx` models run on the ANE with no conversion.
public enum OrtError: LocalizedError {
    case session(String)
    case inference(String)
    case closed
    public var errorDescription: String? {
        switch self {
        case .session(let m): return "Couldn't start session: \(m)"
        case .inference(let m): return "Inference failed: \(m)"
        case .closed: return "Session is closed."
        }
    }
}

/// A named tensor on a model's signature.
public struct TensorSpec: Sendable, Hashable {
    public let name: String
    public let shape: [Int64]
    public var rank: Int { shape.count }
    public var lastDimension: Int64 { shape.last ?? 0 }
    /// True for a rank-4 NCHW tensor: the face / image input or output.
    public var isImage: Bool { rank == 4 }
    public var elementCount: Int64 { shape.reduce(1) { $0 * max(1, $1) } }

    /// Side of the square spatial dims for an NCHW image tensor.
    public var spatialSize: Int? {
        guard rank == 4 else { return nil }
        let h = shape[2], w = shape[3]
        guard h > 0, w > 0, h == w else { return nil }
        return Int(h)
    }
}

/// A model's input / output signature, read from the session so the pipeline
/// can adapt to different swappers instead of hard-coding tensor names.
public struct IOInfo: Sendable {
    public let inputs: [TensorSpec]
    public let outputs: [TensorSpec]

    /// Rank-4 NCHW input (the face crop the swapper consumes).
    public var imageInput: TensorSpec? { inputs.first { $0.rank == 4 } }
    /// Rank-2 input holding the identity embedding, when the model takes one.
    public var embeddingInput: TensorSpec? { inputs.first { $0.rank == 2 } }
    public var primaryOutput: TensorSpec? { outputs.first }

    public var summary: String {
        let ins = inputs.map { "\($0.name)\($0.shape)" }.joined(separator: ", ")
        let outs = outputs.map { "\($0.name)\($0.shape)" }.joined(separator: ", ")
        return "in[\(ins)] -> out[\(outs)]"
    }
}

public final class OrtSession: @unchecked Sendable {
    private var handle: UnsafeMutableRawPointer?
    private var cachedIO: IOInfo?
    private let ioLock = NSLock()
    public let modelPath: String
    public let useCoreML: Bool

    public init(modelPath: String, useCoreML: Bool) throws {
        self.modelPath = modelPath
        self.useCoreML = useCoreML
        guard cort_init() == 0 else {
            throw OrtError.session(String(cString: cort_error()))
        }
        guard let h = modelPath.withCString({ cort_create_session($0, useCoreML ? 1 : 0) }) else {
            throw OrtError.session(String(cString: cort_error()))
        }
        handle = h
    }

    deinit {
        if let h = handle { cort_free_session(h) }
    }

    /// Read the session's input / output names and shapes (cached). Lets the
    /// engine adapt to whichever swapper / enhancer model is selected.
    public func ioInfo() throws -> IOInfo {
        ioLock.lock()
        defer { ioLock.unlock() }
        if let cachedIO { return cachedIO }
        guard let h = handle else { throw OrtError.closed }
        let capacity = 16_384
        var buffer = [CChar](repeating: 0, count: capacity)
        let rc: Int32 = buffer.withUnsafeMutableBufferPointer { pointer in
            cort_io_info(h, pointer.baseAddress, Int32(capacity))
        }
        guard rc == 0 else { throw OrtError.session(String(cString: cort_error())) }
        let json = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) },
                          as: UTF8.self)
        guard let data = json.data(using: .utf8) else {
            throw OrtError.session("bad IO JSON")
        }
        let raw: RawIO
        do {
            raw = try JSONDecoder().decode(RawIO.self, from: data)
        } catch {
            throw OrtError.session("couldn't parse IO info: \(error.localizedDescription)")
        }
        let info = IOInfo(
            inputs: raw.inputs.map { TensorSpec(name: $0.name, shape: $0.shape) },
            outputs: raw.outputs.map { TensorSpec(name: $0.name, shape: $0.shape) })
        cachedIO = info
        return info
    }

    private struct RawTensor: Decodable {
        let name: String
        let shape: [Int64]
    }
    private struct RawIO: Decodable {
        let inputs: [RawTensor]
        let outputs: [RawTensor]
    }

    /// Run with one float input, or two when `input1` is given.
    public func run(input0 name: String, data: [Float], shape: [Int64],
                    input1: (name: String, data: [Float], shape: [Int64])? = nil,
                    outputName: String, outputCount: Int) throws -> [Float] {
        guard let h = handle else { throw OrtError.closed }
        precondition(!data.isEmpty && !shape.isEmpty && outputCount > 0)
        var out = [Float](repeating: 0, count: outputCount)
        let rc: Int32 = name.withCString { c0 in
            data.withUnsafeBufferPointer { b0 in
                shape.withUnsafeBufferPointer { s0 in
                    outputName.withCString { co in
                        out.withUnsafeMutableBufferPointer { bo in
                            if let i1 = input1 {
                                return i1.name.withCString { c1 in
                                    i1.data.withUnsafeBufferPointer { b1 in
                                        i1.shape.withUnsafeBufferPointer { s1 in
                                            cort_run(h, c0, b0.baseAddress, s0.baseAddress, Int32(s0.count),
                                                     c1, b1.baseAddress, s1.baseAddress, Int32(s1.count),
                                                     co, bo.baseAddress, Int64(outputCount))
                                        }
                                    }
                                }
                            } else {
                                return cort_run(h, c0, b0.baseAddress, s0.baseAddress, Int32(s0.count),
                                                nil, nil, nil, 0,
                                                co, bo.baseAddress, Int64(outputCount))
                            }
                        }
                    }
                }
            }
        }
        guard rc == 0 else { throw OrtError.inference(String(cString: cort_error())) }
        return out
    }

    /// Run with one float input and several float outputs. Returns each
    /// output trimmed to its produced element count.
    public func runMultiFlat(input0 name: String, data: [Float], shape: [Int64],
                             outputNamesCSV: String,
                             capacities: [Int]) throws -> [[Float]] {
        guard let h = handle else { throw OrtError.closed }
        precondition(!data.isEmpty && !shape.isEmpty && !capacities.isEmpty)
        let total = capacities.reduce(0, +)
        var flat = [Float](repeating: 0, count: total)
        var caps = capacities.map { Int64($0) }
        var counts = [Int64](repeating: 0, count: capacities.count)
        let rc: Int32 = name.withCString { c0 in
            data.withUnsafeBufferPointer { b0 in
                shape.withUnsafeBufferPointer { s0 in
                    outputNamesCSV.withCString { csv in
                        flat.withUnsafeMutableBufferPointer { fb in
                            caps.withUnsafeBufferPointer { cb in
                                counts.withUnsafeMutableBufferPointer { nb in
                                    cort_run_multi_flat(
                                        h, c0, b0.baseAddress, s0.baseAddress, Int32(s0.count),
                                        csv, fb.baseAddress, cb.baseAddress, nb.baseAddress,
                                        Int32(capacities.count))
                                }
                            }
                        }
                    }
                }
            }
        }
        guard rc == 0 else { throw OrtError.inference(String(cString: cort_error())) }
        var out: [[Float]] = []
        var offset = 0
        for (i, cap) in capacities.enumerated() {
            let produced = min(Int(counts[i]), cap)
            out.append(Array(flat[offset ..< offset + produced]))
            offset += cap
        }
        return out
    }
}
