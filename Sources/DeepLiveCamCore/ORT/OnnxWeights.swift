import Foundation

/// Minimal ONNX protobuf reader for the one piece of model metadata the
/// ONNX Runtime C API does not expose: InsightFace's `emap`.
///
/// `model_zoo/inswapper.py` does
///
///     latent = source_face.normed_embedding.reshape((1, -1))
///     latent = numpy.dot(latent, self.emap)
///     latent /= numpy.linalg.norm(latent)
///
/// where `self.emap = numpy_helper.to_array(graph.initializer[-1])`. The map is a
/// 512x512 matrix stored inside the .onnx file (named `buff2fs` in the shipped
/// weights) that **no graph node references**, so ONNX Runtime ignores it and
/// nothing else in the runtime can reach it. Feeding the raw ArcFace embedding
/// instead makes inswapper mostly reproduce its input: the identity barely
/// transfers.
///
/// Only the fields needed for that one lookup are implemented and everything
/// else is skipped by length, so this seeks through a 550 MB file reading a few
/// hundred KB rather than mapping the weights into memory.
public enum OnnxWeights {
    /// A dense float32 matrix stored as an ONNX initializer.
    public struct Matrix: Sendable {
        public let rows: Int
        public let columns: Int
        public let values: [Float] // row-major, `rows * columns` entries

        public init(rows: Int, columns: Int, values: [Float]) {
            self.rows = rows
            self.columns = columns
            self.values = values
        }
    }

    /// The InsightFace embedding map: the last float32 initializer shaped
    /// `side x side`. Returns nil when the file has no such tensor (other
    /// swapper families take the ArcFace embedding directly).
    public static func embeddingMap(at url: URL, side: Int = 512) -> Matrix? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let size = try? handle.seekToEnd(), size > 0, size <= UInt64(Int.max),
              (try? handle.seek(toOffset: 0)) != nil else {
            return nil
        }
        let cursor = Cursor(handle: handle, limit: Int(size))
        return scanModel(cursor, side: side)
    }

    // MARK: - protobuf plumbing

    /// `ModelProto.graph` is field 7.
    private static func scanModel(_ cursor: Cursor, side: Int) -> Matrix? {
        while let tag = cursor.advanceTag() {
            if tag.field == 7, tag.wire == 2 {
                guard let length = cursor.length(), cursor.bound(length) else { return nil }
                let saved = cursor.limit
                cursor.limit = cursor.position + length
                let map = scanGraph(cursor, side: side)
                cursor.limit = saved
                return map
            }
            guard cursor.skip(wire: tag.wire) else { return nil }
        }
        return nil
    }

    /// `GraphProto.initializer` is field 5. The map is the *last* one, matching
    /// InsightFace's `initializer[-1]` and the `_preserve_emap_position` helper
    /// in the Python app's `modules/onnx_optimize.py`.
    private static func scanGraph(_ cursor: Cursor, side: Int) -> Matrix? {
        var found: Matrix?
        while let tag = cursor.advanceTag() {
            guard tag.field == 5, tag.wire == 2 else {
                guard cursor.skip(wire: tag.wire) else { break }
                continue
            }
            guard let length = cursor.length(), cursor.bound(length) else { break }
            let saved = cursor.limit
            let end = cursor.position + length
            cursor.limit = end
            if let tensor = scanTensor(cursor, side: side) { found = tensor }
            cursor.limit = saved
            // scanTensor can bail early; always resume after the whole tensor.
            cursor.seek(to: end)
        }
        return found
    }

    /// `TensorProto`: dims = 1, data_type = 2, float_data = 4, raw_data = 9.
    /// Only tensors that are already known to be the right shape and dtype have
    /// their payload read, which bounds memory to one `side x side` matrix.
    private static func scanTensor(_ cursor: Cursor, side: Int) -> Matrix? {
        var dims: [Int] = []
        var dataType: UInt64 = 0
        var rawRange: (offset: Int, count: Int)?
        var legacyRange: (offset: Int, count: Int)?
        var legacyFloats: [Float] = []
        while let tag = cursor.advanceTag() {
            switch (tag.field, tag.wire) {
            case (1, 2): // packed dims
                guard let length = cursor.length(), let packed = cursor.read(length) else { return nil }
                var index = 0
                while index < packed.count {
                    var value: UInt64 = 0
                    var shift: UInt64 = 0
                    while index < packed.count {
                        let byte = packed[index]
                        index += 1
                        value |= UInt64(byte & 0x7F) << shift
                        if byte & 0x80 == 0 { break }
                        shift += 7
                    }
                    dims.append(Int(value))
                }
            case (1, 0):
                guard let value = cursor.varint() else { return nil }
                dims.append(Int(value))
            case (2, 0):
                guard let value = cursor.varint() else { return nil }
                dataType = value
            case (4, 2): // packed float_data
                guard let length = cursor.length() else { return nil }
                legacyRange = (cursor.position, length)
                guard cursor.advance(length) else { return nil }
            case (4, 5): // repeated float_data
                guard let length = cursor.length(), length == 4 else { return nil }
                guard let bytes = cursor.read(4), dims == [side, side], dataType == 1 else { return nil }
                guard let value = floats(bytes, count: 1) else { return nil }
                legacyFloats.append(value[0])
            case (9, 2): // raw_data
                guard let length = cursor.length() else { return nil }
                rawRange = (cursor.position, length)
                guard cursor.advance(length) else { return nil }
            default:
                guard cursor.skip(wire: tag.wire) else { return nil }
                continue
            }
        }
        // ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT == 1.
        guard dims == [side, side], dataType == 1 else { return nil }
        let count = side * side
        let end = cursor.position
        if let rawRange, rawRange.count == count * 4 {
            cursor.seek(to: rawRange.offset)
            guard let bytes = cursor.read(rawRange.count), let values = floats(bytes, count: count),
                  values.allSatisfy({ $0.isFinite }) else { return nil }
            return Matrix(rows: side, columns: side, values: values)
        }
        if let legacyRange {
            cursor.seek(to: legacyRange.offset)
            guard let bytes = cursor.read(legacyRange.count),
                  let values = floats(bytes, count: legacyRange.count / 4),
                  values.count == count, values.allSatisfy({ $0.isFinite }) else { return nil }
            return Matrix(rows: side, columns: side, values: values)
        }
        if legacyFloats.count == count, legacyFloats.allSatisfy({ $0.isFinite }) {
            return Matrix(rows: side, columns: side, values: legacyFloats)
        }
        return nil
    }

    /// Decode little-endian float32. A protobuf payload has no alignment
    /// guarantee, so the bytes are copied into an aligned `[Float]` instead of
    /// being rebound in place (rebinding traps on an unaligned address).
    private static func floats(_ bytes: [UInt8], count: Int) -> [Float]? {
        guard count >= 0, bytes.count == count * 4 else { return nil }
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { destination in
            guard let base = destination.baseAddress else { return }
            bytes.withUnsafeBytes { source in
                guard let sourceBase = source.baseAddress else { return }
                memcpy(base, sourceBase, bytes.count)
            }
        }
        return out
    }

    /// Seek-based cursor over a protobuf message. Bodies are skipped by moving
    /// the offset, never by reading them, and only the handful of bytes a tag or
    /// varint needs is ever fetched from disk.
    private final class Cursor {
        private let handle: FileHandle
        private var handleOffset = 0
        private(set) var position = 0
        /// End of the message currently being parsed.
        var limit: Int

        init(handle: FileHandle, limit: Int) {
            self.handle = handle
            self.limit = limit
        }

        /// True when `count` bytes fit before the current limit.
        func bound(_ count: Int) -> Bool { position + count <= limit }

        /// Move the logical offset without touching the file.
        func seek(to offset: Int) { position = min(max(0, offset), limit) }

        func advance(_ count: Int) -> Bool {
            guard count >= 0, bound(count) else { return false }
            position += count
            return true
        }

        /// Fetch `count` bytes at the current offset and advance past them.
        func read(_ count: Int) -> [UInt8]? {
            guard count >= 0, bound(count) else { return nil }
            if handleOffset != position {
                guard (try? handle.seek(toOffset: UInt64(position))) != nil else { return nil }
                handleOffset = position
            }
            guard let data = try? handle.read(upToCount: count), data.count == count else {
                return nil
            }
            handleOffset += count
            position += count
            return [UInt8](data)
        }

        func advanceTag() -> (field: Int, wire: Int)? {
            guard position < limit, let tag = varint() else { return nil }
            return (Int(tag >> 3), Int(tag & 0x7))
        }

        func varint() -> UInt64? {
            var result: UInt64 = 0
            var shift: UInt64 = 0
            while position < limit {
                guard let byte = read(1)?.first else { return nil }
                result |= UInt64(byte & 0x7F) << shift
                if byte & 0x80 == 0 { return result }
                shift += 7
                if shift > 63 { return nil }
            }
            return nil
        }

        /// Length prefix of a length-delimited field.
        func length() -> Int? {
            guard let value = varint(), value <= UInt64(limit) else { return nil }
            return Int(value)
        }

        /// Advance past a field of the given wire type.
        func skip(wire: Int) -> Bool {
            switch wire {
            case 0:
                return varint() != nil
            case 1:
                return advance(8)
            case 2:
                guard let count = length() else { return false }
                return advance(count)
            case 5:
                return advance(4)
            default:
                return false
            }
        }
    }
}
