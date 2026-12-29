// Compile alongside runtime.swift with xcrun swiftc -O -parse-as-library.
// Pass ops.metal, matmul.metal and an empty output path. Add "split" only
// when the runtime and shader both support the planar split entry point.
import Foundation
import Metal

@main
private enum QKVDispatch {
    static func main() throws {
        let args = CommandLine.arguments
        let split = args.count == 5 && args[4] == "split"
        let ops = try String(contentsOfFile: args[1], encoding: .utf8)
        let tensor = try String(contentsOfFile: args[2], encoding: .utf8)
        let context = metalCreate(ops, tensor)!
        defer { metalDestroy(context) }
        precondition(String(cString: metalName(context)).contains("Apple M5"))
        var output = Data()
        var cases = 0
        func buffer(_ data: [some Any]) -> UnsafeMutableRawPointer {
            data.withUnsafeBytes { metalAlloc(context, $0.count, $0.baseAddress!, 0)! }
        }
        func check(_ rows: Int, _ columns: Int, _ pairs: Int, _ rank: Int, _ band: Int, _ interleaved: Bool) {
            let depth = 256
            let n = columns * 384
            let dim = interleaved ? 64 : 128
            precondition(pairs * 2 <= dim)
            let kernel = interleaved ? "mpp_int8_qkv_per_head_64" : "mpp_int8_qkv_inside"
            let length = rows * columns * 128
            let a = buffer((0 ..< (depth * rows)).map { Int8($0 % 223 - 111) })
            let b = buffer((0 ..< (depth * n)).map { Int8($0 * 31 % 251 - 125) })
            let rs = buffer((0 ..< rows).map { Float($0 % 7 + 1) * 0.002 })
            let os = buffer((0 ..< n).map { Float($0 % 9 + 1) * 0.001 })
            let add = buffer((0 ..< n).map { Float($0 % 17 - 8) * 0.003 })
            let mid = buffer((0 ..< max(1, rows * rank)).map { Float($0 % 29 - 14) * 0.25 })
            let up = buffer((0 ..< max(1, n * rank)).map { Float16($0 % 19 - 9) * 0.125 })
            let qn = buffer((0 ..< dim).map { Float($0 % 13 + 1) * 0.375 })
            let kn = buffer((0 ..< dim).map { Float($0 % 11 + 2) * 0.25 })
            let angles = buffer((0 ..< max(1, rows * pairs)).map { Float(($0 * 107) % 2017 - 1008) * 0.01 })
            let inputs = [a, b, rs, os, add, mid, up, qn, kn, angles]
            defer { for p in inputs { metalFree(context, p) } }
            let blocks = ((rows + 127) / 128) * (3 * columns)
            let flags = 1 | (rows % 2 == 1 ? 2 : 0) | (rank == 0 ? 0 : 8)
            let params = [rows, columns, depth, flags, rank, band, pairs].map(UInt32.init) + [Float(1e-5).bitPattern]
            var expected: [UInt16]?
            for round in 0 ..< 4 {
                let guardWord = UInt16(0x7E01 + round)
                var words = [UInt16](repeating: guardWord, count: length + 128)
                let outputs = (0 ..< 3).map { _ in buffer(words) }
                defer { for p in outputs { metalFree(context, p) } }
                let buffers = inputs + outputs
                func call(_ name: String, _ count: Int, _ width: Int, _ groups: Bool = true) -> Int32 {
                    params.withUnsafeBytes {
                        metalDispatch(context, name, buffers, buffers.count, $0.baseAddress!, $0.count, count, width, groups)
                    }
                }
                if split, !interleaved, round < 2 {
                    precondition(call(kernel, blocks, 128) != 0)
                    precondition(call(kernel, blocks, 256, false) != 0)
                    precondition(call(kernel, Int(UInt32.max) / 2 + 1, 256) != 0)
                    precondition(call(kernel, -1, 256) != 0)
                }
                if split, !interleaved, round % 2 == 1 {
                    precondition(call(kernel + "_split", blocks * 2, 128) == 0)
                } else {
                    precondition(call(kernel, blocks, 256) == 0)
                }
                precondition(metalSynchronize(context) == 0)
                var actual = [UInt16]()
                actual.reserveCapacity(length * 3)
                for dst in outputs {
                    words.withUnsafeMutableBytes { metalRead(dst, $0.baseAddress!, $0.count) }
                    precondition(words.suffix(128).allSatisfy { $0 == guardWord })
                    precondition(words.prefix(length).allSatisfy { Float16(bitPattern: $0).isFinite })
                    actual.append(contentsOf: words.prefix(length))
                }
                if let expected {
                    precondition(actual == expected)
                } else {
                    expected = actual
                    actual.withUnsafeBytes { output.append(contentsOf: $0) }
                }
            }
            cases += 1
        }
        for rows in [64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 321, 384, 449, 511, 512, 513, 576, 577, 1090] {
            for pairs in [0, 1, 47, 48, 49, 64] {
                check(rows, 1, pairs, 0, 4, false)
            }
            check(rows, 3, 48, 17, 4, false)
            check(rows, 2, 48, 16, 1, false)
            check(rows, 2, 24, 17, 4, true)
        }
        try output.write(to: URL(fileURLWithPath: args[3]), options: .withoutOverwriting)
        print("\(cases) cases, \(4 * cases) launches, \(output.count) bytes, split checks \(split)")
    }
}
