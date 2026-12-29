// Compile alongside runtime.swift using xcrun swiftc -O -parse-as-library.
// On an Apple M5, pass ops.metal, matmul.metal and the output file. Add "split"
// for a new runtime and shader to check invalid grid rejection and both kernel names.
import Foundation
import Metal

@main
private enum RoutedDispatch {
    static func main() throws {
        let args = CommandLine.arguments
        let split = args.count == 5 && args[4] == "split"
        let ops = try String(contentsOfFile: args[1], encoding: .utf8)
        let tensor = try String(contentsOfFile: args[2], encoding: .utf8)
        let context = metalCreate(ops, tensor)!
        defer { metalDestroy(context) }
        precondition(String(cString: metalName(context)).contains("Apple M5"))
        let kernel = "mpp_sparse_attention_128"
        var output = Data()
        func buffer(_ data: [some Any]) -> UnsafeMutableRawPointer {
            data.withUnsafeBytes { metalAlloc(context, $0.count, $0.baseAddress!, 0)! }
        }
        var cases = 0
        func check(_ lengths: [Int], _ heads: Int, _ mode: Int, _ lead: Int) {
            let tiles = lengths.count
            let rows = lengths.reduce(0,+)
            let qSize = (lead + rows) * heads * 128
            let blocks = tiles * heads
            var starts = [UInt32]()
            var index = lead
            for n in lengths {
                starts.append(UInt32(index))
                index += n
            }
            var routes = [UInt16](repeating: UInt16.max, count: blocks * tiles)
            var counts = [UInt32]()
            for i in 0 ..< blocks {
                var count = 0
                for j in 0 ..< tiles where i % tiles == j || (i * 3 + j) % 5 < 2 {
                    routes[i * tiles + count] = UInt16(j)
                    count += 1
                }
                counts.append(UInt32(count))
            }
            func samples(_ size: Int, _ salt: Int) -> [Float] {
                (0 ..< size).map { i in Float(((i + salt) * salt) % 2039 - 1000) / 1024 }
            }
            let q = buffer(samples(qSize, 19).map(Float16.init))
            let k = buffer(samples(qSize, 7).map(Float16.init))
            let v = buffer(samples(qSize, 41).map(Float16.init))
            var tail = samples(blocks * 130, 73)
            for i in 0 ..< blocks { tail[i * 130 + 129] = Float(1 + i % 4) }
            let aux = [buffer(starts), buffer(lengths.map(UInt32.init)), buffer(routes), buffer(counts), buffer(tail), buffer(samples(heads * 128, 5)), buffer(samples(qSize, 23))]
            defer { for b in [q, k, v] + aux { metalFree(context, b) } }
            var expected: [UInt32]?
            let params: [UInt32] = [UInt32(tiles), UInt32(heads), mode == 0 ? 0 : 1, mode == 2 ? 1 : 0, (Float(1.442695) / sqrt(128)).bitPattern]
            cases += 1
            for round in 0 ..< 4 {
                let guardWord = UInt32(0x7FC0_0001) + UInt32(round)
                var words = [UInt32](repeating: guardWord, count: qSize + 256)
                let dst = buffer(words)
                defer { metalFree(context, dst) }
                let buffers = [q, k, v, dst] + aux
                func call(_ name: String, _ count: Int, _ width: Int, _ groups: Bool = true) -> Int32 {
                    params.withUnsafeBytes {
                        metalDispatch(context, name, buffers, buffers.count, $0.baseAddress!, $0.count, count, width, groups)
                    }
                }
                if split, round == 0 {
                    precondition(call(kernel, blocks, 64) != 0)
                    precondition(call(kernel, blocks, 128, false) != 0)
                    precondition(call(kernel, Int(UInt32.max) / 2 + 1, 128) != 0)
                    precondition(call(kernel, -1, 128) != 0)
                }
                if split, round % 2 == 1 {
                    precondition(call(kernel + "_split", blocks * 2, 64) == 0)
                } else {
                    precondition(call(kernel, blocks, 128) == 0)
                }
                precondition(metalSynchronize(context) == 0)
                words.withUnsafeMutableBytes { metalRead(dst, $0.baseAddress!, $0.count) }
                precondition(words.suffix(256).allSatisfy { $0 == guardWord })
                words.removeLast(256)
                let offset = lead * heads * 128
                precondition(words.prefix(offset).allSatisfy { $0 == guardWord })
                words.removeFirst(offset)
                precondition(words.allSatisfy { Float(bitPattern: $0).isFinite })
                if let expected {
                    precondition(words == expected)
                } else {
                    expected = words
                    words.withUnsafeBytes { output.append(contentsOf: $0) }
                }
            }
        }
        for mode in 0 ... 2 {
            for n in [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64] {
                check([n], 1, mode, 0)
                check([64, 64, n], 3, mode, 0)
                check([n, 1, 32, 33, 48, 49, 64, 16, 47, 63], 4, mode, 123)
            }
        }
        try output.write(to: URL(fileURLWithPath: args[3]), options: .withoutOverwriting)
        print("\(cases) shapes, \(cases * 4) launches, \(output.count) bytes, split checks \(split)")
    }
}
