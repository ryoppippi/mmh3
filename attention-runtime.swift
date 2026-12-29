// Compile alongside runtime.swift using xcrun swiftc -O -parse-as-library.
// On an Apple M5, pass ops.metal, matmul.metal and the output file. Add "split"
// for a new runtime and shader to check invalid grid rejection and both kernel names.
import Foundation
import Metal

@main
private enum AttentionDispatch {
    static func main() throws {
        let args = CommandLine.arguments
        let split = args.count == 5 && args[4] == "split"
        let ops = try String(contentsOfFile: args[1], encoding: .utf8)
        let tensor = try String(contentsOfFile: args[2], encoding: .utf8)
        let context = metalCreate(ops, tensor)!
        defer { metalDestroy(context) }
        precondition(String(cString: metalName(context)).contains("Apple M5"))
        let kernel = "mpp_attention_unmasked_128"
        var output = Data()
        func buffer(_ data: [some Any]) -> UnsafeMutableRawPointer {
            data.withUnsafeBytes { metalAlloc(context, $0.count, $0.baseAddress!, 0)! }
        }
        func check(_ rows: Int, _ keys: Int, _ windows: Int, _ heads: Int, _ kv: Int) {
            let dim = 128
            func input(_ size: Int, _ salt: Int) -> UnsafeMutableRawPointer {
                var numbers = [Float16](repeating: 0, count: size)
                for i in numbers.indices {
                    numbers[i] = Float16(((i + salt) % 1699 * salt) % 2039 - 1000) / 1024
                }
                return buffer(numbers)
            }
            let qSize = rows * dim * windows * heads
            let kSize = keys * dim * windows * kv
            let q = input(qSize, 19)
            let k = input(kSize, 7)
            let v = input(kSize, 41)
            defer { for b in [q, k, v] { metalFree(context, b) } }
            var expected: [UInt32]?
            let blocks = (rows + 63) / 64 * windows * heads
            let params = [keys, heads, kv, dim, 0, rows].map(UInt32.init)
            for round in 0 ..< 4 {
                let guardWord = UInt32(0x7FC0_0001) + UInt32(round)
                var words = [UInt32](repeating: guardWord, count: qSize + 256)
                let dst = buffer(words)
                defer { metalFree(context, dst) }
                let buffers = [q, k, v, dst]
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
                precondition(words.allSatisfy { Float(bitPattern: $0).isFinite })
                if let expected {
                    precondition(words == expected)
                } else {
                    expected = words
                    words.withUnsafeBytes { output.append(contentsOf: $0) }
                }
            }
        }
        for rows in [1, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129, 192, 193] {
            check(rows, rows + 31, 2, 4, 1)
            check(rows, 64, 3, 4, 2)
        }
        try output.write(to: URL(fileURLWithPath: args[3]), options: .withoutOverwriting)
        print("40 shapes, 160 launches, \(output.count) bytes, split checks \(split)")
    }
}
