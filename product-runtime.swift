// Compile alongside runtime.swift using xcrun swiftc -O -parse-as-library.
// On an Apple M5, pass ops.metal, matmul.metal and the output file. Add "split"
// for a new runtime and shader to check invalid grid rejection and both kernel names.
import Foundation
import Metal

@main
private enum ProductDispatch {
    static func main() throws {
        let args = CommandLine.arguments
        let split = args.count == 5 && args[4] == "split"
        let ops = try String(contentsOfFile: args[1], encoding: .utf8)
        let tensor = try String(contentsOfFile: args[2], encoding: .utf8)
        let context = metalCreate(ops, tensor)!
        defer { metalDestroy(context) }
        precondition(String(cString: metalName(context)).contains("Apple M5"))
        var output = Data()
        func buffer(_ data: [some Any]) -> UnsafeMutableRawPointer {
            data.withUnsafeBytes { metalAlloc(context, $0.count, $0.baseAddress!, 0)! }
        }
        func check(_ rows: Int, _ n: Int, _ flag: Int) {
            let k = 256
            let halves = flag & 16 != 0
            let kernel = halves ? "mpp_int8_halves_inside" : "mpp_int8_inside"
            let length = rows * n / (halves ? 2 : 1)
            let rank = flag & 8 != 0 ? 17 : 0
            let a = buffer((0 ..< (k * rows)).map { Int8($0 % 223 - 111) })
            let b = buffer((0 ..< (k * n)).map { Int8($0 * 31 % 251 - 125) })
            let rs = buffer((0 ..< rows).map { Float($0 % 7 + 1) * 0.002 })
            let os = buffer((0 ..< n).map { Float($0 % 9 + 1) * 0.001 })
            let add = buffer((0 ..< n).map { Float($0 % 17 - 8) * 0.003 })
            let mid = buffer((0 ..< max(1, rows * rank)).map { Float($0 % 11 - 5) * 0.25 })
            let up = buffer((0 ..< max(1, n * rank)).map { Float16($0 % 19 - 9) * 0.125 })
            defer { for p in [a, b, rs, os, add, mid, up] { metalFree(context, p) } }
            var expected: [UInt32]?
            let blocks = ((rows + 127) / 128) * ((n + 127) / 128)
            let params = [rows, n, k, flag, rank, 4].map(UInt32.init)
            for round in 0 ..< 4 {
                let guardWord = UInt32(0x7FC0_0001) + UInt32(round)
                var words = [UInt32](repeating: guardWord, count: length + 256)
                if flag & 4 != 0 {
                    for i in 0 ..< length { words[i] = Float(i % 17 - 8).bitPattern }
                }
                let dst = buffer(words)
                defer { metalFree(context, dst) }
                let buffers = [a, b, dst, rs, os, add, mid, up]
                func call(_ name: String, _ count: Int, _ width: Int, _ groups: Bool = true) -> Int32 {
                    params.withUnsafeBytes {
                        metalDispatch(context, name, buffers, buffers.count, $0.baseAddress!, $0.count, count, width, groups)
                    }
                }
                if split, round == 0 {
                    precondition(call(kernel, blocks, 64) != 0)
                    precondition(call(kernel, blocks, 256, false) != 0)
                    precondition(call(kernel, Int(UInt32.max) / 4 + 1, 256) != 0)
                    precondition(call(kernel, -1, 256) != 0)
                }
                if split, round % 2 == 1 {
                    precondition(call(kernel + "_split", blocks * 4, 64) == 0)
                } else {
                    precondition(call(kernel, blocks, 256) == 0)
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
        for rows in [64, 65, 96, 127, 128, 129, 191, 192, 193, 257, 513] {
            for n in [129, 160, 191, 192, 193, 224, 257] {
                check(rows, n, 1)
                check(rows, n, 15)
            }
            for n in [32, 64, 96, 128, 160, 192, 224, 256, 288] {
                check(rows, n, 27)
            }
        }
        try output.write(to: URL(fileURLWithPath: args[3]), options: .withoutOverwriting)
        print("253 cases, 1012 launches, \(output.count) bytes, split checks \(split)")
    }
}
