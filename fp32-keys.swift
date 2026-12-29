import Foundation
import Metal

// Build with swiftc -O and pass the repository root as the first argument.
// Both schedules are forced even for shapes that would select the original.
let root = URL(fileURLWithPath: CommandLine.arguments[1])
let text = try String(contentsOf: root.appendingPathComponent("crates/mmh3-metal/kernels/ops.metal"), encoding: .utf8)
guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fatalError("Metal unavailable")
}

let opt = MTLCompileOptions()
opt.mathMode = .safe
let lib = try dev.makeLibrary(source: text, options: opt)
struct Candidate {
    let qs: Int
    let pipeline: MTLComputePipelineState
    init(_ name: String, _ qs: Int) throws {
        self.qs = qs
        guard let fn = lib.makeFunction(name: name) else {
            fatalError("Missing kernel \(name)")
        }
        pipeline = try fn.device.makeComputePipelineState(function: fn)
        precondition(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 256)
    }
}

let cases = try [Candidate("attention_128", 8), Candidate("attention_unmasked_128", 32)]
func data(_ n: Int, _ seed: UInt32, _ scale: Float) -> MTLBuffer {
    let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
    let p = b.contents().bindMemory(to: Float.self, capacity: n)
    var x = seed
    for i in 0 ..< n {
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        p[i] = Float(Int32(bitPattern: x)) * (scale / 2147483648)
    }
    return b
}

func measure(_ dims: [Int]) {
    let m = dims[0]
    let n = dims[1]
    let h = dims[2]
    let kh = dims[3]
    let w = dims[4]
    let rep = dims[5]
    let rounds = dims[6]
    let scale = dims.count > 7 ? Float(dims[7]) : 2
    let p = [UInt32(n), UInt32(h), UInt32(kh), 128, 0, UInt32(m)]
    let q = data(m * h * 128 * w, 520993, scale)
    let k = data(n * kh * 128 * w, 509129, 2)
    let v = data(n * kh * 128 * w, 123541, 1)
    let gold = dev.makeBuffer(length: q.length + 256, options: .storageModeShared)!
    let dst = dev.makeBuffer(length: q.length + 256, options: .storageModeShared)!
    func run(_ c: Candidate, _ y: MTLBuffer, _ count: Int) -> Double {
        autoreleasepool {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(c.pipeline)
            for (i, b) in [q, k, v, y].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            p.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 4) }
            let groups = (m + c.qs - 1) / c.qs * h * w
            for _ in 0 ..< count {
                enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.status == .completed, "\(String(describing: cb.error))")
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000 / Double(count)
        }
    }
    memset(gold.contents(), 0x71, gold.length)
    _ = run(cases[0], gold, 1)
    for c in cases {
        memset(dst.contents(), 0x92, dst.length)
        memset(dst.contents() + q.length, 0x71, 256)
        _ = run(c, dst, 1)

        precondition(memcmp(dst.contents(), gold.contents(), dst.length) == 0, "FP32 mismatch or overwritten guard \(dims)")
        precondition((0 ..< 256).allSatisfy { (gold.contents() + q.length).load(fromByteOffset: $0, as: UInt8.self) == 0x71 })
    }
    let shared = m >= 64 && m * h * w >= 2048
    for r in 0 ..< rounds {
        let first = (r % 4 == 0 || r % 4 == 3) ? 0 : 1
        var elapsed = [0.0, 0.0]
        for index in [first, 1 - first] { elapsed[index] = run(cases[index], dst, rep) }
        precondition(elapsed[0] > 0 && elapsed[1] > 0)
        print((dims.map(String.init) + [String(r + 1), first == 0 ? "original" : "shared", String(shared), String(elapsed[0]), String(elapsed[1]), "true"]).joined(separator: ","))
        fflush(stdout)
    }
}

print("queries,keys,heads,kv_heads,windows,repeats,rounds,query_scale,round,first,selected,original_ms,shared_ms,bytes_and_guard_equal")
let shapes = [
    [1, 127, 8, 1, 2, 50, 8, 2],
    [9, 9, 56, 56, 3, 50, 8, 1],
    [23, 35, 4, 1, 1, 50, 8, 1],
    [32, 33, 56, 7, 1, 50, 8, 3],
    [33, 31, 56, 56, 1, 50, 8, 2],
    [63, 317, 64, 8, 1, 5, 8, 2],
    [64, 317, 31, 1, 1, 10, 8, 2],
    [64, 317, 32, 1, 1, 10, 8, 2],
    [65, 317, 16, 4, 2, 10, 8, 2],
    [95, 17, 32, 4, 1, 10, 8, 2],
    [96, 317, 56, 56, 1, 8, 8, 2],
    [128, 317, 16, 2, 1, 10, 8, 2],
    [257, 1, 32, 8, 1, 50, 8, 2],
    [295, 295, 56, 56, 1, 4, 8, 2],
    [514, 316, 4, 1, 1, 4, 8, 2],
    [1024, 317, 1, 1, 1, 5, 8, 2],
    [1024, 317, 2, 1, 1, 5, 8, 2],
    [1049, 1049, 56, 56, 1, 1, 8, 2],
    [1072, 1072, 56, 56, 1, 1, 8, 16],
    [129, 4096, 56, 56, 2, 1, 8, 3],
    [2048, 2048, 56, 56, 1, 1, 8, 2],
    [4128, 4128, 56, 56, 1, 1, 8, 2],
    [5412, 5412, 56, 56, 1, 1, 8, 2],
    [6053, 6053, 56, 56, 1, 1, 8, 2],
]
for shape in shapes { autoreleasepool { measure(shape) } }
