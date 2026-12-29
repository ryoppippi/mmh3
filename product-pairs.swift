// Run on an M5 Max with Metal 4. Build with xcrun swiftc -O.
// Pass the baseline matmul.metal, the candidate matmul.metal and a LoRA rank (0, 17 or 128).
// A second baseline measures noise. Every pair reads the same operands with different output buffers.
import Foundation
import Metal

precondition(CommandLine.arguments.count == 4)
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError()
}

precondition(device.name.contains("Apple M5"))
let options = MTLCompileOptions()
options.mathMode = .safe
options.languageVersion = .version4_0
options.preprocessorMacros = ["FRAGMENT_PAIRS": NSNumber(value: 0)]
func library(_ path: String) throws -> MTLLibrary {
    let src = try String(contentsOf: URL(fileURLWithPath: path), encoding: .utf8)
    return try device.makeLibrary(source: src, options: options)
}

let original = try library(CommandLine.arguments[1])
let candidate = try library(CommandLine.arguments[2])
func pipe(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func run(_ p: MTLComputePipelineState, _ buffers: [MTLBuffer], _ params: [UInt32], _ groups: Int, _ parts: Int) -> Double {
    autoreleasepool {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        for (idx, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: idx) }
        params.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: buffers.count) }
        enc.dispatchThreadgroups(MTLSize(width: groups * parts, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256 / parts, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { fatalError(error.localizedDescription) }
        return 1000 * (cb.gpuEndTime - cb.gpuStartTime)
    }
}

func storage(_ n: Int, _ fill: UInt8 = 0xFF) -> MTLBuffer {
    let b = device.makeBuffer(length: n, options: .storageModeShared)!
    memset(b.contents(), Int32(fill), n)
    return b
}

func values(_ n: Int, _ salt: UInt64) -> MTLBuffer {
    let b = storage(n)
    let vals = b.contents().bindMemory(to: UInt64.self, capacity: n / 8)
    var seed = salt
    for i in 0 ..< (n / 8) {
        seed ^= seed << 13
        seed ^= seed >> 7
        seed ^= seed << 17
        vals[i] = seed
    }
    return b
}

let rank = Int(CommandLine.arguments[3])!
precondition([0, 17, 128].contains(rank))
let layers = 5
func profile(_ op: String, _ m: Int, _ n: Int, _ k: Int, _ rounds: Int) throws {
    let halves = op == "fc1"
    let kernel = halves ? "mpp_int8_halves_inside" : "mpp_int8_inside"
    let baseline = try pipe(original, kernel)
    let trial = try pipe(candidate, kernel + "_split")
    let weights = (0 ..< layers).map { values(n * k, UInt64(0x74535 + $0)) }
    let a = values(m * k, 0x3021665)
    func floats(_ count: Int, _ mul: Float, _ bias: Float) -> MTLBuffer {
        let data = storage(count * 4)
        let p = data.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0 ..< count {
            p[i] = bias + Float((i * 997 + 497) % 2017 - 1008) / 1009 * mul
        }
        return data
    }
    let scales = floats(m, 0.001, 0.004)
    let outputs = floats(n, 0.002, 0.003)
    let mid = floats(max(1, rank * m), 0.5, 0)
    let addBias = rank == 128
    let bias = floats(n, 0.2, 0)
    let up = storage(max(1, rank * n) * 2)
    let upPtr = up.contents().bindMemory(to: Float16.self, capacity: max(1, rank * n))
    for i in 0 ..< (rank * n) {
        upPtr[i] = Float16(Float((i * 139 + 107) % 919 - 459) / 1024.0)
    }

    let grid = ((m + 127) / 128) * ((n + 127) / 128)
    let size = m * n * (halves ? 2 : 4)
    let guardSize = 256
    let ref = storage(size + guardSize)
    let cand = storage(size + guardSize, 0x1A)
    let flags = 1 | (rank > 0 ? 8 : 0) | (addBias ? 2 : 0) | (halves ? 16 : 0)
    let params = [UInt32(m), UInt32(n), UInt32(k), UInt32(flags), UInt32(rank), 4]
    func one(_ split: Bool, _ out: MTLBuffer, _ w: Int) -> Double {
        run(split ? trial : baseline, [a, weights[w], out, scales, outputs, bias, mid, up], params, grid, split ? 4 : 1)
    }
    let sentinels = [UInt8](repeating: 0x1A, count: guardSize)
    let refGuard = [UInt8](repeating: 0xFF, count: guardSize)
    for r in -2 ..< rounds {
        let w = abs(r) % layers
        for c in 0 ..< 2 {
            let changed = (r + c) % 2 == 0
            let first = ((r % 4) < 2) != (c == 0)
            memset(ref.contents(), 0xFF, size)
            memset(cand.contents(), 0x1A, size)
            let x = first ? one(changed, cand, w) : one(false, ref, w)
            let y = first ? one(false, ref, w) : one(changed, cand, w)
            precondition(x > 0 && y > 0)
            precondition(memcmp(ref.contents(), cand.contents(), size) == 0)
            precondition(memcmp(ref.contents() + size, refGuard, guardSize) == 0)
            precondition(memcmp(cand.contents() + size, sentinels, guardSize) == 0)
            if r < 0 { continue }
            let label = changed ? "candidate" : "control"
            let order = first ? "BA" : "AB"
            let line = [op, String(m), String(n), String(k), String(rank), String(addBias), label, String(r), String(w), order, String(first ? y : x), String(first ? x : y), "yes"]
            print(line.joined(separator: ","))
            fflush(stdout)
        }
    }
}

print("op,rows,outputs,depth,rank,bias,variant,round,weight,order,original_gpu_ms,comparison_gpu_ms,outputs_and_guards_equal")
for rows in [64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257] {
    for n in [129, 160, 191, 193, 225, 257] {
        try autoreleasepool { try profile("tail", rows, n, 256, 4) }
    }
    for n in [32, 64, 96, 128, 160, 192, 224, 256, 288] {
        try autoreleasepool { try profile("fc1", rows, n, 256, 4) }
    }
}

for rows in [64, 65, 128, 129, 565, 1090, 4162, 5571, 6053] {
    try autoreleasepool { try profile("out", rows, 5376, 7168, 12) }
    try autoreleasepool { try profile("fc1", rows, 28672, 5376, 12) }
    try autoreleasepool { try profile("fc2", rows, 5376, 14336, 12) }
}
