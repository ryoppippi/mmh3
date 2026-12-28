import Foundation
import Metal

// Run on an M5 Max with the repository root as the first argument.
// Force both schedules at 64 rows too so the dispatch boundary can be checked.
let dir = URL(fileURLWithPath: CommandLine.arguments[1])
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError()
}

let options = MTLCompileOptions()
options.mathMode = .safe
options.languageVersion = .version4_0
options.preprocessorMacros = ["FRAGMENT_PAIRS": NSNumber(value: 0)]
func library(_ path: String) throws -> MTLLibrary {
    let src = try String(contentsOf: dir.appendingPathComponent(path), encoding: .utf8)
    return try device.makeLibrary(source: src, options: options)
}

let base = try library("crates/mmh3-metal/kernels/matmul.metal")
func pipe(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func run(_ p: MTLComputePipelineState, _ buffers: [MTLBuffer], _ params: [UInt32], _ groups: Int, _ reps: Int = 1) -> Double {
    autoreleasepool {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        for (idx, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: idx) }
        params.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: buffers.count) }
        for _ in 0 ..< reps { enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)) }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { fatalError(error.localizedDescription) }
        return 1000 * (cb.gpuEndTime - cb.gpuStartTime) / Double(reps)
    }
}

func median(_ data: [Double]) -> Double {
    let t = data.sorted()
    return (t[data.count / 2] + t[(data.count - 1) / 2]) * 0.5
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

func runShape(_ m: Int, _ n: Int, _ k: Int) throws {
    precondition(n % 32 == 0 && k % 256 == 0 && n * k % (256 * 16) == 0)
    let a = values(m * k, 0x1327661)
    let b = values(n * k, 0x76A5CC7)
    let scales = storage(m * 4, 0x3B)
    let outputs = storage(n * 4, 0x3D)
    print("shape \(m)x\(n)x\(k)")
    let grid = ((m + 127) / 128) * ((n + 127) / 128)
    let standard = m < 64 ? "mpp_int8" : "mpp_int8_inside"
    let fast = m <= 64 ? "mpp_int8_short" : "mpp_int8_inside"
    let ngrp = m <= 64 ? (n + 255) / 256 : grid
    let reps = n * k < 2097152 ? 96 : 8
    var variants: [(String, MTLComputePipelineState, MTLBuffer, Int)] = try [("plain", pipe(base, standard), b, grid)]
    if m <= 64 { try variants.append(("short", pipe(base, fast), b, ngrp)) }
    let results = variants.map { _ in storage(m * n * 4) }
    let ps: [UInt32] = [UInt32(m), UInt32(n), UInt32(k), 1, 0, 4]
    func bench(_ idx: Int) -> Double {
        let (_, pipeline, buf, groups) = variants[idx]
        return run(pipeline, [a, buf, results[idx], scales, outputs, scales, scales, scales], ps, groups, reps)
    }
    for i in variants.indices { _ = bench(i) }
    let src = results[0].contents().bindMemory(to: Float.self, capacity: m * n)
    for j in 0 ..< (m * n) { precondition(src[j].isFinite) }
    var times = Array(repeating: [Double](), count: variants.count)
    for r in 0 ..< 24 {
        let ids = r % 2 == 0 ? Array(variants.indices) : Array(variants.indices.reversed())
        for idx in ids { times[idx].append(bench(idx)) }
    }
    for i in variants.indices {
        let equal = memcmp(results[0].contents(), results[i].contents(), m * n * 4) == 0
        precondition(equal)
        let med = median(times[i])
        print("\(variants[i].0) equal=\(equal) median=\(med) min=\(times[i].min()!) ratio=\(median(times[0]) / med) samples=\(times[i])")
    }
    fflush(stdout)
}

for (m, n, k) in [(1, 32, 256), (3, 128, 2048), (5, 256, 1024), (47, 128, 5376), (47, 512, 5376), (47, 1024, 5376), (47, 2048, 5376), (47, 5120, 5120), (47, 21504, 5376), (47, 5376, 14336), (1, 5376, 14336), (61, 5376, 14336), (63, 5376, 5376), (64, 5376, 5376), (64, 21504, 5376), (64, 5376, 14336), (61, 28672, 5376)] {
    try autoreleasepool { try runShape(m, n, k) }
}
