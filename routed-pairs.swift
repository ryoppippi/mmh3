// Run on an M5 Max with Metal 4. Build with xcrun swiftc -O.
import Foundation
import Metal

// Pass baseline and candidate matmul.metal files, rounds, comma-separated row counts,
// the head count, sol, vsa or gated, and the percentage of key tiles to keep.
// Uniform and local routes both include tile zero and the query tile itself.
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

func pipe(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func run(_ p: MTLComputePipelineState, _ buffers: [MTLBuffer], _ params: [UInt32], _ groups: Int, _ width: Int) -> Double {
    autoreleasepool {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        for (idx, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: idx) }
        params.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: buffers.count) }
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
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

let rounds = Int(CommandLine.arguments[3])!
let shapes = CommandLine.arguments[4].split(separator: ",").map { Int($0)! }
let labels = ["candidate", "control"]
let cols = 128
let heads = Int(CommandLine.arguments[5])!
let method = CommandLine.arguments[6]
let rate = Int(CommandLine.arguments[7])!
precondition(["sol", "vsa", "gated"].contains(method) && (1 ... 100).contains(rate) && rounds > 0 && rounds % 4 == 0)
let base = "original"
let key = "mpp_sparse_attention_128"
let old = try library(CommandLine.arguments[1])
let new = try library(CommandLine.arguments[2])
precondition(old.makeFunction(name: key + "_split") == nil)
let before = try pipe(old, key)
let trials = try [pipe(new, key + "_split"), pipe(old, key)]
func halves(_ n: Int, _ salt: UInt64) -> MTLBuffer {
    let data = storage(n * 2)
    let words = data.contents().bindMemory(to: UInt64.self, capacity: n / 4)
    var x = salt
    for i in 0 ..< (n / 4) {
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        words[i] = (x & 0x8FFF8FFF8FFF8FFF) | 0x3000300030003000
    }
    return data
}

func upload(_ values: [some Any]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}

func samples(_ n: Int, _ salt: Int) -> MTLBuffer {
    upload((0 ..< n).map { Float((($0 + salt) * salt) % 2039 - 1000) / 1024 })
}

print("method,rows,heads,route,percent,tiles,visits,variant,round,order,original_ms,comparison_ms,outputs_and_guards_equal")
func measure(_ m: Int, _ local: Bool) {
    let tiles = (m + 63) / 64
    precondition(m > 0 && heads > 0 && tiles < 65536)
    let blocks = tiles * heads
    let size = m * heads * cols * 4
    let a = halves(size / 4, 0x719451)
    let b = halves(size / 4, 0x2387A2)
    let c = halves(size / 4, 0x68917B)
    let mean = samples(heads * cols, 7)
    let gate = method == "gated" ? samples(size / 4, 29) : mean
    var tails = [Float](repeating: 0, count: blocks * (cols + 2))
    for i in tails.indices {
        tails[i] = i % (cols + 2) == cols + 1 ? 1 : Float((i * 347) % 919 - 459) / 4096
    }
    let tail = upload(tails)
    let starts = upload((0 ..< tiles).map { UInt32(64 * $0) })
    let lengths = upload((0 ..< tiles).map { UInt32(min(64, m - 64 * $0)) })
    var routes = [UInt16](repeating: UInt16.max, count: blocks * tiles)
    var counts = [UInt32](repeating: 0, count: blocks)
    var seed = UInt32(0x12895)
    for group in 0 ..< blocks {
        let tile = group % tiles
        for target in 0 ..< tiles {
            seed ^= seed << 13
            seed ^= seed >> 17
            seed ^= seed << 5
            let keep = local ? abs(target - tile) < max(1, tiles * rate / 200) : Int(seed % 100) < rate
            if keep || target == 0 || target == tile {
                routes[group * tiles + Int(counts[group])] = UInt16(target)
                counts[group] += 1
            }
        }
    }
    let route = upload(routes)
    let count = upload(counts)
    let visits = counts.reduce(0,+)
    let pattern = local ? "local" : "random"
    let dims: [UInt32] = [UInt32(tiles), UInt32(heads), method == "sol" ? 0 : 1, method == "gated" ? 1 : 0, (Float(1.442695) / sqrt(128)).bitPattern]
    let result = storage(size + 256)
    let changed = storage(size + 256, 25)
    let guardA = [UInt8](repeating: 255, count: 256)
    let guardB = [UInt8](repeating: 25, count: 256)
    func one(_ p: MTLComputePipelineState, _ label: String, _ out: MTLBuffer) -> Double {
        let split = label == "candidate"
        return run(p, [a, b, c, out, starts, lengths, route, count, tail, mean, gate], dims, blocks * (split ? 2 : 1), split ? 64 : 128)
    }
    func equal() -> Bool {
        precondition(memcmp(result.contents() + size, guardA, 256) == 0 && memcmp(changed.contents() + size, guardB, 256) == 0)
        return memcmp(result.contents(), changed.contents(), size) == 0
    }
    _ = one(before, base, result)
    let values = result.contents().bindMemory(to: Float.self, capacity: size / 4)
    for i in 0 ..< (size / 4) { precondition(values[i].isFinite) }
    for (label, trial) in zip(labels, trials) {
        memset(changed.contents(), 25, size)
        _ = one(trial, label, changed)
        precondition(equal(), "initial \(label) \(m)")
    }
    for j in 0 ..< rounds {
        for d in labels.indices {
            let i = (d + j) % labels.count
            let label = labels[i]
            let newFirst = ((j % 4) < 2) != (d == 0)
            memset(result.contents(), 255, size)
            memset(changed.contents(), 25, size)
            let p0 = newFirst ? one(trials[i], label, changed) : one(before, base, result)
            let p1 = newFirst ? one(before, base, result) : one(trials[i], label, changed)
            let ok = equal()
            precondition(ok && p0 > 0 && p1 > 0)
            let data = [method, String(m), String(heads), pattern, String(rate), String(tiles), String(visits), label, String(j), newFirst ? "BA" : "AB", String(newFirst ? p1 : p0), String(newFirst ? p0 : p1), "yes"]
            print(data.joined(separator: ","))
            fflush(stdout)
        }
    }
}

for m in shapes {
    for local in [false, true] { autoreleasepool { measure(m, local) }}
}
