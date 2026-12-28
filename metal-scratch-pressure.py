"""Build a pressure probe next to the shared Rust and Blood Metal runtime.

Run on Apple silicon with Xcode. Pass a checkout's native/runtime.swift and
a new build directory. Run the resulting probe with kernels/ops.metal.
The test uses a 4 MiB pool, a 2 MiB submission budget and a zero working-set
target to exercise pressure without exhausting real device memory. Compare
731e725 with 03b5fc1. The first two checks fail on the former, all pass on
the latter. Both checkouts use real Metal buffers and command completion.
"""

import subprocess
import sys
from pathlib import Path


def replace(text, original, new):
    assert text.count(original) == 1, original
    return text.replace(original, new)


runtime, folder = map(Path, sys.argv[1:])
folder.mkdir()
source = runtime.read_text()
source = replace(
    source,
    "poolLimit = min(Int(device.recommendedMaxWorkingSetSize) / 4, 8 << 30)",
    "poolLimit = 4 << 20",
)
source = replace(
    source,
    "syncBudget = min(max(256 << 20, poolLimit / 8), 512 << 20)",
    "syncBudget = 2 << 20",
)
source = replace(
    source, "let share = Int(device.recommendedMaxWorkingSetSize)", "let share = 0"
)
probe = folder / "Pressure.swift"
probe.write_text(
    source
    + """
extension Context {
    fileprivate func check() throws -> Bool {
        let original = device.makeBuffer(length: 4096, options: .storageModeShared)!
        let transfer = try command().makeBlitCommandEncoder()!
        transfer.fill(buffer: original, range: 0..<4096, value: 23)
        transfer.endEncoding()
        recycle(original)
        let target = try allocate(4096, access: .host)!
        let kept = original === target && submissions == 1 && inFlight.isEmpty &&
            target.contents().load(as: UInt8.self) == 23
        print("post-sync reuse", kept, "allocations", allocations, "reuse", reuses)
        let small = device.makeBuffer(length: 256 << 10, options: .storageModeShared)!
        let big = device.makeBuffer(length: 3584 << 10, options: .storageModeShared)!
        let rejected = device.makeBuffer(length: 1 << 20, options: .storageModeShared)!
        let second = try command().makeBlitCommandEncoder()!
        second.fill(buffer: big, range: 0..<big.length, value: 13)
        second.endEncoding()
        recycle(small)
        recycle(big)
        recycle(rejected)
        let retained = pool.count == 2 && pooledBytes == big.length + small.length
        print("failed admission preserved pool", retained, "pooled bytes", pooledBytes)
        try synchronize()
        recycle(rejected)
        let replaced = pooledBytes == rejected.length && pool.count == 1
        print("completed entries can be evicted", replaced)
        return kept && retained && replaced
    }
}

@main
enum Pressure {
    static func main() throws {
        let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
        let ctx = try Context(source: source, tensorSource: "")
        if try !ctx.check() { exit(3) }
    }
}
"""
)
subprocess.run(
    [
        "xcrun",
        "swiftc",
        "-parse-as-library",
        "-O",
        str(probe),
        "-o",
        str(folder / "probe"),
    ],
    check=True,
)
