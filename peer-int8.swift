// Build on macOS with swiftc -O peer-int8.swift -o bench
// Run ./bench /path/to/checkout 16,5376,0,48,12 63,5376,0,48,12 64,5376,0,48,16 64,7168,0,48,16 64,14336,0,32,16 128,5376,0,48,16 564,5376,0,24,16 565,5376,0,24,16 1057,5376,0,12,16 2048,5376,0,8,16 3037,5376,0,6,16 4162,5376,0,4,16 6053,5376,0,4,16 2048,7168,0,6,16 16,5376,1,48,12 63,5376,1,48,12 64,5376,1,48,16 64,7168,1,48,16 64,14336,1,32,16 128,5376,1,48,16 564,5376,1,24,16 565,5376,1,24,16 1057,5376,1,12,16 2048,5376,1,8,16 2048,7168,1,6,16
// Groups give rows, columns, type (0 peer input, 1 adapter input), repeats and pairs.
// Both paths read FP32 without a staging copy into the destination.
// Compare all result bytes including scale and guards after each paired timing.
import Foundation
import Metal

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let source = try String(contentsOf: root.appendingPathComponent("crates/mmh3-metal/kernels/ops.metal"), encoding: .utf8)
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let options = MTLCompileOptions()
options.mathMode = .safe
let lib = try dev.makeLibrary(source: source, options: options)
func pipe(_ name: String) throws -> MTLComputePipelineState {
    let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
    precondition(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 256)
    return p
}
let rotate = try pipe("hadamard"), pack = try pipe("pack_linear_input")
let peer = try pipe("rotate_pack_linear_input"), weight = try pipe("rotate_pack_int8")
func make(_ bytes:Int) -> MTLBuffer {
    dev.makeBuffer(length: bytes, options: .storageModeShared)!
}
func probe(_ dims:[Int]) {
    let rows = dims[0], cols = dims[1], dtype = dims[2]
    let n = rows * cols, count = dims[3], rounds = dims[4]
    precondition(cols % 256 == 0 && (0...1).contains(dtype))
    let array = make(n*4), tmp = make(n*4)
    let gold = [make(n+256),make(rows*4+256)]
    let cand = gold.map { make($0.length) }
    var x:UInt32 = 379953
    for i in 0..<n {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5
        let v = i < cols && rows>1 ? Float(0) : Float(Int32(bitPattern:x))*(1.0/2147483648)
        array.contents().storeBytes(of:v,toByteOffset:i*4,as:Float.self)
    }
    func dispatch(_ useFusion:Bool,_ out:[MTLBuffer],_ rep:Int) -> Double {
        autoreleasepool {
            let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
            func run(_ op:MTLComputePipelineState, _ inputs:[MTLBuffer], _ p:[Int], _ groups:Int) {
                enc.setComputePipelineState(op)
                for (i,b) in inputs.enumerated() { enc.setBuffer(b,offset:0,index:i) }
                p.map{UInt32($0)}.withUnsafeBytes{enc.setBytes($0.baseAddress!,length:$0.count,index:inputs.count)}
                enc.dispatchThreadgroups(MTLSize(width:groups,height:1,depth:1),
                                          threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
            }
            for _ in 0..<rep {
                if useFusion {
                    if dtype == 0 {run(peer,[array]+out,[cols,1,0],rows)}
                    else {run(weight,[array]+out,[cols,0,0],rows)}
                }
                else {
                    run(rotate,[array,tmp],[0],n/256)
                    run(pack,[tmp]+out,[cols,1,0],rows)
                }
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.status == .completed,"\(String(describing:cb.error))")
            return 1e6*(cb.gpuEndTime-cb.gpuStartTime)/Double(rep)
        }
    }
    func compare() {
        for (a,b) in zip(gold,cand) {
            precondition(memcmp(a.contents(),b.contents(),a.length)==0,"Mismatch \(dims)")
            precondition((0..<256).allSatisfy {(a.contents()+a.length-256).load(fromByteOffset:$0,as:UInt8.self)==0x71})
        }
    }
    for (a,b) in zip(gold,cand) {
        memset(a.contents(),0x71,a.length)
        memset(b.contents(),0x92,b.length)
        memset(b.contents()+b.length-256,0x71,256)
    }
    _ = dispatch(false,gold,1)
    _ = dispatch(true,cand,1)
    compare()
    for i in 0..<rounds {
        let first = (i%4==0 || i%4==3)
        let a = dispatch(!first,first ? gold:cand,count)
        let b = dispatch(first,first ? cand:gold,count)
        compare()
        print("\(rows),\(cols),\(dtype),\(count),\(i+1),\(first ? "original":"fused"),\(first ? a:b),\(first ? b:a),true")
    }
    fflush(stdout)
}
print("rows,cols,type,repeats,pair,first,original_us,fused_us,bytes_and_guard_equal")
for v in CommandLine.arguments.dropFirst(2) {
    autoreleasepool {probe(v.split(separator:",").map{Int($0)!})}
}
