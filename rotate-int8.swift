// Build on macOS with swiftc -O rotate-int8.swift -o bench
// Run ./bench /path/to/checkout 1,256,0,96,12 8,256,2,96,12 16,5376,2,96,12 64,5376,2,64,16 64,7168,2,64,16 64,14336,2,48,16 128,5376,2,64,16 128,7168,2,48,16 128,14336,2,36,16 384,5376,2,32,16 128,5376,1,64,12 64,5376,0,48,12 128,14336,0,24,12 129,14592,0,24,12 1057,5376,0,12,12 2048,5376,0,8,12 3037,5376,0,6,12 4162,5376,0,4,12 6053,5376,0,4,12 384,7168,1,32,16 64,5376,1,64,16 16,5376,1,64,12 32,5376,2,64,12 48,7168,2,64,12 16,7168,2,64,12 8,14336,2,64,12 128,25600,2,24,12 1,5376,0,24,16 16,5376,0,24,16 32,5376,0,24,16 63,7168,0,24,16 64,7168,0,24,16 64,14336,0,24,16 256,7168,0,24,16 512,7168,0,24,16 2048,7168,0,24,16 64,14592,0,24,16
// Each group specifies rows, columns, storage (0 FP32, 1 FP16, 2 BF16), repeats, pairs.
// FP32 includes the old staging copy to byte offset 113. The other inputs include a load.
// Force both paths even outside the selected range to expose the crossover.
// Timing uses Metal GPU timestamps and checks the entire output after each pair.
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
let load = try pipe("convert_float"), rotate = try pipe("hadamard")
let pack = try pipe("pack_linear_input"), fused = try pipe("rotate_pack_int8")
let copy = try pipe("copy_bytes")
func make(_ bytes:Int) -> MTLBuffer {
    dev.makeBuffer(length: bytes, options: .storageModeShared)!
}
func probe(_ dims:[Int]) {
    let rows = dims[0], cols = dims[1], dtype = dims[2]
    let n = rows * cols, count = dims[3], rounds = dims[4]
    precondition(cols%256 == 0 && (0...2).contains(dtype))
    let array = make(n*4), tmp = make(n*4), raw = dtype==0 ? array : make(n*2)
    let offset = dtype==0 ? 113 : 0
    let staging = make(n)
    let gold = [make(n+offset+256),make(rows*4+256)]
    let cand = gold.map { make($0.length) }
    var x:UInt32 = 379953
    for i in 0..<n {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5
        let v = i < cols && rows>1 ? Float(0) : Float(Int32(bitPattern:x))*(1.0/2147483648)
        if dtype==0 {raw.contents().storeBytes(of:v,toByteOffset:i*4,as:Float.self)}
        else {
            let y = dtype==1 ? Float16(v).bitPattern : UInt16(v.bitPattern >> 16)
            raw.contents().storeBytes(of:y,toByteOffset:i*2,as:UInt16.self)
        }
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
                if useFusion {run(fused,[raw]+out,[cols,dtype,offset],rows)}
                else {
                    if dtype != 0 {run(load,[raw,array],[n,dtype,0],n/256)}
                    run(rotate,[array,tmp],[0],n/256)
                    run(pack,[tmp,offset>0 ? staging:out[0],out[1]],[cols,1,0],rows)
                    if offset>0 {run(copy,[staging,out[0]],[n,0,offset],n/256)}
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
        precondition((0..<offset).allSatisfy {gold[0].contents().load(fromByteOffset:$0,as:UInt8.self)==0x71})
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
    memset(cand[0].contents(),0x71,offset)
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
