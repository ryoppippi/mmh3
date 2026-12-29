// Compile with swiftc -O activation-control.swift -o bench
// Run from the old checkout, b8ceb8e. Use that same checkout as the first argument for control.
// For screen and confirm use the candidate checkout. Reverse the list of groups for confirm.
// ./bench /path/to/checkout 64,5376,1,64,16 1025,5376,1,16,16 4162,5376,1,6,16 6053,5376,1,6,16 256,5376,0,32,16 2048,5376,0,16,16 1057,14336,3,10,16 2048,14336,3,6,16 1057,14336,2,8,16 1024,25600,3,4,16
// Groups give rows, columns, flags (bit 0 INT8, bit 1 gated), repeats and pairs.
// Equality is checked before and after the timed series for each shape.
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
let before = try String(contentsOf: URL(fileURLWithPath:"crates/mmh3-metal/kernels/ops.metal"),encoding:.utf8)
let oldLib = try dev.makeLibrary(source:before, options:options)
let original = try dev.makeComputePipelineState(function:oldLib.makeFunction(name:"rotate_pack_linear_input")!)
let fused = try pipe("rotate_pack_linear_input")
func make(_ bytes:Int) -> MTLBuffer {
    dev.makeBuffer(length: bytes, options: .storageModeShared)!
}
func probe(_ dims:[Int]) {
    let rows = dims[0], cols = dims[1], dtype = dims[2]
    let n = rows * cols, count = dims[3], rounds = dims[4]
    let gated = dtype >> 1, int8 = dtype % 2
    let offset = 0
    let raw = make(n*4*(1+gated))
    let gold = [make(n*(2-int8)+256),make(rows*4+256)]
    let cand = gold.map { make($0.length) }
    var x:UInt32 = 379953
    for i in 0..<(n*(1+gated)) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5
        let v = i < cols*(1+gated) && rows>1 ? Float(0) : Float(Int32(bitPattern:x))*(1.0/2147483648)
        raw.contents().storeBytes(of:v,toByteOffset:i*4,as:Float.self)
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
                run(useFusion ? fused:original,[raw]+out,[cols,int8,gated],rows)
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
        print("\(rows),\(cols),\(dtype),\(count),\(i+1),\(first ? "original":"fused"),\(first ? a:b),\(first ? b:a),true")
    }
    compare()
    fflush(stdout)
}
print("rows,cols,type,repeats,pair,first,original_us,fused_us,bytes_and_guard_equal")
for v in CommandLine.arguments.dropFirst(2) {
    autoreleasepool {probe(v.split(separator:",").map{Int($0)!})}
}
