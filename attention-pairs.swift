// Run on an M5 Max with Metal 4. Build with xcrun swiftc -O.
import Foundation
import Metal

// Pass the two matmul.metal files, the pair count and comma-separated query counts.
// HEADS, KV, NWIN and EXTRA control query heads, key/value heads, windows and additional keys.
// An independent original-versus-original pair tracks clock and cache variation.
precondition(CommandLine.arguments.count == 5)
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { fatalError() }
precondition(device.name.contains("Apple M5"))
let options = MTLCompileOptions()
options.mathMode = .safe
options.languageVersion = .version4_0
options.preprocessorMacros = ["FRAGMENT_PAIRS": NSNumber(value: 0)]
func library(_ path: String) throws -> MTLLibrary {
    let src = try String(contentsOf: URL(fileURLWithPath: path), encoding:.utf8)
    return try device.makeLibrary(source:src, options:options)
}
func pipe(_ lib:MTLLibrary, _ name:String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function:lib.makeFunction(name:name)!)
}
func run(_ p:MTLComputePipelineState, _ buffers:[MTLBuffer], _ params:[UInt32], _ groups:Int, _ width:Int) -> Double {
    autoreleasepool {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        for (idx,b) in buffers.enumerated(){enc.setBuffer(b,offset:0,index:idx)}
        params.withUnsafeBytes{ enc.setBytes($0.baseAddress!,length:$0.count,index:buffers.count) }
        enc.dispatchThreadgroups(MTLSize(width:groups,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error=cb.error { fatalError(error.localizedDescription) }
        return 1000 * (cb.gpuEndTime - cb.gpuStartTime)
    }
}
func storage(_ n:Int,_ fill:UInt8=0xff) -> MTLBuffer {
    let b = device.makeBuffer(length:n,options:.storageModeShared)!
    memset(b.contents(),Int32(fill),n)
    return b
}

let rounds=Int(CommandLine.arguments[3])!
let shapes=CommandLine.arguments[4].split(separator:",").map{Int($0)!}
let labels=["candidate","control"]
let cols=128
let heads=Int(ProcessInfo.processInfo.environment["HEADS"] ?? "56")!
let kvHeads=Int(ProcessInfo.processInfo.environment["KV"] ?? String(heads))!
let windows=Int(ProcessInfo.processInfo.environment["NWIN"] ?? "1")!
let diffKeys=Int(ProcessInfo.processInfo.environment["EXTRA"] ?? "0")!
let optionsN=Int(ProcessInfo.processInfo.environment["SCALE"] ?? "1")!
precondition(kvHeads>0 && heads%kvHeads==0 && windows>0)
let base="original"
let key="mpp_attention_unmasked_128"
let old=try library(CommandLine.arguments[1])
let new=try library(CommandLine.arguments[2])
precondition(old.makeFunction(name:key+"_split")==nil)
let before=try pipe(old,key)
let trials=[try pipe(new,key+"_split"),try pipe(old,key)]
func halves(_ n:Int, _ salt:UInt64)->MTLBuffer {
    let data=storage(n*2)
    let words=data.contents().bindMemory(to:UInt64.self,capacity:n/4)
    var x=salt
    for i in 0..<(n/4) {
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        words[i] = (x & 0x8fff8fff8fff8fff) | (optionsN==1 ? 0x3000300030003000 : 0x4000400040004000)
    }
    return data
}
print("rows,keys,heads,kv_heads,windows,cols,variant,pass,order,initial_ms,changed_ms,equal")
func measure(_ m:Int) {
    let n=m+diffKeys
    precondition(m>0 && n>0)
    let a=halves(windows*m*heads*cols,0x719451)
    let b=halves(windows*n*kvHeads*cols,0x2387a2)
    let c=halves(windows*n*kvHeads*cols,0x68917b)
    let size=windows*m*heads*cols*4
    let result=storage(size+256),changed=storage(size+256,25)
    let guardA=[UInt8](repeating:255,count:256),guardB=[UInt8](repeating:25,count:256)
    let dims=[n,heads,kvHeads,cols,0,m].map(UInt32.init)
    func one(_ p:MTLComputePipelineState,_ label:String,_ out:MTLBuffer)->Double {
        let split=label=="candidate"
        let blocks=(m+63)/64
        return run(p,[a,b,c,out],dims,windows*heads*blocks*(split ? 2:1),split ? 64:128)
    }
    func equal()->Bool {
        precondition(memcmp(result.contents()+size,guardA,256)==0 && memcmp(changed.contents()+size,guardB,256)==0)
        return memcmp(result.contents(),changed.contents(),size)==0
    }
    _=one(before,base,result)
    for (label,trial) in zip(labels,trials) {
        memset(changed.contents(),25,size)
        _=one(trial,label,changed)
        precondition(equal(),"initial \(label) \(m)")
    }
    for j in 0..<rounds {
        for d in labels.indices {
            let i=(d+j)%labels.count
            let label=labels[i]
            let newFirst = (i+j)%2==1
            memset(result.contents(),255,size)
            memset(changed.contents(),25,size)
            let p0=newFirst ? one(trials[i],label,changed) : one(before,base,result)
            let p1=newFirst ? one(before,base,result) : one(trials[i],label,changed)
            let ok=equal()
            precondition(ok && p0>0 && p1>0)
            print("\(m),\(n),\(heads),\(kvHeads),\(windows),\(cols),\(label),\(j),\(newFirst ? "BA":"AB"),\(newFirst ? p1:p0),\(newFirst ? p0:p1),\(ok)")
            fflush(stdout)
        }
    }
}
for m in shapes {autoreleasepool{measure(m)}}
