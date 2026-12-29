import Foundation
import Metal
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { fatalError("Missing GPU") }
let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let source = try String(contentsOf: dir.appendingPathComponent("crates/mmh3-metal/kernels/matmul.metal"), encoding:.utf8)
let opts = MTLCompileOptions()
opts.languageVersion = .version4_0
opts.mathMode = .safe
opts.preprocessorMacros = ["FRAGMENT_PAIRS": NSNumber(value: 0)]
let library = try device.makeLibrary(source:source,options:opts)
struct Candidate {
    let name:String
    let rows:Int
    let cols:Int
    let pipeline:MTLComputePipelineState
    init(_ name:String, _ rows:Int, _ cols:Int) throws {
        self.name=name
        self.rows=rows
        self.cols=cols
        pipeline=try library.device.makeComputePipelineState(function:library.makeFunction(name:name)!)
        precondition(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= rows*cols/64)
    }
}
let cases = [try Candidate("mpp_int8_inside",128,128),try Candidate("mpp_int8_narrow",64,32)]
func data(_ length:Int,_ seed:UInt64) -> MTLBuffer {
    let buf=device.makeBuffer(length:length,options:.storageModeShared)!
    let p=buf.contents().bindMemory(to: UInt64.self,capacity:length/8)
    var x=seed
    for i in 0..<(length/8) {
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        p[i]=x
    }
    return buf
}
func scale(_ length:Int) -> MTLBuffer {
    let b=device.makeBuffer(length:length*4,options:.storageModeShared)!
    let p=b.contents().bindMemory(to:Float.self,capacity:length)
    for i in 0..<length { p[i]=Float(i%107+1)/16492.8 }
    return b
}
func measure(_ m:Int,_ n:Int,_ k:Int,_ rounds:Int) throws {
    let variants=cases.filter { $0.name=="mpp_int8_inside" || $0.cols<=n }
    let copies=max(2,min(8,134217728/(m*k)))
    let left=data(m*k*copies,355327), right=data(n*k*copies,850873)
    let dst=device.makeBuffer(length:m*n*4+256,options:.storageModeShared)!
    let gold=device.makeBuffer(length:m*n*4+256,options:.storageModeShared)!
    let s=scale(m), t=scale(n)
    let params=[UInt32(m),UInt32(n),UInt32(k),1,0,4]
    func run(_ v:Candidate, _ y:MTLBuffer,_ count:Int) -> Double {
        autoreleasepool {
            let cb=queue.makeCommandBuffer()!, enc=cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(v.pipeline)
            for (i,b) in [left,right,y,s,t,s,s,s].enumerated(){ enc.setBuffer(b,offset:0,index:i) }
            params.withUnsafeBytes { enc.setBytes($0.baseAddress!,length:$0.count,index:8) }
            let grid=MTLSize(width:((m+v.rows-1)/v.rows)*((n+v.cols-1)/v.cols),height:1,depth:1)
            let threads=MTLSize(width:v.rows*v.cols/64,height:1,depth:1)
            for j in 0..<count {
                enc.setBufferOffset((j%copies)*m*k,index:0)
                enc.setBufferOffset((j%copies)*n*k,index:1)
                enc.dispatchThreadgroups(grid,threadsPerThreadgroup:threads)
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.status == .completed,"\(String(describing: cb.error))")
            return (cb.gpuEndTime-cb.gpuStartTime)*1e6/Double(count)
        }
    }
    memset(gold.contents(),0x49,gold.length)
    _=run(variants[0],gold,1)
    for v in variants {
        memset(dst.contents(),0x8f,dst.length)
        memset(dst.contents()+m*n*4,0x49,256)
        _=run(v,dst,1)
        guard memcmp(dst.contents(),gold.contents(),dst.length)==0 else {
            print("mismatch",m,n,k,v.name)
            exit(2)
        }
    }
    let reps=m>9000 ? 4 : (m<2000 ? 20:10)
    var samples=Array(repeating:[Double](),count:variants.count)
    for pass in 0..<rounds {
        for j in 0..<variants.count {
            let index=pass%4==0 || pass%4==3 ? j:variants.count-j-1
            samples[index].append(run(variants[index],dst,reps))
        }
    }
    let results=Dictionary(uniqueKeysWithValues:zip(variants.map{$0.name},samples))
    let record:[String:Any]=["m":m,"n":n,"k":k,"reps":reps,"us":results]
    let bytes=try JSONSerialization.data(withJSONObject:record,options:[.sortedKeys])
    print(String(decoding:bytes,as:UTF8.self))
    fflush(stdout)
}
for (m,n) in [(64,32),(65,33),(127,64),(128,73),(129,97),(193,128),(1084,128),(4156,128),(5541,64),(6053,64),(6192,128),(37757,64)] {
    for k in (m<1000 ? [256,512]:[5376,7168,14336]) {
        try measure(m,n,k,20)
    }
}
