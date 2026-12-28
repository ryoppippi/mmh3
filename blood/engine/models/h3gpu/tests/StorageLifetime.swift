import Foundation
import Metal

@main
private enum StorageLifetime {
    static func main() {
        // A long-lived worker can keep the outer pool until the process exits.
        autoreleasepool {
            let device = gpuCreate("#include <metal_stdlib>\nkernel void noop() {}", "")!
            let bytes = 4096
            let handle = gpuAlloc(device, bytes, nil)!
            weak var buffer: AnyObject?
            autoreleasepool {
                buffer = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
            }
            precondition(buffer != nil)
            precondition(gpuStorage(handle, bytes - 1) == nil)
            let storage = gpuStorage(handle, bytes)!
            storage.storeBytes(of: UInt32(137), as: UInt32.self)
            var result: UInt32 = 0
            precondition(gpuRead(handle, &result, MemoryLayout<UInt32>.stride) == 0)
            precondition(result == 137)
            gpuMarkWeight(handle)
            gpuFree(device, handle)
            // Weight buffers must not stay in the activation pool after release.
            precondition(buffer == nil, "Weight allocation lingered in activation pool")
            gpuDestroy(device)
            if buffer != nil {
                print("The Metal allocation outlived its device and its last owner")
                exit(1)
            }
        }
    }
}
