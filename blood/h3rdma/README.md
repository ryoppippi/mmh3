# h3rdma

Blood 0.0.25 host bindings for the existing mmh3 RoCE transport. The package
uses C and Blood only. Run the commands below from the repository root.

## Hardware-free tests

```sh
export BLOOD="$PWD/target/tenx/blood/blood" BLOOD_TOOLCHAIN=local BLOOD_JOBS=1
bash blood/h3rdma/test-host.sh
```

The script builds isolated copies in `target/tenx/rdma-work`. One exercises
the unavailable backend. The other substitutes fixture verbs symbols with
two paths and copies between registered buffers in the same process. Tests
cover path ordering, partial registration cleanup, wire bytes, keys, offsets,
page splitting, ownership, range checks and transfer failure. They do not
exercise libibverbs, network communication, DMA or real completion timing.

## Building for an application

macOS builds the unavailable backend directly. On 64-bit little-endian Linux
with libibverbs headers and library, build the shared library before linking
or running the Blood application.

```sh
bash blood/h3rdma/build-linux.sh --verbs
lib="$PWD/target/tenx/rdma-work/lib"
export LIBRARY_PATH="$lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
```

Use `--unavailable` in place of `--verbs` for a Linux build without libibverbs.
Both variants write the same library path. Rebuild after changing the bridge
or `crates/mmh3-rdma/src/rdma.c`. The verbs build includes that file directly.
The fixture is only enabled by the test script.

## Using the host

Provide `h3rdma.Native` and use the typed functions in `src/rdma.blood`.
The raw service assumes trusted pointers, lengths and indices. Keep handles
on a single thread. Use a separate link for each peer and reuse regions on
the same device.

1. `devices()` returns sorted device names as byte vectors. Use
   `open([], DEFAULT_GLOBAL_ID)` for up to four active paths or pass a single
   name without a trailing NUL. The default GID index is 3. With no usable
   ports, `open` fails with `Error.Unavailable`. Keep the socket transport
   available for this case.
2. Create a link with `link(d)`. Exchange `addresses(l)` over the control
   socket and call `connect(mut l, peers)` on both ends. Each h3wire address
   is exactly 26 bytes, with little-endian queue pair, sequence and local ID
   followed by the 16 global ID bytes. Peer path counts must match.
3. `register(d, size)` owns a zeroed, stable native allocation. Use `put` and
   `get` to copy byte slices. Share `address(r)`, `bytes(r)` and
   `remote_keys(r)` with trusted peers only. The address and keys match
   h3wire's u64 and Vec<u32> fields.
4. Use `write_out` or `read_into` with a local offset and the exact remote
   start address. `read_from` uses local offset zero. The last path carries
   the remainder after splitting on 4 KiB boundaries. The caller checks
   remote capacity and coordinates access over the socket. Non-positive
   timeouts disable the native deadline. Values above 2,147,483 ms would
   overflow the native microsecond conversion and are rejected.
5. Schedule `defer close(move d)`, `defer unlink(move l)` and
   `defer unregister(move r)` immediately after each acquisition. Stop peer
   access before unregistering. Links and regions retain their device.
   After a native connect or transfer failure the bridge destroys the queue
   pairs. Release the failed link and negotiate a new one before reuse.

The package does not implement socket negotiation, peer synchronisation or
application fallback policy. Real Linux builds and two-host transfers require
separate validation.
