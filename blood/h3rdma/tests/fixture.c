#include <assert.h>

static int links, regions, devices;
static int mmh3_rdma_device_names(char *names, int capacity) {
    assert(capacity == 4);
    strcpy(names, "b");
    strcpy(names + 64, "a");
    return 2;
}
static Mmh3Rdma *mmh3_rdma_open(const char *name, int gid) {
    if (gid != 3 || (*name != 'a' && *name != 'b')) return NULL;
    Mmh3Rdma *d = malloc(sizeof *d);
    d->id = *name - 'a';
    devices++;
    return d;
}
static void mmh3_rdma_close(Mmh3Rdma *d) {
    free(d);
    if (!--devices) assert(!links && !regions);
}
static Mmh3RdmaLink *mmh3_rdma_link_open(Mmh3Rdma *d) {
    Mmh3RdmaLink *l = malloc(sizeof *l);
    l->id = d->id;
    links++;
    return l;
}
static void mmh3_rdma_link_close(Mmh3RdmaLink *l) {
    links--;
    free(l);
}
static int mmh3_rdma_link_address(Mmh3RdmaLink *l, Mmh3RdmaAddress *a) {
    a->queue_pair = 0x228 + l->id;
    a->sequence = 0xee6711;
    a->local_id = 0x1234;
    a->global_id[15] = 229;
    return 0;
}
static int mmh3_rdma_link_connect(Mmh3RdmaLink *l, const Mmh3RdmaAddress *a) {
    return a->queue_pair == 0x228u + l->id && a->sequence == 0xee6711 &&
           a->local_id == 0x1234 && a->global_id[15] == 229 ? 0 : -2;
}
static void *mmh3_rdma_register(Mmh3Rdma *d, void *p, size_t n, uint32_t *k) {
    if (n == 7 && d->id == 1) return NULL;
    *k = 40 + d->id;
    regions++;
    return p;
}
static void mmh3_rdma_unregister(void *p) { regions--; }

static int copy_parts(const Mmh3RdmaPart *p, int n, int ms, int writing) {
    if (ms == 1) return -42;
    assert(ms == 100 && n == 2);
    assert(p[0].bytes == 4096 && p[1].bytes == 4904);
    assert(p[1].remote_address == p[0].remote_address + 4096);
    for (int i = 0; i < n; i++) {
        assert(p[i].link->id == i && p[i].remote_key == 40u + i);
        assert(p[i].local == (char *)p[i].region + 5 + i * 4096);
        void *peer = (void *)(uintptr_t)p[i].remote_address;
        if (writing) memcpy(peer, p[i].local, p[i].bytes);
        else memcpy(p[i].local, peer, p[i].bytes);
    }
    return 0;
}
static int mmh3_rdma_read_all(const Mmh3RdmaPart *p, int n, int ms) {
    return copy_parts(p, n, ms, 0);
}
static int mmh3_rdma_write_all(const Mmh3RdmaPart *p, int n, int ms) {
    return copy_parts(p, n, ms, 1);
}
