#include "runtime.h"

// One short synthetic layout. Each invocation must trip exactly one detector.
int main(int argc, char **argv) {
    using namespace emu;
    const int test = atoi(argv[1]);
    gap = test == 0 ? pad : 0;
    slots = 2;
    for (int i = 0; i < 3; ++i) bands[i] = (i + 1) * (pad + 16);
    stride = bands[2];
    void *storage = nullptr;
    assert(alloc(&storage, stride * slots) == cudaSuccess);
    workspace = static_cast<unsigned char *>(storage);
    for (Run block(1, 1, 16); block.next();) {
        Off offset(0);
        auto *data = emu_arena_ptr<unsigned char>(dyn, offset);
        offset += 8;
        switch (test) {
            case 0: data[8] = 0; break;
            case 1: data[16] = 0; break;
            case 2: workspace[stride * slots] = 0; break;
            case 3: workspace[stride] = 0; break;
            default: workspace[bands[test - 4] - pad] = 0;
        }
    }
}
