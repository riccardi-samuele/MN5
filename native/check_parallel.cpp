// Compile with -I/path/to/patched/ninfer/src -Inative. No GPU or weights required.
#include "parallel.h"
#include "runtime/contract/mtp_adaptive.h"
#include <iostream>

int main() {
    for (bool refresh : {false, true}) {
        ninfer::runtime::BatchSpeculationGate gate;
        mn5_parallel::Policy policy(false);
        policy.refresh = refresh;
        int plain = 0;
        for (int step = 0; step < 64 + 8192; ++step) {
            if (policy.reprobe(2)) gate.mn5_restart(2);
            const bool mtp = gate.speculates(2);
            if (step >= 64 && !mtp) ++plain;
            const double seconds = step < 64 ? .020 : (mtp ? .018 : .008);
            gate.observe(2, mtp ? 3 : 2, seconds);
        }
        std::cout << "refresh=" << refresh << " plain steps after transition=" << plain << '\n';
        if (refresh ? plain < 7000 : plain != 0) return 1;
    }
}
