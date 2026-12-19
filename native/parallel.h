#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// SequenceCore has a single scheduling thread. State belongs to one engine.
namespace mn5_parallel {
struct Policy {
    bool interactive = false;
    bool refresh = false;
    std::uint32_t limit = 2048;
    unsigned quick = 0;
    std::array<unsigned, 4> age{};

    explicit Policy(bool nano) {
        interactive = nano && std::getenv("MN5_INTERACTIVE_V1");
        refresh = nano && std::getenv("MN5_REFRESH_V1");
    }

    // Only the contested path uses this limit. Preserve smaller checkpoint steps.
    std::uint32_t size(std::uint32_t available, bool competing) const {
        return interactive && competing ? std::min(limit, available) : available;
    }

    // Estimate from full steps only. Hysteresis avoids growth on short tails.
    void observe(std::uint32_t rows, double elapsed) {
        if (rows < limit || elapsed <= 0) return;
        if (elapsed > .40) {
            limit = std::max(512u, limit / 2);
            quick = 0;
        } else if (elapsed < .15) {
            if (++quick >= 3) {
                limit = std::min(2048u, limit * 2);
                quick = 0;
            }
        } else {
            quick = 0;
        }
    }

    // Only eligible multi-row rounds count. Preserve the solo controller.
    bool reprobe(std::size_t rows) {
        if (!refresh || rows < 2 || rows >= age.size()) return false;
        auto& count = age[rows];
        if (count++ < 256) return false;
        count = 1;
        return true;
    }
};
}
