#include <algorithm>
#include <cstddef>
#include <cstdint>

struct Candidate {
    std::uint32_t id;
    float score;
};

// Ruach compares only scores. Both sorts affect which token IDs survive
// when a nucleus cuts through an equal-score run.
extern "C" std::size_t am_yue2_sampling_order(void* storage, std::size_t size, std::size_t k) {
    auto* first = static_cast<Candidate*>(storage);
    const auto better = [](const Candidate& a, const Candidate& b) { return a.score > b.score; };
    std::partial_sort(first, first + k, first + size, better);
    const float threshold = first[k - 1].score;
    auto* end = std::remove_if(first, first + size, [threshold](const Candidate& c) { return c.score < threshold; });
    std::sort(first, end, better);
    return static_cast<std::size_t>(end - first);
}
