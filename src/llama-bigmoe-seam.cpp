// Layla: BigMoeOnEdge seam.
//
// BigMoeOnEdge calls two entry points of Helldez/llama.cpp 54f0c1202 ("llama: MoE cache on a device the
// host writes in place - fills, read-ahead, lend to large batches, warm"). That commit was written on
// upstream dd6b0fadf and conflicts with the MoE cache as upstream reworked it afterwards (#33612,
// #33698, #33963, #33966, #34038), so it is not merged here. These definitions keep BigMoeOnEdge
// linking and report the feature as unavailable, which both callers handle: an in-place fill that is
// refused falls back to uploads, and a warm of zero experts records nothing. Upstream's own MoE cache
// is untouched. llama_context_params::moe_cache_read_ahead and moe_cache_lend are accepted and ignored.
//
// Layla never arms the device cache (MoeStreamConfig::device_cache_mb stays 0), so nothing is lost
// today. When BigMoeOnEdge moves its llama.cpp base past those commits: delete this file, its line in
// CMakeLists.txt and the seam block in include/llama.h, then cherry-pick the rebased commit.

#include "llama.h"

bool llama_set_moe_cache_fill(struct llama_context * /*ctx*/, llama_moe_cache_fill_fn /*fn*/, void * /*user_data*/) {
    return false;
}

size_t llama_moe_cache_warm(struct llama_context * /*ctx*/, const uint32_t * /*keys*/, size_t /*n*/) {
    return 0;
}
