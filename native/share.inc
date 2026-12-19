    // Both requests must be eligible for the existing exact host cache. No
    // mutable GPU state is aliased. The store revalidates the prefix on restore.
    void mn5_share(Request& r) {
        if (!mn5_policy.interactive || !reuse_prefixes || !store.enabled() ||
            !r.reusable || r.branches || !r.media.empty() || !r.anchor_at) return;
        for (auto& slot : slots) {
            auto* peer = slot.request.get();
            if (!peer || peer == &r || peer->decoding || !peer->reusable ||
                peer->branches || !peer->media.empty() || !peer->anchor_at) continue;
            const auto common = departure(peer->prompt_tokens, peer->media, r);
            const auto at = std::min({common, r.anchor_at - 1, peer->anchor_at - 1});
            if (at <= peer->prefilled || at < r.prefilled + 2048u) continue;
            for (Request* target : {peer, &r}) {
                auto& marks = target->shared_at;
                auto pos = std::lower_bound(marks.begin(), marks.end(), at);
                if (pos == marks.end() || *pos != at) marks.insert(pos, at);
            }
        }
    }

    // A follower may have an earlier private checkpoint. Packing even a few
    // fresh rows now closes its late-restore window before the leader publishes.
    bool mn5_pending(const Request& lead, const Request& other) const {
        if (!mn5_policy.interactive || other.reused != other.prefilled ||
            !lead.reusable || !other.reusable || !lead.media.empty() ||
            !other.media.empty() || !reuse_prefixes || !store.enabled()) return false;
        for (auto at : lead.shared_at) {
            if (at <= lead.prefilled || at < other.prefilled + 2048u ||
                !std::binary_search(other.shared_at.begin(), other.shared_at.end(), at)) continue;
            return std::equal(lead.prompt_tokens.begin(), lead.prompt_tokens.begin() + at,
                              other.prompt_tokens.begin());
        }
        return false;
    }
