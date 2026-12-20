import pytest

from research.capacita import MAX_CONTEXT, MIB, request_bytes
from research.capacita2 import ceiling, max_prompt, scores, workspace


def test_index_floor_and_chunk_bound():
    assert scores(MAX_CONTEXT, 2048) == 528 * MIB
    assert scores(MAX_CONTEXT // 2, 8192) == 264 * MIB
    assert scores(65536, 256) == 66 * MIB
    assert scores(65537, 256) == 256 * 1025 * 66 * 4


def test_resident_span_and_scratch():
    short = workspace(MAX_CONTEXT, 0, 2048, 8)
    long = workspace(MAX_CONTEXT, 0, 8192, 4)
    assert long - short == 6144 * (117248 + 10320) + 16384 * (36864 + 4)
    assert workspace(MAX_CONTEXT, 2, 2048, 8) == short + 6144


def test_ceiling_rounding_and_caps():
    def room(slots=8, cache=8192, granule=2):
        return ceiling(MAX_CONTEXT, slots, 0, 2048, 8, 32768, 5760, cache, 1024, granule)
    assert room(1) == 5248 * MIB
    assert room() == 12084 * MIB
    assert room(cache=4096) == room() + 4096 * MIB
    assert room(granule=8) == 12080 * MIB
    assert room(cache=24000) < 0


@pytest.mark.parametrize('capacity', [139264, 270336, MAX_CONTEXT])
@pytest.mark.parametrize('mtp', [0, 2])
@pytest.mark.parametrize('granule', [2*MIB, 8*MIB])
@pytest.mark.parametrize('slots', [8, 16, 64])
def test_max_prompt_boundary(capacity, mtp, granule, slots):
    pool = 8192 * MIB
    output = 8192

    def need(prompt):
        return request_bytes(capacity, prompt, output, 'fp8', mtp, granule)

    for full in [0, 1]:
        count = slots - full
        available = pool - full * need(capacity - output)
        p = max_prompt(capacity, slots, mtp, output, pool, full, granule)
        if p:
            assert count * need(p) <= available
        if p < capacity - output:
            assert count * need(p + 1) > available


def test_pool_minimum_and_exact_fit():
    with pytest.raises(ValueError):
        max_prompt(MAX_CONTEXT, 8, 2, 8192, 6526 * MIB, 0)
    assert max_prompt(MAX_CONTEXT, 8, 2, 8192, 6528 * MIB, 1) == 0
    assert max_prompt(MAX_CONTEXT, 16, 2, 8192, 8192 * MIB, 1) == 7676
    assert max_prompt(MAX_CONTEXT, 8, 2, 8192, 8 * 6528 * MIB, 0) == 1040384


def test_shared_verification_memory_all_round_widths():
    from research.capacita2 import BASE, SHARED, state_bytes

    for slots in range(1, 65):
        for mtp in range(4):
            rows = max(mtp if n == 1 else int(n <= 3 and mtp > 0) * n
                       for n in range(1, slots + 1))
            delta = 28416000 if mtp else 28409856
            assert state_bytes(slots, mtp, SHARED) == (slots*2 + rows)*delta
            assert state_bytes(slots, mtp, SHARED) <= state_bytes(slots, mtp, BASE)
    with pytest.raises(ValueError):
        state_bytes(1, 2, 'unknown')


def test_shared_trail_changes_sixteen_slot_feasibility():
    from research.capacita2 import BASE, SHARED

    def pool(tag):
        return ceiling(MAX_CONTEXT, 16, 2, 2048, 8, 32768, 6400, 8192, 1024, release=tag)

    need = 6528*MIB + 15*request_bytes(MAX_CONTEXT, 32768, 8192, 'fp8', 2)
    assert need == 10428*MIB
    assert pool(BASE) == 10118*MIB < need
    assert pool(SHARED) == 10904*MIB > need
    assert max_prompt(MAX_CONTEXT, 16, 2, 8192, need, 1) == 33276
