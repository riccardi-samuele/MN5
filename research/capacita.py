"""Nano v4 text-only state, in bytes. No weights, CUDA, workspace or expert cache."""
import argparse

MIB = 1 << 20
GIB = 1 << 30
MAX_CONTEXT = 1 << 20
# NInfer-all 03df1d0 and 47d3a96, unsealed rows. No lookup or structured output.
ROWS = {'fp8': 656, 'bf16': 1280, 'k8v4': 544, 'nvfp4': 432, 'rk4v4': 416, 'rk2v4-e8': 352}
RECURRENT = 32 * (24 * 128 * 64 * 4 + 3 * (3072 + 9216 + 4608) * 2)


def widths(kv, mtp):
    return [ROWS[kv]] * 8 + ([1280] if mtp else [])


def fixed_bytes(slots, mtp):
    # Current state, checkpoint and speculative states. Replay when trails exceed 1 GiB.
    recurrence = RECURRENT + (3072 * 2 if mtp else 0)
    trails = mtp if slots * mtp * recurrence <= GIB else 1
    return slots * (2 + trails) * recurrence


def full_bytes(capacity, slots, kv, mtp):
    """Logical upper bound reported for the sequences alone by the pinned executor."""
    return fixed_bytes(slots, mtp) + capacity * slots * sum(widths(kv, mtp))


def page_bytes(capacity, positions, kv, mtp, granule=2*MIB):
    """NInfer 47d3a96 KvPagePool: tile to 256, merge touching pages within one slot."""
    if not 0 <= positions <= capacity:
        raise ValueError('Positions outside the slot')
    if not positions:
        return 0
    end = min(capacity, (positions + 255) // 256 * 256)
    offset = previous_end = pages = 0
    for width in widths(kv, mtp):
        begin = offset // granule
        stop = (offset + end * width + granule - 1) // granule
        pages += stop - max(previous_end, begin)
        previous_end = stop
        offset += capacity * width
    return pages * granule


def request_bytes(capacity, prompt, output, kv, mtp, granule=2*MIB):
    # MN5 conservatively requires P + O <= C. Ordinary text only, no branches.
    if min(prompt, output) < 1 or prompt + output > capacity:
        raise ValueError('Prompt and requested output must both fit')
    grant = min(capacity, prompt + output + mtp + 2)
    return page_bytes(capacity, grant, kv, mtp, granule)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capacity', type=positive, default=270336)
    p.add_argument('--slots', type=positive, default=8)
    p.add_argument('--mtp', type=int, choices=range(4), default=2)
    p.add_argument('--kv', choices=ROWS, default='fp8')
    p.add_argument('--granule-mib', type=positive, default=2)
    p.add_argument('--pool-mib', type=positive, help='Candidate 47d3a96 only')
    p.add_argument('--load', nargs='+', metavar='PROMPT:OUTPUT',
                   help='Concurrent rendered text requests in arrival order')
    a = p.parse_args()
    if a.slots > 64 or a.capacity > MAX_CONTEXT:
        p.error('At most 64 slots and 1048576 positions per slot')
    if a.load and not a.pool_mib:
        p.error('--load needs --pool-mib')
    print('bytes/position', sum(widths(a.kv, a.mtp)))
    fixed = fixed_bytes(a.slots, a.mtp)
    print(f'fixed across {a.slots} slots {fixed / MIB:.3f} MiB')
    print(f'full state {full_bytes(a.capacity, a.slots, a.kv, a.mtp) / GIB:.4f} GiB')
    g = a.granule_mib * MIB
    whole = page_bytes(a.capacity, a.capacity, a.kv, a.mtp, g)
    print(f'minimum pool for one full slot {whole // MIB} MiB')
    if a.pool_mib is None:
        return
    pool = a.pool_mib * MIB // g * g
    if pool < whole:
        p.error('Pool smaller than one full slot')
    print(f'pooled state {(fixed + pool) / GIB:.4f} GiB')
    print('full slots within pool', min(a.slots, pool // whole))
    used = admitted = 0
    for i, item in enumerate(a.load or []):
        try:
            prompt, output = map(int, item.split(':'))
            need = request_bytes(a.capacity, prompt, output, a.kv, a.mtp, g)
        except ValueError as exc:
            p.error(f'{item}: {exc}')
        # Snapshot of an initially empty pool, no retirements, FIFO.
        fits = i == admitted and admitted < a.slots and used + need <= pool
        if fits:
            used += need
            admitted += 1
        print(item, need // MIB, 'MiB', 'admit' if fits else 'wait')
    if a.load:
        print(f'admitted {admitted}/{len(a.load)}, pages used {used // MIB} MiB')


if __name__ == '__main__':
    main()
