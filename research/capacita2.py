"""Nano FP8, pool KV esplicito, cache esperti automatica, senza lookup."""
import argparse

if __package__:
    from .capacita import MAX_CONTEXT, MIB, RECURRENT, fixed_bytes, page_bytes, positive, request_bytes
else:
    from capacita import MAX_CONTEXT, MIB, RECURRENT, fixed_bytes, page_bytes, positive, request_bytes


BASE = '2026-12-20.2'
SHARED = '2026-12-20.3'


def state_bytes(slots, mtp, release):
    """Stato corrente e checkpoint per slot, più le righe per verificare le bozze."""
    if release == BASE:
        return fixed_bytes(slots, mtp)
    if release != SHARED:
        raise ValueError('Release non supportata')
    # 28179d6 draft_round.h, un decoder usa tutta la larghezza, due o tre una bozza ciascuno.
    rows = max(mtp, min(slots, 3)) if mtp else 0
    return (2*slots + rows) * (RECURRENT + (6144 if mtp else 0))


def scores(capacity, chunk):
    """attention.cu, index_rows e kernels.h, index_stride."""
    row = ((capacity + 63) // 64) * 66 * 4
    rows = min(chunk, max(128, (264 * MIB // row) // 16 * 16))
    return rows * row


def workspace(capacity, mtp, chunk, chunks):
    """Voci principali dell'executor con pool. Esclusi banche, metadata e routing."""
    span = min(capacity, chunk * chunks)
    hidden = 3072
    projections = 3072 + 9216 + 4608
    history = 3 * projections
    scratch = 2 * chunk * (3 * hidden + 768 + 10 * (4096 + 768)) + 256 + history * 4
    # Ampiezza delle matrici codificate del maggiore strato GDP con esperto condiviso.
    decoded = projections + 24 + 72 + 2 * 1536 + 2 * 4096 if span > chunk else 12288
    return (136 * MIB + RECURRENT + (6144 if mtp else 0) + 32
            + chunk * (512 * 4 + 10 * 8 + 2048 * 4)
            + scores(capacity, chunk) + scratch + 2 * hidden * decoded
            + span * (4 + 3 * hidden * 4))


def ceiling(capacity, slots, mtp, chunk, chunks, gpu_mib, weights_mib, cache_mib, other_mib,
            granule_mib=2, release=BASE):
    """Massimo pool entro tutte le ipotesi, in byte. Negativo se mancano già i fondi fissi."""
    granule = granule_mib * MIB
    counts = slots * (2 if mtp else 1)
    fixed = (weights_mib + cache_mib + other_mib + 320 + 2 * 1632 + counts) * MIB
    remaining = gpu_mib * MIB - fixed - state_bytes(slots, mtp, release)
    room = remaining - workspace(capacity, mtp, chunk, chunks)
    whole = page_bytes(capacity, capacity, 'fp8', mtp, granule)
    return min(slots * whole, room // granule * granule)


def max_prompt(capacity, slots, mtp, output, pool, full, granule=2*MIB):
    """Prompt massimo uniforme per gli slot rimasti dopo full finestre piene."""
    if not 0 <= full < slots or not 1 <= output < capacity:
        raise ValueError('Servono almeno uno slot residuo e spazio per il prompt')
    whole = page_bytes(capacity, capacity, 'fp8', mtp, granule)
    if pool < whole:
        raise ValueError('Pool insufficiente per avviare anche una sola finestra piena')
    each = (pool - full * whole) // (slots - full)
    lo, hi = 0, capacity - output
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if request_bytes(capacity, mid, output, 'fp8', mtp, granule) <= each:
            lo = mid
        else:
            hi = mid - 1
    return lo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', choices=(BASE, SHARED), default=BASE)
    parser.add_argument('--slots', type=positive, default=8)
    parser.add_argument('--capacity', type=positive, default=MAX_CONTEXT)
    parser.add_argument('--mtp', type=int, choices=[0, 2], default=0)
    parser.add_argument('--output', type=positive, default=8192)
    parser.add_argument('--chunk', type=int, choices=[256, 512, 1024, 2048, 4096, 8192], default=2048)
    parser.add_argument('--chunks', type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument('--gpu-mib', type=positive, default=32768)
    parser.add_argument('--weights-mib', type=positive)
    parser.add_argument('--cache-mib', type=int, default=8192)
    parser.add_argument('--other-mib', type=int, default=1024)
    parser.add_argument('--granule-mib', type=positive, default=2)
    parser.add_argument('--pool-mib', type=positive)
    a = parser.parse_args()
    if not max(2049, a.chunk, a.output + 1) <= a.capacity <= MAX_CONTEXT or a.slots > 64:
        parser.error('Verificare capacità, output, chunk e massimo di 64 slot')
    if min(a.cache_mib, a.other_mib) < 0:
        parser.error('Cache e margine devono essere non negativi')
    weights = a.weights_mib or (6400 if a.mtp else 5760)
    granule = a.granule_mib * MIB
    whole = page_bytes(a.capacity, a.capacity, 'fp8', a.mtp, granule)
    limit = ceiling(a.capacity, a.slots, a.mtp, a.chunk, a.chunks, a.gpu_mib, weights,
                    a.cache_mib, a.other_mib, a.granule_mib, a.release)
    pool = a.pool_mib * MIB // granule * granule if a.pool_mib else limit
    print(f'Simulazione condizionata, MiB, NInfer {a.release}')
    print(f'pesi {weights}, cache richiesta {a.cache_mib}, extra {a.other_mib}')
    print(f'indice {scores(a.capacity, a.chunk)/MIB:.2f} incluso nel workspace '
          f'{workspace(a.capacity, a.mtp, a.chunk, a.chunks)/MIB:.2f}')
    print(f'stato fisso {state_bytes(a.slots, a.mtp, a.release)/MIB:.2f}, KV per slot pieno {whole//MIB}')
    print(f'pool massimo utile {limit//MIB}, KV per tutti pieni {a.slots*whole//MIB}')
    if pool < whole or pool > limit:
        parser.error('Nessuna soluzione per questo pool entro le ipotesi')
    print(f'pool {pool//MIB}, output riservato per richiesta {a.output} token')
    for full in range(min(a.slots - 1, pool // whole) + 1):
        p = max_prompt(a.capacity, a.slots, a.mtp, a.output, pool, full, granule)
        print(f'{full} piene, altre {a.slots-full} con prompt massimo {p or "inammissibile"}')


if __name__ == '__main__':
    main()
