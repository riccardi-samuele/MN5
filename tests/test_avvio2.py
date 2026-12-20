"""Confronti del launcher senza contattare i servizi esterni."""
import pytest

from research.avvio2 import Counts, NATIVE, PAIR, SPLIT, TRUST, measure, trace


@pytest.mark.parametrize('initial,actions,expected', [
    ((), ('server',), Counts(1, 0, 1, 1, 1)),
    ((), ('prepare', 'server'), Counts(1, 1, 2, 1, 1)),
    ((), ('prepare', TRUST), Counts(1, 0, 2, 1, 1)),
    (('weights', 'stock'), (TRUST,), Counts(0, 0, 1, 0, 1)),
    (('weights', 'stock', 'replace'), (TRUST,), Counts(0, 1, 1, 0, 1)),
    (('weights',), (TRUST,), Counts(0, 1, 1, 1, 1)),
    (('weights',), ('runtime', TRUST), Counts(0, 0, 2, 1, 1)),
    (('native',), (NATIVE,), Counts(1, 0, 1, 1, 1)),
    (('native', 'weights'), (NATIVE,), Counts(0, 0, 0, 0, 1)),
])
def test_paths(initial, actions, expected):
    assert trace(initial, *actions) == expected


def test_native_requires_build():
    with pytest.raises(SystemExit, match='Build the MN5 server first'):
        trace((), NATIVE)


def test_same_schedule_one_check():
    split = trace(('weights', 'stock'), *SPLIT)
    combined = trace(('weights', 'stock'), PAIR)
    assert split.arms == combined.arms == ('plain', 'mtp2', 'mtp2', 'plain', 'plain', 'mtp2')
    assert split.launches == combined.launches == 6
    assert (split.full_reads, combined.full_reads) == (6, 1)
    assert (split.versions, combined.versions) == (6, 1)


def test_measure_smoke():
    results = measure(mib=2, rounds=1)
    assert set(results) == {'fresh', '206', '200', 'sha', 'receipt'}
    assert all(len(times) == 1 and times[0] > 0 for times in results.values())
