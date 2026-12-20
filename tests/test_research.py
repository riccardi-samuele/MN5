import csv
import json

import pytest

from research.capacita import GIB, MIB, fixed_bytes, full_bytes, page_bytes, request_bytes
from research.gruppi import DATA, groups, retrieval


def test_nano_sequence_state():
    assert fixed_bytes(1, 0) == 2 * 28409856
    assert fixed_bytes(1, 2) == 4 * 28416000
    assert fixed_bytes(20, 2) == 20 * 3 * 28416000
    assert round(full_bytes(270336, 1, 'fp8', 2) / MIB) == 1791
    assert round(full_bytes(270336, 4, 'fp8', 2) / MIB) == 7166
    assert full_bytes(1048576, 5, 'fp8', 2) > 32 * GIB


@pytest.mark.parametrize('capacity', [4096, 11971, 139264, 270336, 532480, 1048576])
@pytest.mark.parametrize('mtp', [0, 1, 2])
def test_pool_granules_against_enumeration(capacity, mtp):
    # Independent reference, count distinct physical pages touched by any plane.
    for length in (0, 1, 255, 257, 2048, capacity - 1, capacity):
        touched = set()
        start = 0
        for width in [656] * 8 + ([1280] if mtp else []):
            tile = min(capacity, len(range(0, length, 256)) * 256)
            if tile:
                last = start + tile * width - 1
                touched.update(range(start // (2*MIB), last // (2*MIB) + 1))
            start += width * capacity
        assert page_bytes(capacity, length, 'fp8', mtp) == len(touched) * 2*MIB


def test_pool_reserves_output_and_drafts():
    assert request_bytes(270336, 262144, 8192, 'fp8', 2) == 1684 * MIB
    # One more prompt token crosses the 1536-position tile after the four extra positions.
    assert request_bytes(1048576, 1531, 1, 'fp8', 2) == 18 * MIB
    assert request_bytes(1048576, 1532, 1, 'fp8', 2) == 20 * MIB
    with pytest.raises(ValueError):
        request_bytes(270336, 262145, 8192, 'fp8', 2)


def test_1m_pool_head_of_line(monkeypatch, capsys):
    from research import capacita
    monkeypatch.setattr('sys.argv', ['capacita', '--capacity', '1048576', '--slots', '8',
                                    '--pool-mib', '8192', '--load', '1040384:8192',
                                    '262144:8192', '32768:4096'])
    capacita.main()
    result = capsys.readouterr().out
    assert 'admitted 1/3' in result and '32768:4096 238 MiB wait' in result


def test_archived_parallel_groups():
    with (DATA / 'parallel.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(groups(rows)) == 45
    for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], generated='0'), *rows[1:]]):
        with pytest.raises(ValueError):
            groups(bad)


def test_archived_retrieval():
    records = json.loads((DATA / 'parallel-retrieval.json').read_text())
    assert set(retrieval(records)) == {2, 4, 'cold', 'repeat'}
    records[0]['rows'][0]['exact'] = False
    with pytest.raises(ValueError):
        retrieval(records)
