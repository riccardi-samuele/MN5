import json
import pytest
import compare
import mn5


def test_matched_comparison(tmp_path):
    a, b = tmp_path / 'base', tmp_path / 'steered'
    for folder in (a, b):
        folder.mkdir()
        common = dict(arm='mtp2', workers=12, run=0, prompt=262144, capacity=270336)
        plan = dict(kind='plan', suite='256k', profile=mn5.PROFILE, native=True, corpus='same',
                    schedule=[['mtp2',12,0]], scale=0 if folder == a else .1, vector_sha256='sha')
        items = [plan] + [dict(common, kind='request', requested=4096, case=i, complete=i!=3,
                        input_hash=str(i), output_hash=folder.name, generated=4096 if i!=3 else 1000,
                        decode_ms=20000, tps=200, prompt_ms=32000, elapsed_s=52) for i in [0,3,4]]
        items += [dict(common, kind='retrieval', hits=[True]*3, exact=True),
                  dict(common, kind='tool', passed=True)]
        path = folder / 'results.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in items))
    result = compare.compare(a, b)
    assert result['changed'] == 3 and result['steered']['full'] == 2
    assert result['baseline']['decode'] == pytest.approx((4095*2+999)/60)
    path.write_text(path.read_text().replace('same', 'different'))
    with pytest.raises(ValueError):
        compare.compare(a, b)
