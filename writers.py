"""Convert the pinned Nano writer bases without a tensor framework."""
from array import array
import hashlib
import json
from pathlib import Path
import struct
import sys

REVISION = 'ebe02149e9b716be26b00563031bbeed35c69ba2'
URL = f'https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/{REVISION}/abliteration_edit.safetensors'
DIGEST = '29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b'


def convert(data):
    if sys.byteorder != 'little' or hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('Expected the pinned Nano edit and a little-endian host')
    offset = 8 + int.from_bytes(data[:8], 'little')
    header = json.loads(data[8:offset])

    def tensor(key, shape):
        meta = header[key]
        if meta['shape'] != shape or meta['dtype'] != 'F32':
            raise ValueError('Incorrect writer geometry')
        a, b = meta['data_offsets']
        return data[offset+a:offset+b]

    out = array('f')
    for block in range(8, 36):
        if tensor(f's.{block}', [3]) != struct.pack('<3f', *([1.15]*3)):
            raise ValueError('Unexpected projection strengths')
        basis = array('f')
        basis.frombytes(tensor(f'B.{block}', [3072, 3]))
        for k in range(3):
            out.extend(basis[k::3])
    return out.tobytes()


def verify_binary(path):
    import mmap
    with path.open('rb') as binary, mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data.find(b'MN5 writer projection active:') == -1:
            raise RuntimeError('Rebuild with python3 native/build.py to enable --writers')


def prepare(root):
    from mn5 import fetch
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    source = root / ('edit-' + REVISION + '.safetensors')
    fetch(URL, source, DIGEST)
    raw = convert(source.read_bytes())
    path = root / ('writers-' + REVISION + '.f32')
    if not path.exists() or path.read_bytes() != raw:
        import tempfile
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    return path


if __name__ == '__main__':
    print(prepare(sys.argv[1] if len(sys.argv) > 1 else Path.home()/'.cache/mn5'))
