"""Compile the production kernel with the pinned runtime's block reduction."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from build import HERE, REV

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path.home()/'.cache/mn5')
args = parser.parse_args()
source = args.root / ('source-' + REV) / 'src/models/mistral5/kernels.cu'
text = source.read_text()
reduce = text[text.index('template <bool Max = false>'):text.index('// Four values a load')]
with tempfile.TemporaryDirectory() as work:
    folder = Path(work)
    (folder/'mn5_reduce.cuh').write_text('namespace ninfer::models::mistral5::kernels {\n'+reduce+'}\n')
    subprocess.run(['nvcc', '-std=c++20', '-arch=sm_120a', '-I'+work, HERE/'check.cu',
                    '-o', folder/'check'], check=True)
    subprocess.run([folder/'check'], check=True)
