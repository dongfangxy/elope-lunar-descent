"""Check local ELOPE v1 data against the hashes used in the experiments."""
import csv
import hashlib
import os
from pathlib import Path

root = Path(__file__).resolve().parent
data = Path(os.environ.get('ELOPE_DATA', root/'project'/'elope_dataset'))
with (root/'data_manifest.csv').open(encoding='utf8') as f:
    rows = list(csv.DictReader(f))
expected = {('train' if i < 28 else 'test') + f'/{i:04d}.npz' for i in range(93)}
if len(rows) != 93 or {r['relative_path'] for r in rows} != expected:
    raise ValueError('Unexpected sequence list')
for row in rows:
    path = data/row['relative_path']
    if not path.is_file():
        raise FileNotFoundError(f'{path}. Set ELOPE_DATA to the ELOPE v1 directory.')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    if path.stat().st_size != int(row['bytes']) or digest != row['sha256']:
        raise ValueError(f'Unexpected data: {row["relative_path"]}')
print('All 93 original sequences match the recorded SHA-256 digests.')
