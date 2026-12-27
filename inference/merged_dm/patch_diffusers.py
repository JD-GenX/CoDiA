"""Prepare a copy of Diffusers for CoDiA, keeping site-packages untouched."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata as md
import shutil

from check_env import ATTENTION, TRANSFORMER, digest


def patch_attention(text):
    if hashlib.sha256(text.encode()).hexdigest() == ATTENTION:
        return text
    start = text.index('def _native_attention(')
    index = text.index('        out = torch.nn.functional.scaled_dot_product_attention(', start)
    block = (
        '        if attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[-2] == 1:\n'
        '            attn_mask = attn_mask.expand((-1, -1, query.shape[-2], -1))\n'
    )
    patched = text[:index] + block + text[index:]
    if hashlib.sha256(patched.encode()).hexdigest() != ATTENTION:
        raise ValueError('Unexpected attention_dispatch.py. Check the Diffusers 0.36.0 source.')
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay', type=Path, help='New directory to prepend to PYTHONPATH')
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    dist = md.distribution('diffusers')
    root = Path(dist.locate_file('diffusers')).resolve()
    transformer = args.source / 'Z-image-train/transformer_z_image.py'
    if dist.version != '0.36.0' or digest(transformer) != TRANSFORMER:
        raise ValueError('Need the reference Diffusers version and bundled transformer patch')
    code = patch_attention((root / 'models/attention_dispatch.py').read_text(encoding='utf-8'))
    dest = args.overlay.resolve()
    if dest.is_relative_to(root):
        raise ValueError('Choose an output directory outside the source package')
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / 'diffusers'
    shutil.copytree(root, out, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(transformer, out / 'models/transformers/transformer_z_image.py')
    (out / 'models/attention_dispatch.py').write_text(code, encoding='utf-8')
    print(f'COMPAT_LIBS={dest}')


if __name__ == '__main__':
    main()
