"""Read installed package metadata and verify the two CoDiA Diffusers patches."""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
from pathlib import Path
import sys

EXPECTED = {
    'torch': '2.5.1+cu121', 'torchvision': '0.20.1+cu121',
    'diffusers': '0.36.0', 'transformers': '4.51.3', 'tokenizers': '0.21.1',
    'timm': '1.0.15', 'accelerate': '1.10.1', 'peft': '0.17.0',
    'deepspeed': '0.14.5', 'omegaconf': '2.3.0', 'numpy': '1.26.4',
    'wandb': '0.19.8', 'datasets': '3.6.0', 'pandas': '2.2.3',
    'opencv-python-headless': '4.11.0.86', 'matplotlib': '3.10.9', 'einops': '0.6.1',
    'safetensors': '0.7.0', 'qwen-vl-utils': '0.0.14', 'pillow': '11.3.0',
}
ATTENTION = '48fda93cfc1c3dabe77a8aab1c5801aa0cb31dd763bf1133e5bf328b90186c4f'
TRANSFORMER = '261c6a1d19382b32499aab56c197be55a224e06a8a1a3e175caddf70477e7a2a'
REFERENCE_TRANSFORMER = 'd4dfce47d75b59dfc08cf10f38864bd8dbbd52234fde0e591739ddd2d7a13896'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    actual, problems = {}, []
    if sys.version_info[:2] != (3, 10):
        problems.append('Expected Python 3.10')
    for name, version in EXPECTED.items():
        try:
            actual[name] = md.version(name)
        except md.PackageNotFoundError:
            actual[name] = None
        if actual[name] != version:
            problems.append(f'{name}: found {actual[name]}, reference {version}')
    diffusers = next((Path(d) / 'diffusers' for d in sys.path if (Path(d) / 'diffusers/__init__.py').is_file()), None)
    patches = {}
    if diffusers:
        for name, accepted in [
            ('models/attention_dispatch.py', {ATTENTION}),
            ('models/transformers/transformer_z_image.py', {TRANSFORMER, REFERENCE_TRANSFORMER}),
        ]:
            path = diffusers / name
            patches[name] = digest(path) if path.is_file() else None
            if patches[name] not in accepted:
                problems.append(f'Check patch in {name}')
    if digest(args.source / 'Z-image-train/transformer_z_image.py') != TRANSFORMER:
        problems.append('Bundled Z-Image patch differs')
    if not diffusers:
        problems.append('Cannot locate Diffusers')
    state = dict(python=platform.python_version(), versions=actual, patches=patches, problems=problems)
    if args.report:
        args.report.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(state, indent=2))
    return int(bool(problems))


if __name__ == '__main__':
    sys.exit(main())
