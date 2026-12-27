"""Prepare a one-sample evaluation and the Qwen-only view. Standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

ENTRY = 'train_denoiser_clean_qwen3vl_evaluation_with_relection_v3_60.py'
CONFIG = 'scripts/denoiser/evaluation/eval_zimage_stage2_with_reflection_2.yaml'
SOURCE_HASHES = {
    ENTRY: 'e9c1aac5cc1295f380569b96777f57bd43a7c08716b789b33b4165b81f110bd0',
    CONFIG: 'bd863c3c5dfcafa765eaf0cbf12580ba711090f431646ec27cafd8c30b9eff51',
    'Z-image-train/transformer_z_image.py': '261c6a1d19382b32499aab56c197be55a224e06a8a1a3e175caddf70477e7a2a',
}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_index(root, index_name, expected):
    index = read(root / index_name)['weight_map']
    require(len(index) == expected, f'{index_name} has {len(index)} keys, expected {expected}')
    for f in set(index.values()):
        require(Path(f).name == f and (root / f).is_file(), f'Missing shard or invalid name: {f}')
    return index


def ar_view(ck, out):
    root = ck / 'univa'
    cfg = read(root / 'config.json')
    require(cfg['hidden_size'] == 3584 and cfg['num_hidden_layers'] == 28,
            'Expected the 28-layer embedded Qwen2.5-VL')
    cfg.update(model_type='qwen2_5_vl', architectures=['Qwen2_5_VLForConditionalGeneration'])
    cfg.pop('denoise_tower')
    index = check_index(root, 'model.safetensors.index.json', 1738)
    keep = {k: f for k, f in index.items() if k.startswith(('model.', 'visual.', 'lm_head.'))}
    counts = [sum(k.startswith(p) for k in keep) for p in ('model.', 'visual.', 'lm_head.')]
    require(counts == [338, 390, 1] and 'lm_head.weight' in keep, 'Wrong AR tensor groups')
    out.mkdir()
    nbytes = 0
    for name in sorted(set(keep.values())):
        src = root / name
        with src.open('rb') as handle:
            header_len, = struct.unpack('<Q', handle.read(8))
            require(0 < header_len <= 100_000_000, 'Unexpected safetensors header')
            header = json.loads(handle.read(header_len))
        length = src.stat().st_size - header_len - 8
        for key, shard in keep.items():
            if shard != name:
                continue
            t = header[key]
            a, b = t['data_offsets']
            require(t['dtype'] == 'BF16' and 0 <= a < b <= length, f'Invalid tensor: {key}')
            nbytes += b - a
        (out / name).symlink_to(src)
    require(nbytes == 16_584_333_312, 'Unexpected AR payload size')
    write(out / 'config.json', cfg)
    write(out / 'model.safetensors.index.json', {'metadata': {'total_size': nbytes}, 'weight_map': keep})
    for p in root.iterdir():
        if p.name not in ('config.json', 'model.safetensors.index.json') and p.suffix != '.safetensors' and p.is_file():
            (out / p.name).symlink_to(p)
    return counts


def resolve_sample(data, images):
    rows = read(data)
    require(isinstance(rows, list) and len(rows) == 1, 'Provide a single-element evaluation JSON array')
    sample = rows[0]
    require(isinstance(sample, dict), 'Expected one evaluation object')
    sample.setdefault('f_path_white', '')
    sample.setdefault('id', 'sample_0000')
    for key in ('f_path', 'f_path_trans', 'f_path_siglip', 'f_ocr_path', 'ocr_pos', 'prompt',
                'sku_title_cn', 'gt_title_cn', 'word_list', 'max_ratio', 'width', 'height', 'ref_exps'):
        require(key in sample, f'Missing dataset field {key}')
    hashes = {}
    for key in ('f_path', 'f_path_trans', 'f_path_siglip', 'f_path_white', 'f_ocr_path'):
        if not sample.get(key) and key == 'f_path_white':
            continue
        require(sample.get(key), f'Empty path in {key}')
        original = Path(sample[key])
        p = (images / original.name if images else data.parent / original).resolve(strict=True)
        require(p.is_file(), f'Not an image file: {p}')
        sample[key] = str(p)
        hashes[key] = sha(p)
    return rows, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ['source', 'weights', 'data', 'run']:
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--images', type=Path, help='Resolve image paths by basename in one directory')
    opt = ap.parse_args()
    src, weights, data, run = [p.resolve() for p in (opt.source, opt.weights, opt.data, opt.run)]
    require(not run.exists(), f'Refusing to overwrite {run}')
    for name, digest in SOURCE_HASHES.items():
        require(sha(src / name) == digest, f'Source differs from the archived run: {name}')
    ck, z = weights / 'checkpoint-122000', weights / 'z_image_merged_lora_3'
    for name in ['denoise_projector.bin', 'univa/tokenizer.json', 'univa/preprocessor_config.json']:
        require((ck / name).is_file(), f'Missing {name}')
    for name in ['transformer/config.json', 'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
                 'scheduler/scheduler_config.json',
                 'text_encoder/config.json', 'tokenizer/tokenizer_config.json']:
        require((z / name).is_file(), f'Missing {name}')
    check_index(z / 'transformer', 'diffusion_pytorch_model.safetensors.index.json', 521)
    check_index(z / 'text_encoder', 'model.safetensors.index.json', 398)
    rows, images = resolve_sample(data, opt.images)
    run.mkdir(parents=True, mode=0o700)
    groups = ar_view(ck, run / 'embedded_qwen25')
    active = run / 'generation_input.json'
    write(active, rows)
    write(run / 'prepare.json', {
        'source_sha256': SOURCE_HASHES, 'ar_groups': groups, 'input_sha256': sha(data),
        'resolved_sha256': sha(active), 'image_sha256': images, 'projector_sha256': sha(ck / 'denoise_projector.bin')
    })
    print(f'Prepared {run} (AR 729, DM 521). No GPU used by this step.')


if __name__ == '__main__':
    main()
