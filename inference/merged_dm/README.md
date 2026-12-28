# Joint ad image-title generation with merged Z-Image weights

Each run produces an **ad title** and a **paired ad image** for one product on one GPU. The [main README](../../README.md) covers installation, downloads, and the first run. This guide describes the input fields, how [run.sh](run.sh) loads the checkpoints, and how to verify the pair.

## Input format

The launcher reads a UTF-8 JSON array containing one object. The AR planner receives a product image, a product description, and a pool of selling points. Use the [complete input example](../../README.md#3-prepare-the-product-inputs) to create the file. These three fields illustrate the information the planner receives.

```json
{
  "f_path_trans": "product.png",
  "sku_title_cn": "家用卧室智能无雾加湿器，6L大容量，静音运行",
  "word_list": ["6L大容量", "智能恒湿", "UVC除菌", "静音运行", "7重净化除菌"]
}
```

The [input helper](make_input.py) fills in the remaining fields. To add a reference image to the comparison panel, use `make_record(image, description, reference=Path("reference.png"))` in the example. Set `record["word_list"]` after creating the record.

| Fields | Meaning and defaults |
| --- | --- |
| `f_path_trans` | Product image. Choose a clear view of the product. |
| `sku_title_cn` | Product description. The helper’s `--title` argument supplies this field. |
| `word_list` | Pool of selling points. Use a JSON array of strings. The planner can select up to three phrases for the visual text. The CLI leaves this field empty by default. |
| `f_path_white` | Empty by default. When supplied, the loader uses it as the first input image. |
| `f_path_siglip`, `f_ocr_path` | Both default to the product image. The loader needs readable paths even when OCR enhancement is disabled. |
| `f_path`, `width`, `height` | Comparison image and its dimensions in pixels. The helper uses the product image by default. |
| `prompt`, `gt_title_cn` | Reference fields. The helper copies the product description into both. The evaluation script writes `gt_title_cn` to `gt_title` in the comparison file. |
| `ref_exps`, `ocr_pos`, `text_on_img` | Empty arrays when there are no region or text annotations. |
| `caption`, `url`, `cid3_english_name` | Empty strings by default. |
| `max_ratio`, `id` | Default to `1.0` and `"single"`. |

Relative image paths resolve against the directory containing the JSON file. If you set `IMAGE_ROOT`, the launcher resolves every nonempty path by **filename only** under that directory, even if the original path was absolute. Check for duplicate filenames before using this option. Run `unset IMAGE_ROOT` to use the original paths.

## Launcher settings

| Variable | Use |
| --- | --- |
| `WEIGHTS_DIR` | Required. Parent of `checkpoint-122000/` and `z_image_merged_lora_3/`. Use the same path as `--local-dir` in the [Hugging Face download command](../../README.md#download-from-hugging-face). |
| `EVAL_DATA` | Required. Path to the single-item JSON file. |
| `RUN_DIR` | Required. A new directory for each preflight check or inference run. |
| `GPU_ID` | Required for inference. Use an assigned GPU index or UUID from `nvidia-smi` within any existing `CUDA_VISIBLE_DEVICES` restriction. |
| `PYTHON_BIN` | Defaults to the current environment's `python`. Install the `accelerate` executable in the same directory. |
| `COMPAT_LIBS` | Directory to prepend to the Python search path. Set this to the output directory of [patch_diffusers.py](patch_diffusers.py) if you use the patched copy. |
| `CODIA_SRC` | Defaults to the repository root. Set it only if the launcher and source files are stored separately. |

Run `bash "$TOOL/run.sh" --prepare-only` for a CPU preflight check. [prepare.py](prepare.py) uses the Python standard library to verify source digests, image paths, shard indexes, and AR tensor headers. It writes `prepare.json`, `generation_input.json`, and `embedded_qwen25/`. Full inference also checks the GPU, Python environment, and loaded tensors.

Keep `RUN_DIR` outside the repository. It contains local paths, product information, generated images, and logs.

## How the launcher loads the models

1. **AR planner.** The combined index under `checkpoint-122000/univa` has 1,738 entries. The launcher selects 729 BF16 tensors across three groups (338 `model.*`, 390 `visual.*`, and one `lm_head.*`). It writes a Qwen2.5-VL configuration and index in `embedded_qwen25/` and creates symlinks to the required shards and tokenizer files. The original checkpoint stays intact.
2. **MLP projector.** [run_codia.py](run_codia.py) invokes the [evaluation script](../../train_denoiser_clean_qwen3vl_evaluation_with_relection_v3_60.py) with the [evaluation configuration](../../scripts/denoiser/evaluation/eval_zimage_stage2_with_reflection_2.yaml). With `exchange_pretrained_qwen_model=true`, `QWEN_VL_DIR` points to the Qwen directory from step 1. The projector loads from `denoise_projector.bin`.
3. **DM renderer.** The launcher sets `zimage_lora_path` to `null` in memory and records it in `effective.yaml`. The evaluation script reloads `z_image_merged_lora_3/transformer` with `strict=True`. Calling the evaluation script directly bypasses this override and the launcher's checks. The merged checkpoint supplies the VAE, text encoder, tokenizer, and scheduler.
4. **Verification.** Before generation, the launcher compares the loaded model with 729 AR tensors, 4 projector tensors, and 521 DM Transformer tensors from the checkpoints. It compares the DM parameters in BF16.

## Generation settings

| Stage | Reference settings |
| --- | --- |
| AR planner | Seed 203, temperature 0.7, top-p 0.9, up to 512 new tokens for the initial ad title and visual priors. |
| Self-Evaluation Coordination (SEC) | This release uses up to two review rounds with a passing score of 80. The planner can revise the ad title and background prompt while keeping the selected visual text fixed. If no plan passes, the renderer receives the highest-scoring plan. |
| Conditioning | `dual_te_fusion=true`, `filter_prompt_only=false`, `strip_title_from_mlp=false`. After projection, the model removes image placeholders and appends the native text encoder's visual text features to the positive conditioning sequence. |
| DM renderer (Z-Image) | Seed 42, 30 denoising steps, 800 × 800 pixels. `validation_guidance_scale=2.0` enables guidance. Text and image scales are 0.4 and 0.8 respectively. |

## Read the image-title pair

Open `generated/titles_comparison.json` and read `pred_title` in the first record. The launcher verifies that this string matches the final plan in `audit.json` (`ar_final`). The two blocks have different roles.

| Block | Meaning |
| --- | --- |
| `<title>…</title>` | The generated ad title displayed alongside `generated/predicted_images/0000.png`. |
| `<prompt>…</prompt>` | The visual priors for the DM renderer. The background prompt describes the scene, and the quoted phrases specify the visual text to render in the image. |

Use the [title extraction example](../../README.md#5-inspect-the-results) to read the ad title. Compare `ar_initial` and `ar_final` in `audit.json` to see how SEC changed the plan.

## Verify a run

Check that the process exited successfully and that `audit.json` contains these values.

| Field | Expected value |
| --- | --- |
| `complete`, `condition_finite` | `true` for both |
| `ar_matched`, `projector_matched`, `dm_matched` | `729`, `4`, `521` |
| `dm_adapter` | `null` |
| `dm_steps` | `30` |

Inspect `generated/concat_images/0000.png` for the input, generated image, and reference from left to right. Check both the product and the rendered text.

To locate the first difference between two runs, compare `ar_final`, `condition_sha256`, `noise_sha256`, and `image_sha256` in order. The reference sample used five AR calls and two review rounds. Both projector outputs had shape `[1, 544, 2560]`, and the initial positive condition had shape `[311, 2560]`. Call counts and sequence lengths depend on the input.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Package or patch mismatch | Run [check_env.py](check_env.py) with the same `COMPAT_LIBS` as the launcher. Compare the detected versions with [requirements.txt](../../requirements.txt) and the [reference environment](versions.txt). Rebuild the patched copy in a fresh directory if necessary. |
| `Source differs` | Check the evaluation script, YAML, and [Z-Image Transformer](../../Z-image-train/transformer_z_image.py) against the same checkout. The checksums include whitespace and line endings. |
| `Refusing to overwrite` | Set `RUN_DIR` to a new path. Keep the previous directory for diagnostics. |
| GPU rejected | Check the assigned device and running processes. The launcher requires no compute jobs, less than 64 MiB in use, more than 60,000 MiB free, and zero GPU utilization. |
| PNG exists but the audit is incomplete | Find the first exception in `generation.log`. Check the review stage, conditioning values, and VAE decoding. The launcher rejects uniform images, unexpected dimensions, and non-RGB output. |
