# CoDiA

**[AAAI 2027] When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation**

CoDiA turns a product photo and a product title into an **800 × 800 advertisement**. An autoregressive model drafts the ad copy and scene description, then reviews and revises them. A projector maps the model's hidden states to the conditioning space of Z-Image, which renders the product, scene, and text together.

This repository supports **one product per run on a single GPU**. You can use your own image without an evaluation dataset. Download the weights separately from [WendellH/CoDiA on Hugging Face](https://huggingface.co/WendellH/CoDiA). The model repository is currently private and requires read access.

[Environment](#1-set-up-the-environment) · [Weights](#2-download-the-weights) · [Input](#3-prepare-a-product-image) · [Inference](#4-run-inference) · [Results](#5-inspect-the-results) · [Troubleshooting](inference/merged_dm/README.md#troubleshooting)

| Component | Path under `WEIGHTS_DIR` | Role |
| --- | --- | --- |
| Autoregressive model (AR) | `checkpoint-122000/univa/` | Qwen2.5-VL reads the image and title, writes the copy, and reviews the draft. |
| Projector | `checkpoint-122000/denoise_projector.bin` | A two-layer network maps 3,584-dimensional features to 2,560 dimensions. |
| Diffusion model (DM) | `z_image_merged_lora_3/` | The merged Transformer generates the image using the accompanying text encoder, tokenizer, VAE, and scheduler. |

**Use [run.sh](inference/merged_dm/run.sh) for inference.** The DM already includes the trained LoRA weights. The launcher disables the separate adapter in the evaluation configuration so the model applies those weights only once.

## 1. Set up the environment

Run the commands below in Bash from the repository root. Choose a working directory outside the repository on a Linux filesystem that supports symbolic links. Keep the same shell open so later commands can use the exported paths.

The reference run used Ubuntu 22.04, Python 3.10.22, PyTorch 2.5.1 with CUDA 12.1, Diffusers 0.36.0, and one NVIDIA A100 80 GB. The launcher requires an idle GPU with **more than 60,000 MiB free**. You can run the input and weight checks without a GPU.

```bash
export WORK="$HOME/codia-work"
export TOOL="$PWD/inference/merged_dm"
mkdir -p "$WORK"

conda create -n codia python=3.10 -y
conda activate codia
python -m pip install setuptools==75.8.2 wheel==0.45.1
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 torchvision==0.20.1+cu121
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r requirements.txt
```

[requirements.txt](requirements.txt) pins the direct dependencies, including Transformers 4.51.3, Tokenizers 0.21.1, and timm 1.0.15. See [versions.txt](inference/merged_dm/versions.txt) for the full package list from the reference run.

### Apply the Z-Image patches

Create a patched copy of Diffusers in a **new directory**. The script installs the CoDiA Transformer in that copy and adjusts attention mask broadcasting for image conditioning. Your installed Diffusers package stays unchanged.

```bash
export COMPAT_LIBS="$WORK/overlays/codia"
python "$TOOL/patch_diffusers.py" "$COMPAT_LIBS"
PYTHONPATH="$COMPAT_LIBS:$PWD" python "$TOOL/check_env.py"
```

Check that the report contains `"problems": []`. On subsequent runs, reuse the same `COMPAT_LIBS` path. If the environment already contains both patches, run `python "$TOOL/check_env.py"` to verify them before skipping this step.

To test the source checksums, dependency pins, and input helper using only Python and Pillow, run `python -m unittest discover -s tests -v`.

## 2. Download the weights

### Download from Hugging Face

The [verified model revision](https://huggingface.co/WendellH/CoDiA/tree/44558fa40b66796e257eadd83d3e3743796281d2) contains **40 model and configuration files totaling 71.56 GB**. Allow additional space for caches and outputs. If you already have both checkpoints, go to [Weight directory layout](#weight-directory-layout).

The `codia` environment includes the Hugging Face CLI. Sign in with an account that can read the model repository. If prompted, enter a [read token](https://huggingface.co/settings/tokens) in the terminal. If you are already signed in, use `hf auth whoami` to check the active account.

```bash
hf auth login
hf auth whoami
```

Choose an empty directory for the first download. The following commands pin the model revision and verify all files against the included SHA-256 manifest.

```bash
export WORK="${WORK:-$HOME/codia-work}"
export WEIGHTS_DIR="$WORK/weights"
export CODIA_REVISION="44558fa40b66796e257eadd83d3e3743796281d2"

hf download WendellH/CoDiA \
  --revision "$CODIA_REVISION" \
  --local-dir "$WEIGHTS_DIR" &&
  (cd "$WEIGHTS_DIR" && sha256sum -c SHA256SUMS)
```

Once all 40 entries report `OK`, proceed to [input preparation](#3-prepare-a-product-image). The files are ready to use without extraction or another LoRA merge.

For an offline GPU server, download on a connected machine and copy the entire directory to the server. Set `WEIGHTS_DIR` to the destination and run `(cd "$WEIGHTS_DIR" && sha256sum -c SHA256SUMS)` again.

<details>
<summary>Resolve access errors, interrupted downloads, or failed checksums</summary>

- For a `401`, `403`, or repository lookup error, check `hf auth whoami` and confirm that the same account can open the model page in a browser.
- If the transfer stops, rerun the download and verification commands with the same directory and revision.
- To replace one file, substitute its relative path from `SHA256SUMS` for `checkpoint-122000/univa/config.json` below.

```bash
hf download WendellH/CoDiA checkpoint-122000/univa/config.json \
  --revision "$CODIA_REVISION" --local-dir "$WEIGHTS_DIR" --force-download &&
  (cd "$WEIGHTS_DIR" && sha256sum -c SHA256SUMS)
```

</details>

<details>
<summary>Alternative for users who already have the 69 split tar volumes</summary>

Skip the Hugging Face download if you have all 30 volumes of `checkpoint-122000` and all 39 volumes of `z_image_merged_lora_3` from the same archive. Set `PARTS` to the directory containing the volumes. Extraction streams the data into a new `WEIGHTS_DIR` and requires about 68 GiB of additional space.

```bash
export WEIGHTS_DIR="$WORK/weights"
export PARTS="$WORK/parts"
(
  set -eo pipefail
  export LC_ALL=C
  ar_parts=("$PARTS"/CoDiA-weights-checkpoint-122000.tar.part-[0-9][0-9])
  dm_parts=("$PARTS"/CoDiA-weights-z_image_merged_lora_3.tar.part-[0-9][0-9])
  if [[ ${#ar_parts[@]} != 30 || ${#dm_parts[@]} != 39 ]]; then
    echo "Check the number of archive volumes." >&2
    exit 1
  fi
  mkdir "$WEIGHTS_DIR"
  cat "${ar_parts[@]}" | tar -xf - -C "$WEIGHTS_DIR"
  cat "${dm_parts[@]}" | tar -xf - -C "$WEIGHTS_DIR"
)
```

</details>

### Weight directory layout

Set `WEIGHTS_DIR` to the **parent directory of both checkpoints**. The Hugging Face command above already sets this variable. If you keep the weights elsewhere, run `export WEIGHTS_DIR="/path/to/weights"`. The launcher expects this layout, with all original shards and tokenizer files in place.

```text
$WEIGHTS_DIR/
├── checkpoint-122000/
│   ├── denoise_projector.bin
│   └── univa/
│       ├── config.json
│       ├── model.safetensors.index.json
│       ├── model-00001-of-00007.safetensors  …  model-00007-of-00007.safetensors
│       ├── tokenizer.json
│       ├── preprocessor_config.json
│       └── …
└── z_image_merged_lora_3/
    ├── transformer/
    ├── text_encoder/
    ├── tokenizer/
    ├── scheduler/
    └── vae/
```

Keep all seven `univa/` shards, three Transformer shards, and four text encoder shards. The launcher builds a Qwen2.5-VL configuration and index in each run directory and links to the original shards. You do not need a separate Qwen download. In a new shell, reactivate `codia` and restore `WORK`, `TOOL`, `WEIGHTS_DIR`, and `COMPAT_LIBS` if you use the patched copy.

## 3. Prepare a product image

Set `IMAGE` to a local product photo and replace `TITLE` with your product title. The reference workflow uses Chinese product titles and ad copy.

```bash
export IMAGE="$WORK/product.png"
export TITLE="Replace with your product title and key features"
export EVAL_DATA="$WORK/inputs/single.json"

python "$TOOL/make_input.py" \
  --image "$IMAGE" --title "$TITLE" --output "$EVAL_DATA"
```

[make_input.py](inference/merged_dm/make_input.py) checks that the image decodes and writes a new single-item JSON file. Choose another path if the file already exists. Add `--reference /path/to/reference.png` to supply a separate comparison image. Otherwise the comparison panel repeats the input photo. If you already have a [compatible input file](inference/merged_dm/README.md#input-format), set `EVAL_DATA` to its path.

## 4. Run inference

First check the source files, image paths, weight indexes, and AR tensor headers without using a GPU. Each invocation needs a new `RUN_DIR` because the full run repeats these checks. Replace `0` with your assigned GPU index or UUID from `nvidia-smi`.

```bash
export RUN_DIR="$WORK/runs/check-001"
bash "$TOOL/run.sh" --prepare-only

nvidia-smi
export GPU_ID=0
export RUN_DIR="$WORK/runs/generate-001"
bash "$TOOL/run.sh"
```

The GPU must have no active compute processes, less than 64 MiB in use, zero utilization, and more than 60,000 MiB free. Peak allocation during the reference run was about 37.6 GiB. The launcher reads local weights offline and disables W&B reporting and Torch compilation.

## 5. Inspect the results

Open **`$RUN_DIR/generated/predicted_images/0000.png`** to see the generated advertisement. The default run produces an 800 × 800 RGB image in 30 denoising steps.

| Path relative to `RUN_DIR` | What to check |
| --- | --- |
| `generated/titles_comparison.json` | Final copy and scene description from the AR model |
| `generated/concat_images/0000.png` | Input, generated image, and reference from left to right |
| `audit.json` | Tensor matches, review rounds, projector calls, image digest, and completion status |
| `effective.yaml` and `environment.json` | Resolved configuration, package versions, and patch checks |
| `generation.log` | Model loading and generation diagnostics |

Look for `complete=true`, `dm_adapter=null`, and `dm_steps=30` in `audit.json`. The expected tensor match counts are 729 for the AR model, 4 for the projector, and 521 for the DM Transformer.

In two runs of the same sample on the same server with identical weights and seeds, the final prompt, first-step conditioning, and initial noise matched. Both PNG files were byte-identical. This check covers a single input and environment. See the [inference guide](inference/merged_dm/README.md) for the generation settings and how to compare runs.

## License and acknowledgments

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code license and attribution. [Third-party notices](THIRD_PARTY_NOTICES.md) cover upstream code and model weights. The [Apache 2.0 license](LICENSES/Apache-2.0.txt) is included in the repository.
