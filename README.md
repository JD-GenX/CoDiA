# CoDiA

**[AAAI 2027] When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation**

CoDiA jointly generates an **ad title** and an **ad image** from a product image, a product description, and a **pool of selling points**. It plans what the title should say and what the image should show so the two convey complementary information.

<p align="center">
  <a href="https://arxiv.org/pdf/2612.44930"><img src="assets/nav/paper.svg" alt="Paper (PDF)"></a>
  <a href="https://huggingface.co/spaces/WendellH/CoDiA"><img src="assets/nav/demo.svg" alt="Interactive demo"></a>
  <a href="https://huggingface.co/WendellH/CoDiA"><img src="assets/nav/weights.svg" alt="Model weights"></a>
  <a href="#citation"><img src="assets/nav/citation.svg" alt="Citation"></a>
  <br>
  <a href="#1-set-up-the-environment"><img src="assets/nav/environment.svg" alt="Environment"></a>
  <a href="#2-download-the-weights"><img src="assets/nav/download.svg" alt="Download"></a>
  <a href="#3-prepare-the-product-inputs"><img src="assets/nav/inputs.svg" alt="Inputs"></a>
  <a href="#4-run-inference"><img src="assets/nav/inference.svg" alt="Inference"></a>
  <a href="#5-inspect-the-results"><img src="assets/nav/outputs.svg" alt="Outputs"></a>
  <a href="#ctr-reward-model"><img src="assets/nav/reward.svg" alt="CTR Reward Model"></a>
  <a href="inference/merged_dm/README.md#troubleshooting"><img src="assets/nav/troubleshooting.svg" alt="Troubleshooting"></a>
</p>

![CoDiA plans an ad title and visual priors, reviews them with SEC, and renders the paired image. During training, a CTR reward model ranks image-title pairs.](assets/codia-method.png)

**Figure 2. CoDiA overview.** The left and center show how the AR planner and DM renderer generate a coordinated image-title pair. The right shows how MGRPO uses feedback on complete pairs to train both models.

## Joint Ad Image-Title Generation

In the humidifier example above, the **ad title** highlights the six-liter capacity and quiet operation. The **visual text** inside the ad image covers other selling points, including smart humidity control and UVC sterilization.

CoDiA uses a **Cooperative Diffusion–Autoregressive** framework to generate the pair $\mathcal{A} = (T, I_a)$ from multimodal product information $\mathcal{P} = (I_p, D, \mathcal{S})$.

1. **Autoregressive-based semantic planning.** The autoregressive semantic planner (AR planner, Qwen2.5-VL) jointly generates the ad title $T$ and visual priors $V$. The visual priors comprise a background prompt and visual text selected from the pool of selling points $\mathcal{S}$.
2. **Self-Evaluation Coordination (SEC).** The same AR planner checks the title and visual priors for contextual consistency, information redundancy, and semantic consistency. It can revise the plan before image synthesis.
3. **Diffusion-based visual rendering.** An MLP projector maps the planner’s hidden states into the conditioning space of the diffusion-based visual renderer (DM renderer, Z-Image). The renderer uses the plan, product image, and selected visual text to synthesize the ad image $I_a$.

For preference alignment, the paper introduces **Multimodal Group Relative Policy Optimization (MGRPO)**. A click-through rate (CTR) reward model ranks complete image-title pairs for the same product. Both the AR planner and the DM renderer learn from the pair-level feedback.

The [Hugging Face demo](https://huggingface.co/spaces/WendellH/CoDiA) lets you compare a product photo with the generated ad image, read the paired title, and inspect how SEC revised the plan. It shows a recorded inference run and lets you prepare your own inputs in the browser.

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

| Component | Path under `WEIGHTS_DIR` | Contents |
| --- | --- | --- |
| AR planner | `checkpoint-122000/univa/` | Qwen2.5-VL weights, tokenizer, and processor |
| MLP projector | `checkpoint-122000/denoise_projector.bin` | Two-layer projection from 3,584 to 2,560 dimensions |
| DM renderer | `z_image_merged_lora_3/` | Merged Z-Image Transformer, text encoder, tokenizer, VAE, and scheduler |

Use [run.sh](inference/merged_dm/run.sh) for inference. The DM renderer already includes the trained LoRA weights. The launcher disables the separate adapter so it applies those weights only once.

### Download from Hugging Face

The [generation checkpoints](https://huggingface.co/WendellH/CoDiA) contain **40 model and configuration files totaling 71.56 GB**. You can download them without signing in. If you already have the generation weights, check the [directory layout](#weight-directory-layout).

The `codia` environment includes the Hugging Face CLI. Choose an empty directory for the first download. The following commands pin the [verified revision](https://huggingface.co/WendellH/CoDiA/tree/11af0e09914c202c1208f0ca0f13096053c06d3f) and verify all files against the included SHA-256 manifest.

```bash
export WORK="${WORK:-$HOME/codia-work}"
export WEIGHTS_DIR="$WORK/weights"
export CODIA_REVISION="11af0e09914c202c1208f0ca0f13096053c06d3f"

hf download WendellH/CoDiA \
  --revision "$CODIA_REVISION" \
  --local-dir "$WEIGHTS_DIR" &&
  (cd "$WEIGHTS_DIR" && sha256sum -c SHA256SUMS)
```

Once all 40 entries report `OK`, proceed to [input preparation](#3-prepare-the-product-inputs). The files are ready to use without extraction or another LoRA merge.

For an offline GPU server, download on a connected machine and copy the entire directory to the server. Set `WEIGHTS_DIR` to the destination and run `(cd "$WEIGHTS_DIR" && sha256sum -c SHA256SUMS)` again.

<details>
<summary>Resume an interrupted download or replace a file that failed verification</summary>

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

<a name="3-prepare-a-product-image"></a>

## 3. Prepare the product inputs

To use the [demo](https://huggingface.co/spaces/WendellH/CoDiA), choose a product image, enter its description and selling points, and export the input ZIP. Extract both files into the same directory, set `EVAL_DATA` to the full path of `single.json`, and [run inference](#4-run-inference). Alternatively, create the input locally with the Python example below.

| Paper input | JSON field | What to supply |
| --- | --- | --- |
| Product image $I_p$ | `f_path_trans` | A local image that clearly shows the product. |
| Product description $D$ | `sku_title_cn` | The product name and factual attributes from its listing. CoDiA generates the ad title separately. |
| Pool of selling points $\mathcal{S}$ | `word_list` | A JSON array of short phrases. The planner is prompted to choose up to three for the visual text. The pool can contain more than three. |

The example below adapts the humidifier in Figure 2. The checkpoint uses Chinese product descriptions and selling points. Replace the image, description, and selling points together for your product. Run this block from the repository root.

```bash
export IMAGE="$WORK/product.png"
export EVAL_DATA="$WORK/inputs/single.json"

python - "$IMAGE" "$EVAL_DATA" <<'PY'
import json
import sys
from pathlib import Path
from inference.merged_dm.make_input import make_record

image, output = map(Path, sys.argv[1:])
description = "家用卧室智能无雾加湿器，6L大容量，静音运行"
selling_points = ["6L大容量", "智能恒湿", "UVC除菌", "静音运行", "7重净化除菌"]

record = make_record(image, description)
record["word_list"] = selling_points
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("x", encoding="utf-8") as f:
    json.dump([record], f, ensure_ascii=False, indent=2)
PY
```

[make_record](inference/merged_dm/make_input.py) checks the image and fills in the other fields. The `make_input.py` CLI takes the product description through `--title` and leaves `word_list` empty. The example above sets the pool explicitly and writes a new single-item JSON file. If you already have a [compatible input file](inference/merged_dm/README.md#input-format), point `EVAL_DATA` to it.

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

The two outputs of a run are the **generated ad title** and its **paired ad image**.

| Output | Where to find it under `$RUN_DIR/generated/` |
| --- | --- |
| Ad title $T$ | In `titles_comparison.json`, read the text between `<title>` and `</title>` in the first record’s `pred_title`. |
| Ad image $I_a$ | Open `predicted_images/0000.png`, an 800 × 800 RGB image generated in 30 denoising steps. |

### Extract the generated ad title

The `pred_title` field stores the entire plan. Its `<prompt>` block contains the background prompt and selected visual text. In the example above, `gt_title` simply repeats the input product description. The following command extracts the generated ad title and prints the path to its paired image.

```bash
python - "$RUN_DIR/generated" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
plan = json.loads((root / "titles_comparison.json").read_text(encoding="utf-8"))[0]["pred_title"]
title = re.search(r"<title>(.*?)</title>", plan, re.DOTALL).group(1).strip()
print("Ad title", title)
print("Ad image", root / "predicted_images/0000.png")
PY
```

### Check the run

| Path relative to `RUN_DIR` | What to check |
| --- | --- |
| `generated/concat_images/0000.png` | Input, generated image, and reference from left to right |
| `audit.json` | Initial and final plans (`ar_initial` and `ar_final`), SEC rounds, tensor matches, and completion status |
| `effective.yaml` and `environment.json` | Resolved configuration, package versions, and patch checks |
| `generation.log` | Model loading and generation diagnostics |

Look for `complete=true`, `dm_adapter=null`, and `dm_steps=30` in `audit.json`. The expected tensor match counts are 729 for the AR planner, 4 for the MLP projector, and 521 for the DM renderer’s Transformer.

We ran one reference sample with an empty selling point pool twice on the same server, using the same weights and seeds. The final ad title, visual priors, first-step conditioning, and initial noise matched. Both PNG files were byte-identical. See the [inference guide](inference/merged_dm/README.md) for the generation settings and how to compare runs.

## CTR Reward Model

The CTR Reward Model is built on Qwen3-VL. The weights are available at [`reward_models/checkpoint-49000`](https://huggingface.co/WendellH/CoDiA/tree/main/reward_models/checkpoint-49000) and [`reward_models/checkpoint-24000`](https://huggingface.co/WendellH/CoDiA/tree/main/reward_models/checkpoint-24000).

To rank ads for the same product, save the image–title pairs in `pairs.json`.

```json
[{"id": "lamp", "candidates": [
  {"image": "a.png", "title": "三档调光，阅读更舒适"},
  {"image": "b.png", "title": "柔和暖光，点亮床头"}
]}]
```

Run the following commands from the repository root in a fresh Python 3.10 environment.

```bash
python -m pip install -r inference/reward_model/requirements.txt
MODEL=reward_models/checkpoint-24000
hf download WendellH/CoDiA --include "$MODEL/*" --local-dir ./weights
python inference/reward_model/rank.py --model-dir "./weights/$MODEL" --input pairs.json --output rankings.json
```

## Citation

If you use CoDiA in your research, please cite [our paper](https://arxiv.org/abs/2612.44930).

```bibtex
@misc{huang2026imagesspeaktitlescooperative,
  title         = {When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation},
  author        = {Wenhong Huang and Shen Zhang and Jiahao Fan and Weizhen Wang and
                   Ke Cao and Haohan Wang and Yexing Xu and Wei Feng and
                   Yuxin Qin and Ao Ma and Yuhao Luo and Jinyuan Zhao and
                   Zheng Zhang and Jingjing Lv and Changping Peng and Fangjun Huang},
  year          = {2026},
  eprint        = {2612.44930},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.44930}
}
```

## License and acknowledgments

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code license and attribution. [Third-party notices](THIRD_PARTY_NOTICES.md) cover upstream code and model weights. The [Apache 2.0 license](LICENSES/Apache-2.0.txt) is included in the repository.

## Copyright & Licensing

© JD.COM. All rights reserved. The datasets and code provided in this repository are licensed exclusively for academic research purposes. Commercial use, reproduction, or distribution requires express written permission from JD.COM. Unauthorized commercial use constitutes a violation of these terms and is strictly prohibited.
