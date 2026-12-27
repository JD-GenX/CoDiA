# Third-party notices

CoDiA incorporates code from the projects below. The code repository distributes no model weights. Separate license terms apply to the weights.

## Code

| Project | License | Use in CoDiA |
| --- | --- | --- |
| [UniWorld-V1](https://github.com/PKU-YuanGroup/UniWorld-V1) | MIT | Much of `univa/` derives from UniWorld-V1. Copyright © 2025 PKU-YUAN-Lab (袁粒课题组-北大信工). See [LICENSE](LICENSE) and [NOTICE](NOTICE). |
| [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Installed as a Python dependency. |
| [Diffusers](https://github.com/huggingface/diffusers) | Apache-2.0 | CoDiA patches Z-Image in Diffusers 0.36.0. The moving average implementation in `univa/utils/create_ema.py` adapts the [Diffusers training utilities](https://github.com/huggingface/diffusers/blob/main/src/diffusers/training_utils.py). |
| [Z-Image](https://github.com/Tongyi-MAI/Z-Image) | See upstream | Source of the Z-Image implementation and patches in `Z-image-train/`. The latent and VAE utilities also draw on musubi-tuner. |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Apache-2.0 | Optional OCR evaluation utilities. |

## Model weights

| Model | License | Use |
| --- | --- | --- |
| Z-Image / Z-Image-Base | See upstream | Download separately and follow the applicable terms. |
| Qwen3-VL / Qwen2.5-VL | Apache-2.0 | The inference checkpoint includes Qwen2.5-VL. |
| FLUX.1-dev | **FLUX.1 [dev] Non-Commercial License** | The optional FLUX path is for non-commercial use only. The default inference path uses Z-Image. |

## Citation

Please also cite UniWorld if you use this work.

```bibtex
@article{lin2025uniworld,
  title={UniWorld: High-Resolution Semantic Encoders for Unified Visual Understanding and Generation},
  author={Lin, Bin and Li, Zongjian and Cheng, Xinhua and Niu, Yuwei and Ye, Yang and He, Xianyi and Yuan, Shenghai and Yu, Wangbo and Wang, Shaodong and Ge, Yunyang and others},
  journal={arXiv preprint arXiv:2506.03147},
  year={2025}
}
```
