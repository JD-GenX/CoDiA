import torch
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ACRFTrainer:

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        turbo_steps: int = 10,
        shift: float = 3.0,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.turbo_steps = turbo_steps
        self.shift = shift

        self._compute_anchors()

        logger.info(f"[START] AC-RF Trainer 初始化完成")
        logger.info(f"   锚点 sigmas: {self.anchor_sigmas.tolist()}")
        logger.info(f"   对应 timesteps: {self.anchor_timesteps.tolist()}")

    def _compute_anchors(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=self.num_train_timesteps,
            shift=self.shift,
        )

        scheduler.set_timesteps(
            num_inference_steps=self.turbo_steps,
            device="cpu"
        )

        timesteps = scheduler.timesteps.cpu()
        sigmas = scheduler.sigmas.cpu()

        self.anchor_timesteps = timesteps
        self.anchor_sigmas = sigmas[:-1]

        logger.info(f"[OK] 从真实 Scheduler 加载锚点")
        logger.info(f"   Timesteps: {self.anchor_timesteps.tolist()}")
        logger.info(f"   Sigmas: {self.anchor_sigmas.tolist()}")

    def sample_batch(
        self,
        latents: torch.Tensor,
        noise: torch.Tensor,
        jitter_scale: float = 0.02,
        stratified: bool = True,
        use_anchor: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = latents.shape[0]
        device = latents.device
        dtype = latents.dtype

        if use_anchor:
            if stratified and batch_size >= self.turbo_steps:
                base_indices = torch.arange(self.turbo_steps, device=device)
                repeats = batch_size // self.turbo_steps
                remainder = batch_size % self.turbo_steps
                indices = torch.cat([
                    base_indices.repeat(repeats),
                    base_indices[torch.randperm(self.turbo_steps, device=device)[:remainder]]
                ])
                indices = indices[torch.randperm(batch_size, device=device)]
            else:
                indices = torch.randint(0, self.turbo_steps, (batch_size,), device=device)

            base_sigmas = self.anchor_sigmas.to(device=device, dtype=dtype)[indices]
            jitter = torch.randn_like(base_sigmas) * jitter_scale
            sampled_sigmas = (base_sigmas + jitter).clamp(0.001, 0.999)
        else:
            sampled_sigmas = torch.rand(batch_size, device=device, dtype=dtype)

            if self.shift > 0:
                sampled_sigmas = (sampled_sigmas * self.shift) / (1 + (self.shift - 1) * sampled_sigmas)

            sampled_sigmas = sampled_sigmas.clamp(0.001, 0.999)

        sampled_timesteps = sampled_sigmas * self.num_train_timesteps

        sigma_broadcast = sampled_sigmas.view(batch_size, 1, 1, 1)

        noisy_latents = sigma_broadcast * noise + (1 - sigma_broadcast) * latents

        target_velocity = noise - latents

        return noisy_latents, sampled_timesteps, target_velocity

    def compute_loss(
        self,
        model_output: torch.Tensor,
        target_velocity: torch.Tensor,
        latents_noisy: torch.Tensor,
        timesteps: torch.Tensor,
        target_x0: torch.Tensor,
        lambda_charbonnier: float = 1.0,
        lambda_cosine: float = 0.1,
        lambda_fft: float = 0.1,
        snr_gamma: float = 5.0,
        snr_floor: float = 0.1,
    ) -> torch.Tensor:
        if snr_gamma > 0:
            sigmas = timesteps.float() / self.num_train_timesteps
            sigmas_clamped = sigmas.clamp(min=0.001, max=0.999)
            snr = ((1 - sigmas_clamped) / sigmas_clamped) ** 2

            clipped_snr = torch.clamp(snr, max=snr_gamma)
            snr_weight = clipped_snr / (snr + 1)

            if snr_floor > 0:
                snr_weight = torch.maximum(snr_weight, torch.tensor(snr_floor, device=snr_weight.device))

            snr_weight = snr_weight.view(-1, 1, 1, 1)
        else:
            snr_weight = 1.0

        diff = model_output - target_velocity
        loss_per_sample = torch.sqrt(diff**2 + 1e-6)
        loss_charbonnier = (loss_per_sample * snr_weight).mean()

        pred_flat = model_output.view(model_output.shape[0], -1)
        target_flat = target_velocity.view(target_velocity.shape[0], -1)
        cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=1).mean()
        one = torch.ones(1, device=model_output.device, dtype=model_output.dtype)
        loss_cosine = one.squeeze() - cos_sim

        if lambda_fft > 0:

            sigmas = timesteps / self.num_train_timesteps
            sigmas_broad = sigmas.view(-1, 1, 1, 1)

            pred_x0 = latents_noisy - sigmas_broad * model_output

            loss_fft = self._compute_fft_loss(pred_x0, target_x0)
        else:
            loss_fft = torch.zeros(1, device=model_output.device, dtype=model_output.dtype).squeeze()

        total_loss = (
            lambda_charbonnier * loss_charbonnier +
            lambda_cosine * loss_cosine +
            lambda_fft * loss_fft
        )

        return total_loss

    def _compute_fft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(0)

        B, C, H, W = pred.shape
        original_dtype = pred.dtype
        pred_fp32 = pred.float()
        target_fp32 = target.float()

        try:
            pred_fft = torch.fft.fft2(pred_fp32, norm='ortho')
            target_fft = torch.fft.fft2(target_fp32, norm='ortho')
            pred_fft = torch.fft.fftshift(pred_fft, dim=(-2, -1))
            target_fft = torch.fft.fftshift(target_fft, dim=(-2, -1))

            freq_y = torch.linspace(-0.5, 0.5, H, device=pred.device, dtype=torch.float32).view(-1, 1)
            freq_x = torch.linspace(-0.5, 0.5, W, device=pred.device, dtype=torch.float32).view(1, -1)
            freq_dist = torch.sqrt(freq_y ** 2 + freq_x ** 2)
            freq_dist = freq_dist / 0.707

            cutoff = 0.25
            sharpness = 12.0
            highpass_mask = torch.sigmoid((freq_dist - cutoff) * sharpness)
            highpass_mask = highpass_mask.view(1, 1, H, W)

            eps = 1e-8
            pred_amp = torch.log1p(pred_fft.abs() + eps)
            target_amp = torch.log1p(target_fft.abs() + eps)

            diff = (pred_amp - target_amp).abs()
            masked_diff = diff * highpass_mask

            highpass_sum = highpass_mask.sum()
            if highpass_sum > 0:
                loss = (masked_diff.sum()) / (highpass_sum * B * C)
            else:
                loss = masked_diff.mean()

            return loss.to(original_dtype)

        except RuntimeError as e:
            if "powers of two" in str(e) or "cuFFT" in str(e):
                logger.debug(f"FFT loss disabled for dimensions {H}x{W}: {e}")
                return torch.tensor(0.0, device=pred.device, dtype=original_dtype)
            else:
                raise

    def verify_setup(self):
        logger.info(f"训练时间步总数: {self.num_train_timesteps}")
        logger.info(f"Turbo 步数: {self.turbo_steps}")
        logger.info(f"Shift 参数: {self.shift}")

        anchor_info = " | ".join([f"{i}:{sigma:.3f}" for i, sigma in enumerate(self.anchor_sigmas)])
        logger.info(f"锚点配置 ({len(self.anchor_sigmas)}个): {anchor_info}")
        logger.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    trainer = ACRFTrainer(turbo_steps=10, shift=3.0)
    trainer.verify_setup()

    batch_size = 4
    latents = torch.randn(batch_size, 16, 128, 128)
    noise = torch.randn_like(latents)

    noisy, timesteps, target = trainer.sample_batch(latents, noise)

    print(f"\n[OK] 测试通过！")
    print(f"输入形状: {noisy.shape}")
    print(f"Timesteps: {timesteps}")
    print(f"目标形状: {target.shape}")
