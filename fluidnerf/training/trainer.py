"""FluidNeRF training loop. Author: Samarjith Biswas"""
from __future__ import annotations
import logging, time
import torch
from fluidnerf.models.nerf import FluidNeRF, VolumeRenderer
from fluidnerf.training.config import TrainingConfig

logger = logging.getLogger(__name__)

class NeRFTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = FluidNeRF(
            pos_encoding_freqs=config.pos_encoding_freqs,
            dir_encoding_freqs=config.dir_encoding_freqs,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.renderer = VolumeRenderer(n_samples_coarse=config.n_samples_coarse).to(self.device)
        self.history = {"loss": [], "psnr": []}

    def fit(self, rays_o, rays_d, target_rgb):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, self.config.scheduler_step, self.config.scheduler_gamma)
        n_rays = rays_o.shape[0]
        logger.info(f"Training FluidNeRF ({self.model.count_parameters():,} params) on {n_rays} rays")
        start = time.time()
        for epoch in range(self.config.epochs):
            idx = torch.randperm(n_rays)[:self.config.batch_size_rays]
            o, d, t = rays_o[idx].to(self.device), rays_d[idx].to(self.device), target_rgb[idx].to(self.device)
            optimizer.zero_grad()
            result = self.renderer.render_rays(self.model, o, d)
            loss = torch.nn.functional.mse_loss(result["rgb"], t)
            loss.backward(); optimizer.step(); scheduler.step()
            psnr = -10 * torch.log10(loss).item()
            self.history["loss"].append(loss.item()); self.history["psnr"].append(psnr)
            if (epoch + 1) % self.config.log_interval == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.epochs} | Loss: {loss.item():.6f} | PSNR: {psnr:.2f} dB")
        logger.info(f"Done in {time.time()-start:.1f}s. Final PSNR: {psnr:.2f} dB")
        return self.history

    def save(self, path="checkpoints/nerf_model.pt"):
        self.model.save(path)
