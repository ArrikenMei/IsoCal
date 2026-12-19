"""Adapter for an already initialized OpenGait silhouette encoder."""

import numpy as np
import torch


def silhouette_encoder(model, device='cpu'):
    """Use the encoder's inference embedding for aligned 64 x 64 silhouettes."""
    device = torch.device(device)
    model = model.to(device).eval()

    @torch.inference_mode()
    def encode(clip):
        if clip.ndim == 4 and clip.shape[1] == 1:
            clip = clip[:, 0]
        if clip.shape[1:] != (64, 64) or clip.dtype != np.uint8:
            raise ValueError('Expected [T, 64, 64] uint8 silhouettes')
        cropped = np.ascontiguousarray(clip[..., 10:-10])
        x = torch.as_tensor(cropped, dtype=torch.float32, device=device) / 255.
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            result = model(([x.unsqueeze(0)], None, None, None, None))
        return result['inference_feat']['embeddings'][0].float()

    return encode
