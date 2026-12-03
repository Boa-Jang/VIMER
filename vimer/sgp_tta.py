"""SGP-TTA: Skeleton-Guided Progressive Test-Time Adaptation for Thin Curvilinear Structures (Jang et al., AAAI 2027).
Official code and DRIVE checkpoint: https://github.com/Boa-Jang/SGP-TTA
Copyright (c) 2026 Boa Jang. Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
"""
import copy

import torch
import torch.nn as nn
import numpy as np
from skimage.morphology import skeletonize, dilation, disk

# =============================================================================
# Progressive Batch Normalization
# =============================================================================
class ProgBN(nn.BatchNorm2d):

    def __init__(self, num_features, temperature=5):
        super(ProgBN, self).__init__(num_features)
        self.temperature = temperature
        self.sample_num = 0

    def get_mu_var(self, x):
        C = x.shape[1]

        # Current batch statistics (detached — targets, no gradient)
        cur_mu = x.mean((0, 2, 3), keepdim=True).detach()
        cur_var = x.var((0, 2, 3), correction=0, keepdim=True).detach()

        # Source statistics from pre-training
        src_mu = self.running_mean.view(1, C, 1, 1)
        src_var = self.running_var.view(1, C, 1, 1)

        # Blend source ↔ current target statistics by a monotonic
        # square-root schedule of the target-sample counter.
        alpha = np.sqrt(self.sample_num) / (np.sqrt(self.sample_num) + self.temperature)
        new_mu = alpha * cur_mu + (1 - alpha) * src_mu
        new_var = alpha * cur_var + (1 - alpha) * src_var

        return new_mu, new_var

    def forward(self, x):
        N, C, H, W = x.shape

        new_mu, new_var = self.get_mu_var(x)

        new_sig = (new_var + self.eps).sqrt()
        out = (
            ((x - new_mu) / new_sig)
            * self.weight.view(1, C, 1, 1)
            + self.bias.view(1, C, 1, 1)
        )
        return out


def convert_bn_to_progbn(model, temperature=5):
    for name, module in model.named_children():
        if isinstance(module, nn.BatchNorm2d) and not isinstance(module, ProgBN):
            progbn = ProgBN(module.num_features, temperature=temperature)
            progbn.load_state_dict(module.state_dict(), strict=False)

            if module.running_mean is not None:
                device = module.running_mean.device
            elif module.weight is not None:
                device = module.weight.device
            else:
                device = torch.device('cpu')

            progbn = progbn.to(device)
            setattr(model, name, progbn)
        else:
            convert_bn_to_progbn(module, temperature=temperature)
    return model


# =============================================================================
# SGPTTA: Skeleton-Guided Progressive Test-Time Adaptation
# =============================================================================
class SGPTTA:
    def __init__(
        self,
        model,
        temperature=1,
        lr=1e-3,
        num_steps=1,
        entropy_weight=1.0,
        skeleton_weight=1.0,
        dilate_radius=2,
    ):
        self.model = model
        self.temperature = temperature
        self.lr = lr
        self.num_steps = num_steps
        self.entropy_weight = entropy_weight
        self.skeleton_weight = skeleton_weight
        self.dilate_radius = dilate_radius

        # ---- Convert BN → ProgBN ----
        self.model = convert_bn_to_progbn(model, temperature=temperature)

        # ---- Freeze everything, unfreeze only BN affine params ----
        for param in self.model.parameters():
            param.requires_grad = False

        self.bn_params = []
        for m in self.model.modules():
            if isinstance(m, ProgBN):
                m.weight.requires_grad = True   # γ
                m.bias.requires_grad = True      # β
                self.bn_params.append(m.weight)
                self.bn_params.append(m.bias)

        # Single optimizer shared across both phases
        self.optimizer = torch.optim.Adam(self.bn_params, lr=lr)
        self.adaptation_count = 0

        # Snapshot for reset(): source-model state (γ/β + running stats + buffers).
        self.source_state = copy.deepcopy(self.model.state_dict())

    def __call__(self, x):
        final_prob = self.adapt(x)

        eps = 1e-7
        final_prob = torch.clamp(final_prob, eps, 1 - eps)
        return torch.log(final_prob / (1 - final_prob))

    def _advance_sample_counter(self, batch_size):
        """Bump the target-sample counter once per adapt() call so `sample_num`
        matches the number of target images processed — not the number of
        forward passes (MVI × adaptation + final prediction)."""
        self.adaptation_count += batch_size
        for m in self.model.modules():
            if isinstance(m, ProgBN):
                m.sample_num = self.adaptation_count

    def adapt(self, x):
        self.model.eval()
        self._set_bn_train_mode(True)

        # Bump n exactly once per target batch. Adaptation and final
        # prediction share the same n from this point on.
        self._advance_sample_counter(batch_size=x.shape[0])

        for step in range(self.num_steps):
            self.optimizer.zero_grad()

            aug_preds = self._get_augmented_predictions(x)
            mean_pred = aug_preds.mean(dim=0)

            # Entropy loss on consensus map
            L_entropy = self._compute_entropy_loss(mean_pred)

            # Skeleton-recall loss
            L_skeleton = self._consensus_skeleton_recall_loss(aug_preds)

            loss = (
                self.entropy_weight * L_entropy
                + self.skeleton_weight * L_skeleton
            )

            loss.backward()
            self.optimizer.step()

        # =============================================
        # Final Prediction (eval mode, multi-view average)
        # =============================================
        self.model.eval()
        with torch.no_grad():
            aug_preds = self._get_augmented_predictions(x)
            final_prob = aug_preds.mean(dim=0)

        return final_prob

    def reset(self):
        """Restore the source model and rebuild the optimizer so that
        adaptation state does not leak across target domains."""
        # bn_params reference the same nn.Parameter objects; load_state_dict
        # writes into their .data in place, so the reference list stays valid.
        self.model.load_state_dict(self.source_state, strict=True)
        self.optimizer = torch.optim.Adam(self.bn_params, lr=self.lr)

        self.adaptation_count = 0
        for m in self.model.modules():
            if isinstance(m, ProgBN):
                m.sample_num = 0

    def get_stats(self):
        return {
            'adaptation_count': self.adaptation_count,
            'num_bn_params': len(self.bn_params),
            'num_steps': self.num_steps,
        }

    def _set_bn_train_mode(self, train=True):
        for m in self.model.modules():
            if isinstance(m, ProgBN):
                m.train(train)

    def _get_augmented_predictions(self, x):
        augmentations = [
            (x, lambda y: y),
            (torch.flip(x, dims=[-1]), lambda y: torch.flip(y, dims=[-1])),
            (torch.flip(x, dims=[-2]), lambda y: torch.flip(y, dims=[-2])),
            (torch.rot90(x, k=1, dims=[-2, -1]),
             lambda y: torch.rot90(y, k=3, dims=[-2, -1])),
            (torch.rot90(x, k=2, dims=[-2, -1]),
             lambda y: torch.rot90(y, k=2, dims=[-2, -1])),
            (torch.rot90(x, k=3, dims=[-2, -1]),
             lambda y: torch.rot90(y, k=1, dims=[-2, -1])),
        ]

        predictions = []
        for x_aug, reverse_fn in augmentations:
            output = self.model(x_aug)
            if isinstance(output, tuple):
                output = output[0]

            prob = torch.sigmoid(output)
            predictions.append(reverse_fn(prob))

        return torch.stack(predictions)

    def _compute_entropy_loss(self, pred):
        """Binary entropy: H(p) = -p log p - (1-p) log(1-p)"""
        eps = 1e-8
        entropy = -(
            pred * torch.log(pred + eps)
            + (1 - pred) * torch.log(1 - pred + eps)
        )
        return entropy.mean()

    def _extract_skeleton(self, pred_binary):
        device = pred_binary.device
        pred_np = pred_binary.detach().cpu().numpy()
        B, C, H, W = pred_np.shape

        skeletons = np.zeros_like(pred_np, dtype=np.float32)
        selem = disk(self.dilate_radius)

        for b in range(B):
            for c in range(C):
                binary = pred_np[b, c] > 0.5
                if binary.sum() > 0:
                    skel = skeletonize(binary)
                    tubed = dilation(skel, selem)
                    skeletons[b, c] = tubed.astype(np.float32)

        return torch.from_numpy(skeletons).to(device)

    def _consensus_skeleton_recall_loss(self, aug_preds): # consensus skeleton recall loss, CSR Loss
        n_aug = aug_preds.shape[0]
        mean_pred = aug_preds.mean(dim=0)

        # Extract consensus skeleton (no gradient)
        with torch.no_grad():
            mean_binary = (mean_pred > 0.5).float()
            consensus_skeleton = self._extract_skeleton(mean_binary)

        skeleton_sum = consensus_skeleton.sum() + 1e-8

        total_recall_loss = 0
        for i in range(n_aug):
            recall = (aug_preds[i] * consensus_skeleton).sum() / skeleton_sum
            total_recall_loss += (1 - recall)

        return total_recall_loss / n_aug
