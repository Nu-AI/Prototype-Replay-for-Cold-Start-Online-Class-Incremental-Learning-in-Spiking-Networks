# -----------------------------------------------------------------------------
# This file is derived from the DECOLLE public repository.
#
# Modifications:
# Modified by: Fatima Tuz Zohora
# Modification dates: 2025-2026
#
# Modified for the code accompanying:
# Fatima Tuz Zohora and Dhireesha Kudithipudi,
# "Prototype Replay for Cold-Start Online Class-Incremental Learning in Spiking Networks",
# ACM International Conference on Neuromorphic Systems, 2026.
#
# This file is distributed under the same GPL terms as the DECOLLE repository.
# See the license file included with this repository.
# -----------------------------------------------------------------------------

import snntorch as snn
from snntorch import spikegen
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, TensorDataset, Dataset, RandomSampler
import torch.nn.functional as F

import torch
import numpy as np
import importlib
import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import random
import copy
from collections import deque, defaultdict

# defining activations
relu = torch.relu 
sigmoid = torch.sigmoid  

class DECOLLELoss_task(object):
    """
    Task-aware DECOLLE loss:
      - Computes per-layer local losses (like original DECOLLELoss)
      - Optionally restricts supervision to `current_classes`
        * drops samples whose label is not in current_classes
        * slices logits/targets to only current_classes columns
      - Handles mask shapes robustly:
        * mask can be scalar, [B], [B,1], or [B,C_total]
        * after sample filtering, mask is sliced to match filtered batch
        * if mask is class-wise ([B,C_total]), it is also sliced to current_classes
      - Regularization follows original DECOLLELoss structure as closely as possible.
    """
    def __init__(self, loss_fn, net, reg_l=None):
        self.loss_fn = loss_fn
        self.nlayers = len(net)
        self.num_losses = len([l for l in loss_fn if l is not None])
        self.loss_layer = [i for i, l in enumerate(loss_fn) if l is not None]

        if len(loss_fn) != self.nlayers:
            warnings.warn(
                "Mismatch in number of loss functions and layers. "
                "You need to specify one loss function per layer"
            )

        if reg_l is None:
            self.reg_l = [0 for _ in range(self.nlayers)]
        else:
            if len(reg_l) != self.nlayers:
                warnings.warn("reg_l should have one value per layer; mismatched length.")
            self.reg_l = reg_l

    def __len__(self):
        return self.nlayers

    @staticmethod
    def _as_long_classes(current_classes, device):
        if current_classes is None:
            return None
        if isinstance(current_classes, torch.Tensor):
            cc = current_classes.to(device=device, dtype=torch.long)
        else:
            cc = torch.tensor(current_classes, device=device, dtype=torch.long)
        return cc

    @staticmethod
    def _compute_sample_mask_from_target(target_onehot, current_classes):
        """
        target_onehot: [B, C_total]
        current_classes: [K]
        returns: sample_mask [B] boolean
        """
        target_idx = target_onehot.argmax(dim=1)  # [B]
        # Use isin if available; otherwise fallback
        if hasattr(torch, "isin"):
            return torch.isin(target_idx, current_classes)
        # fallback: (target_idx[...,None] == current_classes[None,...]).any(-1)
        return (target_idx.unsqueeze(1) == current_classes.unsqueeze(0)).any(dim=1)

    @staticmethod
    def _slice_mask(mask, sample_mask, current_classes=None):
        """
        Normalize and slice mask to match the filtered batch and optionally class subset.

        Accepts:
          - mask: scalar or tensor shaped [B], [B,1], [B,C_total]
          - sample_mask: boolean [B] (or None)
          - current_classes: [K] (or None)

        Returns:
          - mask_i suitable for broadcasting with r_i/target_i:
            * if logits are [B', K] -> mask_i is [B',1] or [B',K]
        """
        if not isinstance(mask, torch.Tensor):
            return 1

        mask_i = mask

        # Ensure mask has batch as first dim if possible
        # Allowed: [B], [B,1], [B,C_total]
        if sample_mask is not None:
            mask_i = mask_i[sample_mask]

        # If mask is [B'] make it [B',1] so it broadcasts across classes/features
        if mask_i.ndim == 1:
            mask_i = mask_i.unsqueeze(1)

        # If mask is class-wise ([B', C_total]) and we are slicing classes, slice mask too
        if current_classes is not None and mask_i.ndim == 2 and mask_i.shape[1] > 1:
            # If mask matches total class dim, slice to task classes
            if mask_i.shape[1] >= int(current_classes.max().item()) + 1:
                mask_i = mask_i[:, current_classes]

        return mask_i

    def __call__(self, s, r, u, target, mask=1, sum_=True, current_classes=None):
        """
        Args:
          s, r, u: lists of tensors, one per layer.
            - r[i] typically [B, C_total] (logits from local readout)
            - u[i] arbitrary layer state (will be flattened for regs)
          target: one-hot [B, C_total]
          mask: scalar or tensor broadcastable to r/target at this timestep
          current_classes: iterable or tensor of class indices for current task
        """
        loss_tv = []

        # Normalize current_classes
        cc = self._as_long_classes(current_classes, device=target.device)

        # If current_classes provided, build sample_mask once per call (same for all layers)
        sample_mask = None
        if cc is not None:
            sample_mask = self._compute_sample_mask_from_target(target, cc)
            if sample_mask.sum().item() == 0:
                # No relevant samples in this timestep/batch => return 0 loss
                return sum(loss_tv) if sum_ else loss_tv

        for i, loss_layer in enumerate(self.loss_fn):
            if loss_layer is None:
                continue

            r_i = r[i]
            u_i = u[i]
            target_i = target

            # Apply task filtering
            if cc is not None:
                # Filter samples first
                r_i = r_i[sample_mask]
                target_i = target_i[sample_mask]
                u_i = u_i[sample_mask]

                # Then slice class columns to current task classes
                r_i = r_i[:, cc]
                target_i = target_i[:, cc]

                # Slice mask consistently
                mask_i = self._slice_mask(mask, sample_mask=sample_mask, current_classes=cc)
            else:
                mask_i = self._slice_mask(mask, sample_mask=None, current_classes=None)

            # Compute classification loss
            loss_val = loss_layer(r_i * mask_i, target_i * mask_i)

            # Regularization (match original DECOLLELoss structure)
            if self.reg_l[i] > 0:
                uflat = u_i.reshape(u_i.shape[0], -1)

                # For regularization, mask should be sample-wise (broadcast across neurons)
                reg_mask = mask_i
                if isinstance(reg_mask, torch.Tensor):
                    # If class-wise mask [B',K], reduce to [B',1] for neuron-wise regs
                    if reg_mask.ndim == 2 and reg_mask.shape[1] > 1:
                        reg_mask = (reg_mask.sum(dim=1, keepdim=True) > 0).float()
                else:
                    reg_mask = 1

                reg1_loss = self.reg_l[i] * ((relu(uflat + 0.01) * reg_mask).mean())
                reg2_loss = self.reg_l[i] * 3e-3 * relu((reg_mask * (0.1 - sigmoid(uflat))).mean())
                loss_val = loss_val + reg1_loss + reg2_loss

            loss_tv.append(loss_val)

        return sum(loss_tv) if sum_ else loss_tv


class DECOLLELoss_replay(object):
    def __init__(self, loss_fn, net, reg_l=None, start_layer=0):
        """
        Only store loss functions and regularization from start_layer onward.
        """
        self.start_layer = start_layer
        self.loss_fn = loss_fn[start_layer:]
        self.nlayers = len(net) - start_layer
        self.num_losses = len([l for l in self.loss_fn if l is not None])
        self.loss_layer = [i + start_layer for i, l in enumerate(self.loss_fn) if l is not None]

        if len(self.loss_fn) != self.nlayers:
            warnings.warn("Mismatch in number of loss functions and layers. "
                          "You need to specify one loss function per layer after start_layer.")

        # Regularization for each layer after start_layer
        self.reg_l = reg_l[start_layer:] if reg_l is not None else [0 for _ in range(self.nlayers)]

    def __len__(self):
        return self.nlayers

    def __call__(self, s, r, u, target, mask=1, sum_=True, current_classes=None, start_layer=0):
        """
        Args:
            s, r, u: lists of tensors from [start_layer] onward. Each tensor has shape [batch_size, total_classes]
            target: one-hot encoded tensor of shape [batch_size, total_classes]
            current_classes: list of class indices for the current task (subset of total classes)
            start_layer: int, the layer index from which s, r, u begin (e.g., for feature replay)
        """
        loss_tv = []

        for i, loss_layer in enumerate(self.loss_fn[start_layer:]):
            
            global_layer = start_layer + i
            if loss_layer is not None:
                r_i = r[i]
                u_i = u[i]
                target_i = target

                if current_classes is not None:
                    current_classes = current_classes.to(device=target.device)
                    target_indices = target.argmax(dim=1)
                    sample_mask = torch.isin(target_indices, current_classes)

                    if sample_mask.sum() == 0:
                        continue

                    class_map = {int(c): idx for idx, c in enumerate(current_classes.tolist())}
                    sampled_r_i = r_i[sample_mask]
                    r_i = torch.gather(sampled_r_i, 1, current_classes.expand(sampled_r_i.size(0), -1))
                    target_i = target[sample_mask][:, current_classes]
                    u_i = u_i[sample_mask]
                    mask_i = mask if isinstance(mask, torch.Tensor) else 1
                else:
                    mask_i = mask

                # Classification loss
                loss_val = loss_layer(r_i * mask_i, target_i * mask_i)

                # Task-specific regularization
                if self.reg_l[global_layer] > 0:
                    uflat = u_i.reshape(u_i.shape[0], -1)
                    reg1 = self.reg_l[global_layer] * ((relu(uflat + 0.01) * mask_i).mean())
                    reg2 = self.reg_l[global_layer] * 3e-3 * relu((0.1 - sigmoid(uflat)) * mask_i).mean()
                    loss_val += reg1 + reg2

                loss_tv.append(loss_val)

        return sum(loss_tv) if sum_ else loss_tv



def get_layerwise_optimizers_fr(net, start_layer_idx, lr_list, replay_optimizer="Adamax"):
    opt_list = []
    layer_idx = 0

    for i in range(start_layer_idx + 1, len(net.LIF_layers)):
        layer = net.LIF_layers[i]
        params = []

        if hasattr(layer, "base_layer"):
            base = layer.base_layer
            if getattr(base, "weight", None) is not None and base.weight.requires_grad:
                params.append(base.weight)
            if getattr(base, "bias", None) is not None and base.bias is not None and base.bias.requires_grad:
                params.append(base.bias)
        else:
            if getattr(layer, "weight", None) is not None and layer.weight.requires_grad:
                params.append(layer.weight)
            if getattr(layer, "bias", None) is not None and layer.bias is not None and layer.bias.requires_grad:
                params.append(layer.bias)

        if not params:
            continue

        if layer_idx >= len(lr_list):
            raise ValueError(
                f"lr_list too short: need >= {layer_idx+1} lrs, got {len(lr_list)}"
            )

        lr = lr_list[layer_idx]
        if replay_optimizer == "Adamax":
            opt = torch.optim.Adamax(params, lr=lr)
        elif replay_optimizer == "SGD":
            opt = torch.optim.SGD(params, lr=lr)
        else:
            raise ValueError(f"Unknown replay_optimizer: {replay_optimizer}")

        opt_list.append(opt)
        layer_idx += 1

    return opt_list


def replay_data_extract(last_six_batches, n_buffer_class_samples):
    all_data = []
    all_targets = []
    
    # Flatten all samples from all batches
    for data_batch, target_batch in last_six_batches:
      
        all_data.extend([data for data in data_batch])         # list of [T, D]
        all_targets.extend([target for target in target_batch])  # list of [T, out_dim]
    
    total_available = len(all_data)
    n_samples = min(n_buffer_class_samples, total_available)
    
    # Sample indices uniformly
    indices = random.sample(range(total_available), n_samples)
    
    # Stack selected samples
    sample_data = torch.stack([all_data[i] for i in indices], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in indices], dim=0)


    return sample_data, sample_targets

def replay_data_extract_balanced2(last_six_batches, per_class, n_classes=None,
                                 label_from='last', shuffle=True, generator=None):
    """
    Return exactly `per_class` samples PER LABEL (balanced).
    If a class has < per_class available, oversample WITH replacement from that class.
    Assumes targets shape per sample is [T, C] (time, classes) or [C].
    """
    g = generator if generator is not None else torch.Generator()
    data_by_c   = defaultdict(list)
    target_by_c = defaultdict(list)

    # helper: label from a single sample target [T,C] or [C]
    def label_id(t):
        if t.ndim == 2:  # [T, C]
            if label_from == 'sum':
                return int(t.sum(dim=0).argmax().item())
            else:  # 'last'
                return int(t[-1].argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # bucket by label
    for data_batch, target_batch in last_six_batches:
        B = len(data_batch)
        for i in range(B):
            x = data_batch[i]          # [T, D...] or similar
            y = target_batch[i]        # [T, C] or [C]
            c = label_id(y)
            data_by_c[c].append(x)
            target_by_c[c].append(y)

    # infer class count if not provided
    if n_classes is None:
        n_classes = (max(data_by_c.keys()) + 1) if data_by_c else 0

    chosen_data, chosen_targets = [], []

    for c in range(n_classes):
        pool_x = data_by_c.get(c, [])
        pool_y = target_by_c.get(c, [])
        n = len(pool_x)

        if n == 0:
            # no samples at all — skip or synthesize; here we skip
            # (caller can check returned counts and react)
            continue

        if n >= per_class:
            # sample without replacement
            idx = torch.randperm(n, generator=g)[:per_class].tolist()
        else:
            # take all + oversample remaining WITH replacement from this class
            idx_base = list(range(n))
            need = per_class - n
            extra = torch.randint(low=0, high=n, size=(need,), generator=g).tolist()
            idx = idx_base + extra

        chosen_data.extend([pool_x[j] for j in idx])
        chosen_targets.extend([pool_y[j] for j in idx])

    # optional global shuffle
    if shuffle and chosen_data:
        order = torch.randperm(len(chosen_data), generator=g).tolist()
        chosen_data    = [chosen_data[i] for i in order]
        chosen_targets = [chosen_targets[i] for i in order]

    sample_data    = torch.stack(chosen_data, dim=0) if chosen_data else torch.empty(0)
    sample_targets = torch.stack(chosen_targets, dim=0) if chosen_targets else torch.empty(0)
    return sample_data, sample_targets
    
    
def replay_data_extract_balanced(last_six_batches, per_class, n_classes=None, label_from='last'):
    """
    Collect exactly per_class samples per label (as much as available, with fair redistribution of leftovers).
    Assumes target per sample is [T, C] one-hot/logits; uses the last time step by default.
    """
    data_by_c   = defaultdict(list)
    target_by_c = defaultdict(list)

    # Helper: get label id from a single sample target (shape [T, C] or [C])
    def label_id(t):
        if t.ndim == 2:  # [T, C]
            if label_from == 'sum':    # sum over time then argmax
                return int(t.sum(dim=0).argmax().item())
            else:                      # 'last': last time step
                return int(t[-1].argmax().item())
        elif t.ndim == 1:  # [C]
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # Bucket samples by label
    for data_batch, target_batch in last_six_batches:
        # data_batch: [B, T, D...] ; target_batch: [B, T, C] or list of [T, C]
        B = len(data_batch)
        for i in range(B):
            x  = data_batch[i]
            y  = target_batch[i]
            c  = label_id(y)
            data_by_c[c].append(x)
            target_by_c[c].append(y)

    # Infer n_classes if not given
    if n_classes is None:
        n_classes = (max(data_by_c.keys()) + 1) if data_by_c else 0

    # First pass: take up to per_class from each available class
    chosen_data, chosen_targets = [], []
    deficits, leftovers = [], 0
    for c in range(n_classes):
        pool = data_by_c.get(c, [])
        k = min(per_class, len(pool))
        if k > 0:
            idx = torch.randperm(len(pool))[:k].tolist()
            chosen_data.extend([pool[j] for j in idx])
            chosen_targets.extend([target_by_c[c][j] for j in idx])
        if k < per_class:
            deficits.append((c, per_class - k))
            leftovers += (per_class - k)

    # Redistribution: use extra from classes with surplus
    if leftovers > 0:
        # Build a list of (class, remaining_indices) for classes with surplus
        surplus = []
        for c in range(n_classes):
            pool = data_by_c.get(c, [])
            taken = min(per_class, len(pool))
            rem = len(pool) - taken
            if rem > 0:
                # indices not yet taken
                remaining_idx = torch.randperm(len(pool))[taken:].tolist()
                surplus.append((c, remaining_idx, pool))

        # Pull additional samples across any classes that still have extras
        for c, need in deficits:
            while need > 0 and surplus:
                sc, idxs, pool = surplus[0]
                if not idxs:
                    surplus.pop(0)
                    continue
                j = idxs.pop()  # take one
                chosen_data.append(pool[j])
                chosen_targets.append(target_by_c[sc][j])
                need -= 1
            if need > 0:
                # Not enough total samples to hit exact per_class*n_classes — that's fine.
                pass

    # Stack to tensors
    sample_data    = torch.stack(chosen_data, dim=0) if chosen_data else torch.empty(0)
    sample_targets = torch.stack(chosen_targets, dim=0) if chosen_targets else torch.empty(0)
    return sample_data, sample_targets


def replay_feature_extract(net, last_six_batches, n_buffer_class_samples,feature_extraction_layer_idx, feature_dim , t_sample, batch_size, device ):
    all_data = []
    all_targets = []
    
    # Flatten all samples from all batches
    for data_batch, target_batch in last_six_batches:
      
        all_data.extend([data for data in data_batch])         # list of [T, D]
        all_targets.extend([target for target in target_batch])  # list of [T, out_dim]
    
    total_available = len(all_data)
    n_samples = min(n_buffer_class_samples, total_available)
    
    # Sample indices uniformly
    indices = random.sample(range(total_available), n_samples)
    
    # Stack selected samples
    sampled_data = torch.stack([all_data[i] for i in indices], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in indices], dim=0)
    
    
    sampled_data =sampled_data.to(device)
    
    sample_features = torch.zeros(n_samples, t_sample, feature_dim)
    
    for i in range(0, n_samples, batch_size):
        j = min(i + batch_size, n_samples)
        batch = sampled_data[i:j]  # [B, T, input_dim]
    
        net.init(batch, 0)
    
        for k in range(t_sample):
            s, _, _ = net.step(batch[:, k, :])  # s[-2]: [B, feature_dim]
            sample_features[i:j, k, :] = s[feature_extraction_layer_idx]
    return sample_features, sample_targets


def replay_feature_extract_balanced(
    net,
    last_six_batches,
    n_buffer_class_samples,          # per-class count
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False                # if True, top-up rare classes by re-sampling
):
    """
    Returns:
      sample_features: [N, T, feature_dim]
      sample_targets:  [N, T, C] (or [N, C]) stacked to match features
    Where N ~= n_classes * n_buffer_class_samples (unless some classes have no data and replacement=False).
    """

    # ---- helpers ----
    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---- flatten & label ----
    all_data, all_targets, all_labels = [], [], []
    for data_batch, target_batch in last_six_batches:
        B = len(data_batch)
        for i in range(B):
            x = data_batch[i]
            y = target_batch[i]
            all_data.append(x)
            all_targets.append(y)
            all_labels.append(get_label(y))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    # infer #classes if not provided
    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---- bucket indices by class ----
    buckets = defaultdict(list)  # class -> indices
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---- choose equal per class ----
    chosen_idx = []
    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)
        k = n_buffer_class_samples
        if m == 0:
            continue  # no samples for this class
        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            # not enough; take all, optionally top up with replacement
            chosen_idx.extend(pool)
            if replacement:
                extra = k - m
                rep_sel = torch.randint(0, m, (extra,)).tolist()
                chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # randomize order to avoid class blocks
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---- stack chosen samples ----
    sampled_data   = torch.stack([all_data[i]   for i in chosen_idx], dim=0).to(device)   # [N, T, in_dim]
    sample_targets = torch.stack([all_targets[i] for i in chosen_idx], dim=0)             # [N, T, C] (or [N, C])
    N = sampled_data.shape[0]

    # ---- feature extraction ----
    sample_features = torch.zeros(N, t_sample, feature_dim, device=device, dtype=sampled_data.dtype)
    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        batch = sampled_data[i:j]  # [B, T, in_dim]
        net.init(batch, 0)
        for k in range(t_sample):
            s, _, _ = net.step(batch[:, k, :])          # s is a list; pick your layer
            feats = s[feature_extraction_layer_idx]     # [B, feature_dim]
            # (Optional) if feats dim differs, slice or adjust feature_dim accordingly
            sample_features[i:j, k, :] = feats

    return sample_features, sample_targets

def replay_rate_feature_extract_balanced(
    net,
    last_six_batches,
    n_buffer_class_samples,          # per-class count
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False                # if True, top-up rare classes by re-sampling
):
    """
    Returns:
      rate_sample_features: [N, feature_dim]   (mean spike rate over t_sample)
      sample_targets:       [N, T, C] or [N, C]
    Where N ~= n_classes * n_buffer_class_samples (unless some classes have no data and replacement=False).
    """

    # ---- helpers ----
    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---- flatten & label ----
    all_data, all_targets, all_labels = [], [], []
    for data_batch, target_batch in last_six_batches:
        B = len(data_batch)
        for i in range(B):
            x = data_batch[i]
            y = target_batch[i]
            all_data.append(x)
            all_targets.append(y)
            all_labels.append(get_label(y))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    # infer #classes if not provided
    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---- bucket indices by class ----
    buckets = defaultdict(list)  # class -> indices
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---- choose equal per class ----
    chosen_idx = []
    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)
        k = n_buffer_class_samples
        if m == 0:
            continue
        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            chosen_idx.extend(pool)
            if replacement:
                extra = k - m
                rep_sel = torch.randint(0, m, (extra,)).tolist()
                chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # randomize order to avoid class blocks
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---- stack chosen samples ----
    sampled_data   = torch.stack([all_data[i]    for i in chosen_idx], dim=0).to(device)  # [N, T, in_dim]
    sample_targets_raw = torch.stack([all_targets[i] for i in chosen_idx], dim=0)             # [N, T, C] or [N, C]
    N = sampled_data.shape[0] 
    # ---- convert targets to [N, C] one-hot ----
    labels = []
    for y in sample_targets_raw:
        if y.ndim == 2:  # [T, C]
            lbl = (y.sum(0) if label_from == "sum" else y[-1]).argmax().item()
        else:            # [C]
            lbl = y.argmax().item()
        labels.append(lbl)

    labels = torch.tensor(labels, device=device)
    sample_targets = torch.nn.functional.one_hot(labels, num_classes=n_classes).float()   # [N, C]

    # ---- rate feature extraction (sum spikes / t_sample) ----
    spike_sum = torch.zeros(N, feature_dim, device=device, dtype=sampled_data.dtype)

    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        batch = sampled_data[i:j]  # [B, T, in_dim]

        net.init(batch, 0)
        local_sum = torch.zeros(j - i, feature_dim, device=device, dtype=sampled_data.dtype)

        for k in range(t_sample):
            s, _, _ = net.step(batch[:, k, :])      # s is a list
            binary_spikes = s[feature_extraction_layer_idx]  # expected [B, feature_dim] (0/1)
            local_sum += binary_spikes

        spike_sum[i:j, :] = local_sum

    rate_sample_features = spike_sum / float(t_sample)  # [N, feature_dim]

    return rate_sample_features, sample_targets

def make_replay_dataloader(replay_samples, replay_targets, batch_size, shuffle=True):
    """
    Args:
        replay_sample: list of tensors of shape [N_i, T, D]
        replay_targets: list of tensors of shape [N_i, T, out_dim]
        batch_size: int
        shuffle: bool

    Returns:
        dataloader yielding (data, targets) of shape [B, T, D] and [B, T, out_dim]
    """
    # Concatenate all replay samples and targets along the sample dimension
    data_tensor = torch.cat(replay_samples, dim=0)     # [N_total, T, D]
    target_tensor = torch.cat(replay_targets, dim=0)  # [N_total, T, out_dim]

    dataset = TensorDataset(data_tensor, target_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return dataloader


def get_task_subset(dataset, allowed_classes):
	targets = np.array(dataset.targets)
	idx = np.isin(targets, allowed_classes)
	indices = np.where(idx)[0]
	return Subset(dataset, indices)

class PrototypeAugDataset(Dataset):
    """
    Each item returns:
      x: [D]  (noisy prototype feature)
      y: [C]  (one-hot label)
    """
    def __init__(
        self,
        prototypes,          # list of tensors [D]
        prototype_labels,    # list of tensors [C]
        noise_std=0.05,
        clamp=(0.0, 1.0),    # set None to disable
    ):
        assert isinstance(prototypes, (list, tuple))
        assert isinstance(prototype_labels, (list, tuple))
        assert len(prototypes) == len(prototype_labels)
        assert len(prototypes) > 0

        self.prototypes = prototypes
        self.labels = prototype_labels
        self.noise_std = float(noise_std)
        self.clamp = clamp

    def __len__(self):
        return len(self.prototypes)

    def __getitem__(self, idx):
        mu = self.prototypes[idx]   # [D]
        y  = self.labels[idx]       # [C]

        eps = torch.randn_like(mu)
        x = mu + self.noise_std * eps

        if self.clamp is not None:
            lo, hi = self.clamp
            x = x.clamp(lo, hi)

        return x, y
def compute_rate_prototypes_v1(
    net,
    train_dataloader,
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    device,
    n_classes,
):
    """
    Only computes/returns prototypes for classes that appear in train_dataloader.

    Assumes:
      - data_batch: [B, in_dim]
      - target_batch: [B] class indices OR [B, n_classes] one-hot
      - s[layer_idx]: [B, feature_dim] binary spikes

    Returns:
      prototypes:        [K, feature_dim]
      prototype_labels:  [K, n_classes]  (one-hot in global label space)
      present_classes:   [K]             (global class ids)
      counts:            [K]
    """

    # Maps global class id -> row index in proto_sum
    class_to_row = {}
    proto_sum = []   # list of tensors [feature_dim]
    count_list = []  # list of ints

    net.eval()
    with torch.no_grad():
        for data_batch, target_batch in train_dataloader:
            B = data_batch.shape[0]

            # ----------- flatten input to [B, in_dim] -----------
            data_batch = data_batch.view(B, -1)
            data_batch = spikegen.rate(data_batch, num_steps=t_sample)
            data_batch = data_batch.permute(1, 0, 2).to(device)
            data_batch = data_batch.to(device)
            
            

            # ---- labels (global ids) ----
            if torch.is_tensor(target_batch):
                if target_batch.ndim == 1:         # [B]
                    labels = target_batch.to(device=device, dtype=torch.long)
                elif target_batch.ndim == 2:       # [B, C]
                    labels = target_batch.argmax(dim=1).to(device=device, dtype=torch.long)
                else:
                    raise ValueError(f"Unexpected target shape: {tuple(target_batch.shape)}")
            else:
                labels = torch.tensor(target_batch, device=device, dtype=torch.long)

            # ---- rate features for batch ----
            net.init(data_batch, 0)
            spike_sum = torch.zeros(B, feature_dim, device=device, dtype=torch.float32)
            for k in range(t_sample):
                s, _, _ = net.step(data_batch[:, k, :])
                spike_sum += s[feature_extraction_layer_idx].to(torch.float32)
            rate_feats = spike_sum / float(t_sample)  # [B, feature_dim]

            # ---- accumulate only for present classes ----
            for c in labels.unique().tolist():
                c = int(c)
                if not (0 <= c < n_classes):
                    continue

                mask = (labels == c)
                if not mask.any():
                    continue

                if c not in class_to_row:
                    class_to_row[c] = len(proto_sum)
                    proto_sum.append(torch.zeros(feature_dim, device=device, dtype=torch.float32))
                    count_list.append(0)

                r = class_to_row[c]
                proto_sum[r] += rate_feats[mask].sum(dim=0)
                count_list[r] += int(mask.sum().item())

    if len(proto_sum) == 0:
        # no valid classes found
        return (torch.empty(0, feature_dim, device=device),
                torch.empty(0, n_classes, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device))

    present_classes = torch.tensor(list(class_to_row.keys()), device=device, dtype=torch.long)
    counts = torch.tensor(count_list, device=device, dtype=torch.long)

    proto_sum = torch.stack(proto_sum, dim=0)  # [K, feature_dim]
    prototypes = proto_sum / counts.unsqueeze(1).to(torch.float32)  # [K, feature_dim]

    prototype_labels = F.one_hot(present_classes, num_classes=n_classes).to(torch.float32)  # [K, n_classes]

    return prototypes, prototype_labels, present_classes

def compute_rate_prototypes(
    net,
    train_dataloader,
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    burnin,
    device,
    n_classes,
):
    class_to_row = {}
    proto_sum = []
    count_list = []

    net.eval()

    # match training dtype
    if hasattr(net.LIF_layers[0], "base_layer"):
        dtype = net.LIF_layers[0].base_layer.weight.dtype
    else:
        dtype = net.LIF_layers[0].weight.dtype

    with torch.no_grad():
        for data_batch, target_batch in train_dataloader:
            B = data_batch.shape[0]

            # [B, ...] -> [B, D]
            data_batch = data_batch.view(B, -1)

            # [B,D] -> [T,B,D] -> [B,T,D]
            spk = spikegen.rate(data_batch, num_steps=t_sample)
            spk = spk.permute(1, 0, 2).contiguous().type(dtype).to(device)

            # labels [B]
            if torch.is_tensor(target_batch):
                if target_batch.ndim == 1:
                    labels = target_batch.to(device=device, dtype=torch.long)
                elif target_batch.ndim == 2:
                    labels = target_batch.argmax(dim=1).to(device=device, dtype=torch.long)
                else:
                    raise ValueError(f"Unexpected target shape: {tuple(target_batch.shape)}")
            else:
                labels = torch.tensor(target_batch, device=device, dtype=torch.long)

            # init + accumulate spikes AFTER burnin
            net.init(spk, burnin)

            denom = float(max(t_sample - burnin, 1))
            spike_sum = torch.zeros(B, feature_dim, device=device, dtype=torch.float32)

            for k in range(burnin, t_sample):
                s, _, _ = net.step(spk[:, k, :])
                spike_sum += s[feature_extraction_layer_idx].to(torch.float32)

            rate_feats = spike_sum / denom  # [B, feature_dim]

            # accumulate per present class
            for c in labels.unique().tolist():
                c = int(c)
                if not (0 <= c < n_classes):
                    continue

                mask = (labels == c)
                if not mask.any():
                    continue

                if c not in class_to_row:
                    class_to_row[c] = len(proto_sum)
                    proto_sum.append(torch.zeros(feature_dim, device=device, dtype=torch.float32))
                    count_list.append(0)

                r = class_to_row[c]
                proto_sum[r] += rate_feats[mask].sum(dim=0)
                count_list[r] += int(mask.sum().item())

    if len(proto_sum) == 0:
        return (
            torch.empty(0, feature_dim, device=device),
            torch.empty(0, n_classes, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    present_classes = torch.tensor(list(class_to_row.keys()), device=device, dtype=torch.long)
    counts = torch.tensor(count_list, device=device, dtype=torch.long)

    proto_sum = torch.stack(proto_sum, dim=0)
    prototypes = proto_sum / counts.unsqueeze(1).to(torch.float32)
    prototype_labels = F.one_hot(present_classes, num_classes=n_classes).to(torch.float32)

    return prototypes, prototype_labels, present_classes

def compute_rate_prototypes_fraction(
    net,
    train_dataloader,
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    burnin,
    device,
    n_classes,
    sample_fraction=1.0,
):
    """
    Compute class prototypes from hidden-layer firing-rate features.

    Args:
        sample_fraction: float in (0, 1]. For each class, only this fraction
            of available samples is used to estimate the prototype.
            sample_fraction=1.0 uses all samples.

    Returns:
        prototypes:        [n_present_classes, feature_dim]
        prototype_labels:  [n_present_classes, n_classes] one-hot
        present_classes:   [n_present_classes]
    """
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")

    class_to_row = {}
    proto_sum = []
    count_list = []

    net.eval()

    # match training dtype
    if hasattr(net.LIF_layers[0], "base_layer"):
        dtype = net.LIF_layers[0].base_layer.weight.dtype
    else:
        dtype = net.LIF_layers[0].weight.dtype

    with torch.no_grad():
        for data_batch, target_batch in train_dataloader:
            B = data_batch.shape[0]

            # [B, ...] -> [B, D]
            data_batch = data_batch.view(B, -1)

            # [B,D] -> [T,B,D] -> [B,T,D]
            spk = spikegen.rate(data_batch, num_steps=t_sample)
            spk = spk.permute(1, 0, 2).contiguous().type(dtype).to(device)

            # labels [B]
            if torch.is_tensor(target_batch):
                if target_batch.ndim == 1:
                    labels = target_batch.to(device=device, dtype=torch.long)
                elif target_batch.ndim == 2:
                    labels = target_batch.argmax(dim=1).to(device=device, dtype=torch.long)
                else:
                    raise ValueError(f"Unexpected target shape: {tuple(target_batch.shape)}")
            else:
                labels = torch.tensor(target_batch, device=device, dtype=torch.long)

            # init + accumulate spikes AFTER burnin
            net.init(spk, burnin)

            denom = float(max(t_sample - burnin, 1))
            spike_sum = torch.zeros(B, feature_dim, device=device, dtype=torch.float32)

            for k in range(burnin, t_sample):
                s, _, _ = net.step(spk[:, k, :])
                spike_sum += s[feature_extraction_layer_idx].to(torch.float32)

            rate_feats = spike_sum / denom  # [B, feature_dim]

            # accumulate per present class, using only a subset of samples
            for c in labels.unique().tolist():
                c = int(c)
                if not (0 <= c < n_classes):
                    continue

                class_idx = torch.where(labels == c)[0]
                n_c = class_idx.numel()

                if n_c == 0:
                    continue

                # choose subset of samples for this class
                if sample_fraction < 1.0:
                    n_keep = max(1, int(torch.ceil(torch.tensor(n_c * sample_fraction)).item()))
                    perm = torch.randperm(n_c, device=class_idx.device)
                    class_idx = class_idx[perm[:n_keep]]

                if c not in class_to_row:
                    class_to_row[c] = len(proto_sum)
                    proto_sum.append(torch.zeros(feature_dim, device=device, dtype=torch.float32))
                    count_list.append(0)

                r = class_to_row[c]
                proto_sum[r] += rate_feats[class_idx].sum(dim=0)
                count_list[r] += int(class_idx.numel())

    if len(proto_sum) == 0:
        return (
            torch.empty(0, feature_dim, device=device),
            torch.empty(0, n_classes, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    # keep class order aligned with class_to_row insertion order
    present_classes = torch.tensor(list(class_to_row.keys()), device=device, dtype=torch.long)
    counts = torch.tensor(count_list, device=device, dtype=torch.long)

    proto_sum = torch.stack(proto_sum, dim=0)
    prototypes = proto_sum / counts.unsqueeze(1).to(torch.float32)
    prototype_labels = F.one_hot(present_classes, num_classes=n_classes).to(torch.float32)

    return prototypes, prototype_labels, present_classes

def compute_rate_prototypes_n_per_class(
    net,
    train_dataloader,
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    burnin,
    device,
    n_classes,
    n_sample_per_class,
):
    """
    Compute class prototypes from hidden-layer firing-rate features using
    exactly n_sample_per_class samples per class when available.

    Args:
        n_sample_per_class: int >= 1
            Number of samples per class used to estimate the prototype.
            If a class has fewer than this many samples in the dataloader,
            all available samples for that class are used.

    Returns:
        prototypes:        [n_present_classes, feature_dim]
        prototype_labels:  [n_present_classes, n_classes] one-hot
        present_classes:   [n_present_classes]
    """
    if n_sample_per_class <= 0:
        raise ValueError(
            f"n_sample_per_class must be >= 1, got {n_sample_per_class}"
        )

    class_to_row = {}
    proto_sum = []
    count_list = []

    net.eval()

    # match training dtype
    if hasattr(net.LIF_layers[0], "base_layer"):
        dtype = net.LIF_layers[0].base_layer.weight.dtype
    else:
        dtype = net.LIF_layers[0].weight.dtype

    with torch.no_grad():
        for data_batch, target_batch in train_dataloader:
            B = data_batch.shape[0]

            # [B, ...] -> [B, D]
            data_batch = data_batch.view(B, -1)

            # [B,D] -> [T,B,D] -> [B,T,D]
            spk = spikegen.rate(data_batch, num_steps=t_sample)
            spk = spk.permute(1, 0, 2).contiguous().type(dtype).to(device)

            # labels [B]
            if torch.is_tensor(target_batch):
                if target_batch.ndim == 1:
                    labels = target_batch.to(device=device, dtype=torch.long)
                elif target_batch.ndim == 2:
                    labels = target_batch.argmax(dim=1).to(device=device, dtype=torch.long)
                else:
                    raise ValueError(f"Unexpected target shape: {tuple(target_batch.shape)}")
            else:
                labels = torch.tensor(target_batch, device=device, dtype=torch.long)

            # init + accumulate spikes AFTER burnin
            net.init(spk, burnin)

            denom = float(max(t_sample - burnin, 1))
            spike_sum = torch.zeros(B, feature_dim, device=device, dtype=torch.float32)

            for k in range(burnin, t_sample):
                s, _, _ = net.step(spk[:, k, :])
                spike_sum += s[feature_extraction_layer_idx].to(torch.float32)

            rate_feats = spike_sum / denom  # [B, feature_dim]

            # accumulate per present class using up to n_sample_per_class samples
            for c in labels.unique().tolist():
                c = int(c)
                if not (0 <= c < n_classes):
                    continue

                class_idx = torch.where(labels == c)[0]
                n_c = class_idx.numel()

                if n_c == 0:
                    continue

                # choose up to n_sample_per_class samples for this class
                n_keep = min(n_sample_per_class, n_c)
                perm = torch.randperm(n_c, device=class_idx.device)
                class_idx = class_idx[perm[:n_keep]]

                if c not in class_to_row:
                    class_to_row[c] = len(proto_sum)
                    proto_sum.append(torch.zeros(feature_dim, device=device, dtype=torch.float32))
                    count_list.append(0)

                r = class_to_row[c]
                proto_sum[r] += rate_feats[class_idx].sum(dim=0)
                count_list[r] += int(class_idx.numel())

    if len(proto_sum) == 0:
        return (
            torch.empty(0, feature_dim, device=device),
            torch.empty(0, n_classes, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    present_classes = torch.tensor(
        list(class_to_row.keys()), device=device, dtype=torch.long
    )
    counts = torch.tensor(count_list, device=device, dtype=torch.long)

    proto_sum = torch.stack(proto_sum, dim=0)
    prototypes = proto_sum / counts.unsqueeze(1).to(torch.float32)
    prototype_labels = F.one_hot(present_classes, num_classes=n_classes).to(torch.float32)

    return prototypes, prototype_labels, present_classes

def make_prototype_replay_dataloader(
    prototypes,             # list of [D]
    prototype_labels,       # list of [C]
    batch_size,
    steps_per_epoch,        # how many batches per "epoch"
    noise_std,
    clamp=(0.0, 1.0),
    num_workers=0,
    drop_last=True,
    pin_memory=True,
):
    """
    Total samples drawn per epoch = steps_per_epoch * batch_size
    Returns batches:
      x: [B, D]
      y: [B, C]
    """

    ds = PrototypeAugDataset(
        prototypes=prototypes,
        prototype_labels=prototype_labels,
        noise_std=noise_std,
        clamp=clamp,
    )

    # If your stored tensors are already on GPU, pin_memory must be False.
    first_dev = prototypes[0].device if torch.is_tensor(prototypes[0]) else None
    if first_dev is not None and first_dev.type == "cuda":
        pin_memory = False

    num_samples = int(steps_per_epoch * batch_size)

    sampler = RandomSampler(
        ds,
        replacement=True,
        num_samples=num_samples
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )
def get_task_subset_cifar(dataset, allowed_classes):
    # Accessing the targets correctly from the TensorDataset
    inputs, targets = dataset.tensors  # Get the inputs and targets (labels)
    
    # Convert targets to numpy array for class filtering
    targets = targets.numpy()
    
    # Filter the indices where targets belong to allowed_classes
    idx = np.isin(targets, allowed_classes)
    indices = np.where(idx)[0]
    
    # Return the subset using the indices of the allowed classes
    return Subset(dataset, indices)


class PrototypeDataset(Dataset):
    """
    Returns:
      x: [D]
      y: [C]
    No augmentation / noise.
    """
    def __init__(self, prototypes, prototype_labels, clamp=(0.0, 1.0)):
        assert len(prototypes) == len(prototype_labels), "prototypes and labels must have same length"
        self.prototypes = prototypes
        self.labels = prototype_labels
        self.clamp = clamp

    def __len__(self):
        return len(self.prototypes)

    def __getitem__(self, idx):
        x = self.prototypes[idx]
        y = self.labels[idx]

        # Ensure tensors (but don't move devices)
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if not torch.is_tensor(y):
            y = torch.as_tensor(y)

        # Optional clamp
        if self.clamp is not None:
            lo, hi = self.clamp
            x = x.clamp(lo, hi)

        return x, y


def make_prototype_replay_dataloader_noaug(
    prototypes,             # list of [D]
    prototype_labels,       # list of [C]
    batch_size,
    steps_per_epoch,        # how many batches per "epoch"
    clamp=(0.0, 1.0),
    num_workers=0,
    drop_last=True,
    pin_memory=True,
):
    """
    Total samples drawn per epoch = steps_per_epoch * batch_size
    Returns batches:
      x: [B, D]
      y: [B, C]
    """
    ds = PrototypeDataset(
        prototypes=prototypes,
        prototype_labels=prototype_labels,
        clamp=clamp,
    )

    # If your stored tensors are already on GPU, pin_memory must be False.
    first_dev = prototypes[0].device if torch.is_tensor(prototypes[0]) else None
    if first_dev is not None and first_dev.type == "cuda":
        pin_memory = False

    num_samples = int(steps_per_epoch * batch_size)

    sampler = RandomSampler(
        ds,
        replacement=True,
        num_samples=num_samples
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,         # sampler already controls sampling
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )

    return sample_features, sample_targets

def replay_feature_extract_from_dataloader_balanced(
    net,
    train_loader,
    n_buffer_class_samples,          # per-class count
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False,
    burnin=0
):
    """
    Iterates over the full dataloader, randomly samples balanced examples per class,
    converts them to spike trains, extracts features, and returns:

      sample_features: [N, T-burnin, feature_dim]
      sample_targets:  [N, T, C]
    """

    # infer dtype from model
    try:
        dtype = next(net.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---------------- collect raw samples ----------------
    all_data, all_targets, all_labels = [], [], []

    for data_batch, target_batch in train_loader:
        B = data_batch.shape[0]

        for i in range(B):
            x = data_batch[i].cpu()
            y = target_batch[i].cpu()
            all_data.append(x)
            all_targets.append(y)
            all_labels.append(get_label(y))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---------------- bucket by class ----------------
    buckets = defaultdict(list)
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---------------- balanced sampling ----------------
    chosen_idx = []
    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)
        k = n_buffer_class_samples

        if m == 0:
            continue

        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            chosen_idx.extend(pool)
            if replacement:
                extra = k - m
                rep_sel = torch.randint(0, m, (extra,)).tolist()
                chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # shuffle final order
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---------------- stack chosen raw samples ----------------
    sampled_data = torch.stack([all_data[i] for i in chosen_idx], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in chosen_idx], dim=0)
    N = sampled_data.shape[0]

    T_eff = t_sample - burnin
    sample_features = torch.zeros(
        N, T_eff, feature_dim,
        device=device,
        dtype=dtype
    )

    processed_targets = []

    net.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            Bcur = j - i

            batch_data = sampled_data[i:j]
            batch_targets = sample_targets[i:j]

            # -------- flatten input to [B, in_dim] --------
            batch_data = batch_data.view(Bcur, -1)

            # -------- make spike train: [T, B, in_dim] -> [B, T, in_dim] --------
            batch_data = spikegen.rate(batch_data, num_steps=t_sample)
            batch_data = batch_data.permute(1, 0, 2).to(device=device, dtype=dtype)

            # -------- ensure targets are [B, T, C] --------
            batch_targets = batch_targets.to(device=device, dtype=dtype)
            if batch_targets.ndim == 2:
                batch_targets = batch_targets.unsqueeze(1).expand(
                    Bcur, batch_data.shape[1], batch_targets.shape[1]
                )

            processed_targets.append(batch_targets.detach().cpu())

            # -------- init states --------
            net.init(batch_data, burnin)

            # -------- time loop --------
            for k in range(burnin, t_sample):
                s, _, _ = net.step(batch_data[:, k, :])
                feats = s[feature_extraction_layer_idx]
                sample_features[i:j, k - burnin, :] = feats

    sample_targets = torch.cat(processed_targets, dim=0)

    return sample_features, sample_targets


def replay_feature_extract_from_dataloader_fraction_balanced(
    net,
    train_loader,
    sample_fraction,                 # fraction per class, e.g. 0.1
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False,
    burnin=0,
    keep_at_least_one=True,
):
    """
    Iterates over the full dataloader, samples a fraction of examples per class,
    converts them to spike trains, extracts features, and returns:

      sample_features: [N, T-burnin, feature_dim]
      sample_targets:  [N, T, C]

    For each class c:
      k_c = round(num_samples_in_class_c * sample_fraction)

    If keep_at_least_one=True and sample_fraction > 0, then classes with at least
    one example will contribute at least one sample.
    """

    if not (0.0 <= sample_fraction):
        raise ValueError(f"sample_fraction must be >= 0, got {sample_fraction}")

    # infer dtype from model
    try:
        dtype = next(net.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---------------- collect raw samples ----------------
    all_data, all_targets, all_labels = [], [], []

    for data_batch, target_batch in train_loader:
        B = data_batch.shape[0]

        for i in range(B):
            x = data_batch[i].cpu()
            y = target_batch[i].cpu()
            all_data.append(x)
            all_targets.append(y)
            all_labels.append(get_label(y))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---------------- bucket by class ----------------
    buckets = defaultdict(list)
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---------------- fraction-based balanced sampling ----------------
    chosen_idx = []

    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)

        if m == 0:
            continue

        # Choose how many to keep from this class
        # You can swap round(...) with math.floor(...) or math.ceil(...) if preferred.
        k = int(round(m * sample_fraction))

        if keep_at_least_one and sample_fraction > 0 and k == 0:
            k = 1

        # avoid oversampling unless replacement=True
        if not replacement:
            k = min(k, m)

        if k == 0:
            continue

        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            # only possible when replacement=True and k > m
            chosen_idx.extend(pool)
            extra = k - m
            rep_sel = torch.randint(0, m, (extra,)).tolist()
            chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # shuffle final order
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---------------- stack chosen raw samples ----------------
    sampled_data = torch.stack([all_data[i] for i in chosen_idx], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in chosen_idx], dim=0)
    N = sampled_data.shape[0]

    T_eff = t_sample - burnin
    sample_features = torch.zeros(
        N, T_eff, feature_dim,
        device=device,
        dtype=dtype
    )

    processed_targets = []

    net.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            Bcur = j - i

            batch_data = sampled_data[i:j]
            batch_targets = sample_targets[i:j]

            # -------- flatten input to [B, in_dim] --------
            batch_data = batch_data.view(Bcur, -1)

            # -------- make spike train: [T, B, in_dim] -> [B, T, in_dim] --------
            batch_data = spikegen.rate(batch_data, num_steps=t_sample)
            batch_data = batch_data.permute(1, 0, 2).to(device=device, dtype=dtype)

            # -------- ensure targets are [B, T, C] --------
            batch_targets = batch_targets.to(device=device, dtype=dtype)
            if batch_targets.ndim == 2:
                batch_targets = batch_targets.unsqueeze(1).expand(
                    Bcur, batch_data.shape[1], batch_targets.shape[1]
                )

            processed_targets.append(batch_targets.detach().cpu())

            # -------- init states --------
            net.init(batch_data, burnin)

            # -------- time loop --------
            for k in range(burnin, t_sample):
                s, _, _ = net.step(batch_data[:, k, :])
                feats = s[feature_extraction_layer_idx]
                sample_features[i:j, k - burnin, :] = feats

    sample_targets = torch.cat(processed_targets, dim=0)

    return sample_features, sample_targets


def replay_feature_extract_from_dataloader_fraction_balanced_rate(
    net,
    train_loader,
    sample_fraction,                 # fraction per class, e.g. 0.1
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False,
    burnin=0,
    keep_at_least_one=True,
):
    """
    Iterates over the full dataloader, samples a fraction of examples per class,
    converts them to spike trains, extracts features, and returns:

      sample_features: [N, feature_dim]
      sample_targets:  [N, T, C]   if original targets are time-varying
                       or expanded to [N, T, C] if original targets are [N, C]

    For each selected sample, sample_features stores the fraction of timesteps
    each neuron is active over timesteps burnin ... t_sample-1.
    """

    if not (0.0 <= sample_fraction):
        raise ValueError(f"sample_fraction must be >= 0, got {sample_fraction}")

    try:
        dtype = next(net.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---------------- collect raw samples ----------------
    all_data, all_targets, all_labels = [], [], []

    for data_batch, target_batch in train_loader:
        B = data_batch.shape[0]
        for i in range(B):
            all_data.append(data_batch[i].cpu())
            all_targets.append(target_batch[i].cpu())
            all_labels.append(get_label(target_batch[i].cpu()))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---------------- bucket by class ----------------
    buckets = defaultdict(list)
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---------------- fraction-based balanced sampling ----------------
    chosen_idx = []

    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)

        if m == 0:
            continue

        k = int(round(m * sample_fraction))

        if keep_at_least_one and sample_fraction > 0 and k == 0:
            k = 1

        if not replacement:
            k = min(k, m)

        if k == 0:
            continue

        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            chosen_idx.extend(pool)
            extra = k - m
            rep_sel = torch.randint(0, m, (extra,)).tolist()
            chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # shuffle final order
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---------------- stack chosen raw samples ----------------
    sampled_data = torch.stack([all_data[i] for i in chosen_idx], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in chosen_idx], dim=0)
    N = sampled_data.shape[0]

    T_eff = t_sample - burnin
    if T_eff <= 0:
        raise ValueError(f"t_sample - burnin must be > 0, got t_sample={t_sample}, burnin={burnin}")

    # now one feature vector per sample
    sample_features = torch.zeros(
        N, feature_dim,
        device=device,
        dtype=dtype
    )

    processed_targets = []

    net.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            Bcur = j - i

            batch_data = sampled_data[i:j]
            batch_targets = sample_targets[i:j]

            # -------- flatten input to [B, in_dim] --------
            batch_data = batch_data.view(Bcur, -1)

            # -------- make spike train: [T, B, in_dim] -> [B, T, in_dim] --------
            batch_data = spikegen.rate(batch_data, num_steps=t_sample)
            batch_data = batch_data.permute(1, 0, 2).to(device=device, dtype=dtype)

            # -------- ensure targets are [B, T, C] --------
            batch_targets = batch_targets.to(device=device, dtype=dtype)
            if batch_targets.ndim == 2:
                batch_targets = batch_targets.unsqueeze(1).expand(
                    Bcur, batch_data.shape[1], batch_targets.shape[1]
                )

            processed_targets.append(batch_targets.detach().cpu())

            # accumulator for spike counts across time
            feat_sum = torch.zeros(Bcur, feature_dim, device=device, dtype=dtype)

            # -------- init states --------
            net.init(batch_data, burnin)

            # -------- time loop --------
            for k in range(burnin, t_sample):
                s, _, _ = net.step(batch_data[:, k, :])
                feats = s[feature_extraction_layer_idx]   # [Bcur, feature_dim]
                feat_sum += feats

            # convert counts to fraction of active timesteps
            sample_features[i:j, :] = feat_sum / T_eff

    sample_targets = torch.cat(processed_targets, dim=0)

    return sample_features, sample_targets

def replay_feature_extract_from_dataloader_n_per_class_balanced_rate(
    net,
    train_loader,
    n_buffer_samples_per_class,      # exact number to keep per class
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    batch_size,
    device,
    n_classes=None,
    label_from="last",               # "last" or "sum"
    replacement=False,
    burnin=0,
):
    """
    Iterates over the full dataloader, samples exactly n_buffer_samples_per_class
    examples per class (or fewer if replacement=False and the class has less data),
    converts them to spike trains, extracts rate features, and returns:

      sample_features: [N, feature_dim]
      sample_targets:  [N, T, C]   if original targets are time-varying
                       or expanded to [N, T, C] if original targets are [N, C]

    For each selected sample, sample_features stores the fraction of timesteps
    each neuron is active over timesteps burnin ... t_sample-1.
    """

    if n_buffer_samples_per_class < 0:
        raise ValueError(
            f"n_buffer_samples_per_class must be >= 0, got {n_buffer_samples_per_class}"
        )

    try:
        dtype = next(net.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    def get_label(t):
        # t: [T, C] or [C]
        if t.ndim == 2:
            return int((t.sum(0) if label_from == "sum" else t[-1]).argmax().item())
        elif t.ndim == 1:
            return int(t.argmax().item())
        else:
            raise ValueError(f"Unexpected target shape: {tuple(t.shape)}")

    # ---------------- collect raw samples ----------------
    all_data, all_targets, all_labels = [], [], []

    for data_batch, target_batch in train_loader:
        B = data_batch.shape[0]
        for i in range(B):
            all_data.append(data_batch[i].cpu())
            all_targets.append(target_batch[i].cpu())
            all_labels.append(get_label(target_batch[i].cpu()))

    if len(all_data) == 0:
        return torch.empty(0), torch.empty(0)

    if n_classes is None:
        n_classes = max(all_labels) + 1

    # ---------------- bucket by class ----------------
    buckets = defaultdict(list)
    for idx, c in enumerate(all_labels):
        if 0 <= c < n_classes:
            buckets[c].append(idx)

    # ---------------- exact-count balanced sampling ----------------
    chosen_idx = []

    for c in range(n_classes):
        pool = buckets.get(c, [])
        m = len(pool)
        k = n_buffer_samples_per_class

        if m == 0 or k == 0:
            continue

        if m >= k:
            sel = torch.randperm(m)[:k].tolist()
            chosen_idx.extend([pool[j] for j in sel])
        else:
            # take all available samples
            chosen_idx.extend(pool)

            # optionally top up with replacement
            if replacement:
                extra = k - m
                rep_sel = torch.randint(0, m, (extra,)).tolist()
                chosen_idx.extend([pool[j] for j in rep_sel])

    if len(chosen_idx) == 0:
        return torch.empty(0), torch.empty(0)

    # shuffle final order
    perm = torch.randperm(len(chosen_idx)).tolist()
    chosen_idx = [chosen_idx[p] for p in perm]

    # ---------------- stack chosen raw samples ----------------
    sampled_data = torch.stack([all_data[i] for i in chosen_idx], dim=0)
    sample_targets = torch.stack([all_targets[i] for i in chosen_idx], dim=0)
    N = sampled_data.shape[0]

    T_eff = t_sample - burnin
    if T_eff <= 0:
        raise ValueError(
            f"t_sample - burnin must be > 0, got t_sample={t_sample}, burnin={burnin}"
        )

    # one feature vector per sample
    sample_features = torch.zeros(
        N,
        feature_dim,
        device=device,
        dtype=dtype
    )

    processed_targets = []

    net.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            Bcur = j - i

            batch_data = sampled_data[i:j]
            batch_targets = sample_targets[i:j]

            # -------- flatten input to [B, in_dim] --------
            batch_data = batch_data.view(Bcur, -1)

            # -------- make spike train: [T, B, in_dim] -> [B, T, in_dim] --------
            batch_data = spikegen.rate(batch_data, num_steps=t_sample)
            batch_data = batch_data.permute(1, 0, 2).to(device=device, dtype=dtype)

            # -------- ensure targets are [B, T, C] --------
            batch_targets = batch_targets.to(device=device, dtype=dtype)
            if batch_targets.ndim == 2:
                batch_targets = batch_targets.unsqueeze(1).expand(
                    Bcur, batch_data.shape[1], batch_targets.shape[1]
                )

            processed_targets.append(batch_targets.detach().cpu())

            # accumulator for spike counts across time
            feat_sum = torch.zeros(Bcur, feature_dim, device=device, dtype=dtype)

            # -------- init states --------
            net.init(batch_data, burnin)

            # -------- time loop --------
            for k in range(burnin, t_sample):
                s, _, _ = net.step(batch_data[:, k, :])
                feats = s[feature_extraction_layer_idx]   # [Bcur, feature_dim]
                feat_sum += feats

            # convert counts to fraction of active timesteps
            sample_features[i:j, :] = feat_sum / T_eff

    sample_targets = torch.cat(processed_targets, dim=0)

    return sample_features, sample_targets
    
    
def compute_rate_prototypes_n_per_class_global(
    net,
    train_dataloader,
    feature_extraction_layer_idx,
    feature_dim,
    t_sample,
    burnin,
    device,
    n_classes,
    n_sample_per_class,
    replacement=False,
):
    """
    Compute class prototypes from hidden-layer firing-rate features using
    exactly n_sample_per_class TOTAL samples per class across the full dataloader
    (when available).

    Args:
        n_sample_per_class: int >= 1
            Number of samples per class used to estimate each prototype.
        replacement: bool
            If True and a class has fewer than n_sample_per_class samples,
            sample with replacement to reach the exact count.
            If False, use all available samples for that class.

    Returns:
        prototypes:        [n_present_classes, feature_dim]
        prototype_labels:  [n_present_classes, n_classes] one-hot
        present_classes:   [n_present_classes]
    """
    if n_sample_per_class <= 0:
        raise ValueError(
            f"n_sample_per_class must be >= 1, got {n_sample_per_class}"
        )

    net.eval()

    # match training dtype
    if hasattr(net.LIF_layers[0], "base_layer"):
        dtype = net.LIF_layers[0].base_layer.weight.dtype
    else:
        dtype = net.LIF_layers[0].weight.dtype

    # -------- collect all raw samples grouped by class --------
    data_by_class = defaultdict(list)

    for data_batch, target_batch in train_dataloader:
        B = data_batch.shape[0]

        # flatten data to [B, D]
        data_batch = data_batch.view(B, -1).cpu()

        # labels [B]
        if torch.is_tensor(target_batch):
            if target_batch.ndim == 1:
                labels = target_batch.to(dtype=torch.long).cpu()
            elif target_batch.ndim == 2:
                labels = target_batch.argmax(dim=1).to(dtype=torch.long).cpu()
            else:
                raise ValueError(f"Unexpected target shape: {tuple(target_batch.shape)}")
        else:
            labels = torch.tensor(target_batch, dtype=torch.long)

        for i in range(B):
            c = int(labels[i].item())
            if 0 <= c < n_classes:
                data_by_class[c].append(data_batch[i].clone())

    # -------- choose exactly n_sample_per_class per class globally --------
    selected_data = []
    present_classes_list = []

    for c in range(n_classes):
        pool = data_by_class.get(c, [])
        m = len(pool)

        if m == 0:
            continue

        if m >= n_sample_per_class:
            idx = torch.randperm(m)[:n_sample_per_class].tolist()
            chosen = [pool[j] for j in idx]
        else:
            if replacement:
                extra_idx = torch.randint(0, m, (n_sample_per_class - m,)).tolist()
                chosen = list(pool) + [pool[j] for j in extra_idx]
            else:
                chosen = list(pool)

        if len(chosen) == 0:
            continue

        selected_data.append(torch.stack(chosen, dim=0))  # [Nc, D]
        present_classes_list.append(c)

    if len(selected_data) == 0:
        return (
            torch.empty(0, feature_dim, device=device),
            torch.empty(0, n_classes, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    # -------- compute prototypes from selected samples --------
    prototypes = []
    present_classes = torch.tensor(present_classes_list, device=device, dtype=torch.long)

    with torch.no_grad():
        for class_block in selected_data:
            # class_block: [Nc, D]
            Bc = class_block.shape[0]

            spk = spikegen.rate(class_block, num_steps=t_sample)
            spk = spk.permute(1, 0, 2).contiguous().type(dtype).to(device)  # [Bc, T, D]

            net.init(spk, burnin)

            denom = float(max(t_sample - burnin, 1))
            spike_sum = torch.zeros(Bc, feature_dim, device=device, dtype=torch.float32)

            for k in range(burnin, t_sample):
                s, _, _ = net.step(spk[:, k, :])
                spike_sum += s[feature_extraction_layer_idx].to(torch.float32)

            rate_feats = spike_sum / denom  # [Bc, feature_dim]
            proto = rate_feats.mean(dim=0)  # [feature_dim]
            prototypes.append(proto)

    prototypes = torch.stack(prototypes, dim=0)  # [K, feature_dim]
    prototype_labels = F.one_hot(present_classes, num_classes=n_classes).to(torch.float32)

    return prototypes, prototype_labels, present_classes
