import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


        # return x


def crop_img_tensor(x, size) -> torch.Tensor:
    """Crops a tensor.
    Crops a tensor of shape (batch, channels, h, w) or (batch, channels, d, h, w) to new height and width
    given by a tuple.
    Args:
        x (torch.Tensor): Input image
        size (list or tuple): Desired size (height, width)
    Returns:
        The cropped tensor
    """
    return _pad_crop_img(x, size, "crop")


def _pad_crop_img(x, size, mode) -> torch.Tensor:
    """Pads or crops a tensor.
    Pads or crops a tensor of shape (batch, channels, h, w) or (batch, channels, d, h, w) to new height
    and width given by a tuple.
    Args:
        x (torch.Tensor): Input image
        size (list or tuple): Desired size (depth: opt, height, width)
        mode (str): Mode, either 'pad' or 'crop'
    Returns:
        The padded or cropped tensor
    """
    assert x.dim() in [4, 5], "Invalid input array dimension"
    assert len(size) in [2, 3], "Invalid input depth dimension"
    # assert
    size = tuple(size)
    x_size = x.size()[2:]

    if mode == "pad":
        cond = any(x_size) > any(size)
    elif mode == "crop":
        cond = any(x_size) < any(size)
    else:
        raise ValueError(f"invalid mode {mode}")

    if cond:
        raise ValueError(f"trying to {mode} from size {x_size} to size {size}")

    padding = []
    for d in reversed(range(len(x_size))):
        pad_val = abs(x_size[d] - size[d])
        padding.append(pad_val // 2)
        padding.append(pad_val - (pad_val // 2))

    if mode == "pad":
        return nn.functional.pad(x, padding)
    elif mode == "crop":
        if len(x_size) == 2:
            return x[
                :,
                :,
                padding[2] : x_size[0] - padding[3],
                padding[0] : x_size[1] - padding[1],
            ]
        elif len(x_size) == 3:
            return x[
                :,
                :,
                padding[4] : x_size[0] - padding[5],
                padding[2] : x_size[1] - padding[3],
                padding[0] : x_size[2] - padding[1],
            ]


def pad_img_tensor(x, size) -> torch.Tensor:
    """Pads a tensor.
    Pads a tensor of shape (batch, channels, h, w) to new height and width
    given by a tuple.
    Args:
        x (torch.Tensor): Input image
        size (list or tuple): Desired size (height, width)
    Returns:
        The padded tensor
    """

    return _pad_crop_img(x, size, "pad")


def compute_kl_loss(q, p, probabilities, label=None, conv_mult=2):
    
    kl_loss_per_layer = []
    
    for layer, (q_dist, p_dist) in enumerate(zip(q, p)):
        if layer == len(q) - 1:
            n_components = probabilities.size(-1)
            prior_probs = torch.ones(n_components, device=label.device) / n_components
            
            kl_divergences = [
                    kl_divergence(q_dist, p_i).mean(dim=(-3, -2, -1) if conv_mult == 2 else (-4, -3, -2, -1)) for p_i in p_dist
                ]
            kl_divergences = torch.stack(kl_divergences, dim=-1)

            if label is not None:
                valid_mask = label >= 0
                if valid_mask.any():
                    kl = kl_divergences[valid_mask, label[valid_mask].long()].mean()
                else:
                    kl = torch.tensor(0.0)
            else:
                kl = torch.tensor(0.0)
                
            m = 0.5 * (probabilities + prior_probs)
            js_div = 0.5 * torch.sum(probabilities * torch.log(probabilities / (m + 1e-10)), dim=1) + 0.5 * torch.sum(
                prior_probs * torch.log(prior_probs / (m + 1e-10)), dim=1
            )

            kl_loss_per_layer.append(kl + js_div.mean())
        else:
            kl_loss_per_layer.append(kl_divergence(q_dist, p_dist).mean())

    return torch.stack(kl_loss_per_layer)


def compute_cl_loss(
    mus,
    labels,
    margin=50.0,  # for raw per-level features
    learnable_thetas=True,
):
    pos_pair_loss, neg_terms = pos_neg_loss(mus, labels, margin=margin)
    thetas = get_thetas(neg_terms, learnable=learnable_thetas)
    weighted_neg = compute_weighted_neg(neg_terms, thetas)
    cl_loss = 0.5 * pos_pair_loss + 0.5 * weighted_neg
    return cl_loss


def pos_neg_loss(mus, labels, margin=5.0):
    device = mus[0].device
    labeled_mask = labels != -1
    labeled_indices = torch.nonzero(labeled_mask, as_tuple=False).squeeze(-1)

    # If fewer than 2 labeled samples, there are no pairs to compare
    if labeled_indices.numel() < 2:
        return torch.tensor(0.0, device=device, dtype=torch.float32), {}

    labels_l = labels[labeled_indices]
    classes = torch.unique(labels_l)

    # 2) Build positive-pair boolean matrix (diag excluded)
    n = labels_l.size(0)
    labels_row = labels_l.unsqueeze(0)  # [1, n]
    pos_mask = labels_row == labels_row.T  # [n, n]
    pos_mask.fill_diagonal_(False)
    pos_count = pos_mask.sum().clamp(min=1)  # avoid div-by-zero later

    def pairwise_dist(x):
        # x: [n, ...] -> flatten features per sample
        x = x.view(n, -1).unsqueeze(0)  # [1, n, d]
        d = torch.cdist(x, x, p=2).squeeze(0)  # [n, n]
        return torch.clamp(d, min=0, max=1e6)

    # 3) Top level distances and positive loss
    top = mus[-1][labeled_indices]
    dist_top = pairwise_dist(top)

    pos_pair_loss = (pos_mask.to(device) * dist_top).sum() / pos_count

    # 4) Negative pair losses per class pair
    neg_pair_loss_terms = {}
    # Iterate over *actual* class ids (not reindexed), excluding -1 already
    class_list = classes.tolist()
    class_list.sort()
    for idx_a in range(len(class_list) - 1):
        for idx_b in range(idx_a + 1, len(class_list)):
            ca, cb = class_list[idx_a], class_list[idx_b]

            mask_i = (labels_l == ca).unsqueeze(0)  # [1, n]
            mask_j = (labels_l == cb).unsqueeze(0)  # [1, n]
            neg_mask = (mask_i.T & mask_j) | (mask_j.T & mask_i)  # symmetrical [n, n]

            num_neg_pairs = neg_mask.sum()
            if num_neg_pairs.item() == 0:
                neg_loss = torch.tensor(0.0, device=device)
            else:
                neg_loss = custom_distance_loss_masked(
                    dist_top, neg_mask.to(device), margin=margin
                )
                neg_loss = neg_loss / num_neg_pairs

            neg_pair_loss_terms[f"{ca}-{cb}"] = neg_loss

    for level_idx, mu in enumerate(mus[:-1]):
        x = mu[labeled_indices]
        dist = pairwise_dist(x)

        # weight factor matches your original (top level handled separately)
        weight_div = 2 ** (2 - level_idx)
        pos_pair_loss += (pos_mask.to(device) * dist).sum() / (pos_count * weight_div)

        for idx_a in range(len(class_list) - 1):
            for idx_b in range(idx_a + 1, len(class_list)):
                ca, cb = class_list[idx_a], class_list[idx_b]

                mask_i = (labels_l == ca).unsqueeze(0)
                mask_j = (labels_l == cb).unsqueeze(0)
                neg_mask = (mask_i.T & mask_j) | (mask_j.T & mask_i)

                num_neg_pairs = neg_mask.sum()
                if num_neg_pairs.item() == 0:
                    add_loss = torch.tensor(0.0, device=device)
                else:
                    add_loss = custom_distance_loss_masked(
                        dist, neg_mask.to(device), margin=margin
                    )
                    add_loss = add_loss / (num_neg_pairs * weight_div)

                neg_pair_loss_terms[f"{ca}-{cb}"] += add_loss

    return pos_pair_loss, neg_pair_loss_terms


def custom_distance_loss_masked(distances, mask, margin=5.0, epsilon=1e-6, alpha=1.0):
    """
    Custom loss function to compute penalties only for selected elements based on a mask.

    Args:
        distances (torch.Tensor): Pairwise distances.
        mask (torch.Tensor): Boolean mask to select elements for loss computation.
        margin (float): The desired distance (e.g., 16.0).
        epsilon (float): Small constant to avoid division by zero.
        alpha (float): Scaling factor for the penalty term.

    Returns:
        torch.Tensor: Loss value.
    """
    # Select only the distances where the mask is True
    masked_distances = distances[mask]

    # Loss initialization
    loss = torch.zeros_like(masked_distances)

    # Penalize distances less than margin
    mask_small = masked_distances < margin
    penalty_small = (1 / (masked_distances[mask_small] + epsilon)) + alpha * (
        (margin - masked_distances[mask_small]) ** 2
    )
    loss[mask_small] = penalty_small

    # Leave distances greater than or equal to margin untouched or reward
    # mask_large = masked_distances >= margin

    # Sum up the loss
    return loss.sum()


def get_thetas(neg_pair_loss_terms, learnable=True):
    keys = list(neg_pair_loss_terms.keys())
    vals = torch.stack([neg_pair_loss_terms[k] for k in keys])
    if not learnable:
        vals = vals.detach()
    if (vals != 0).any():
        w = F.softmax(vals, dim=0)
    else:
        w = torch.full_like(vals, 1.0 / max(len(vals), 1))
    return {k: w[i].item() if not learnable else w[i] for i, k in enumerate(keys)}


def compute_weighted_neg(neg_pair_loss_terms, neg_thetas):
    device = (
        next(iter(neg_pair_loss_terms.values())).device
        if len(neg_pair_loss_terms)
        else "cpu"
    )
    weighted_neg = torch.zeros((), device=device)
    for pair, loss in neg_pair_loss_terms.items():
        weight = neg_thetas[pair]
        if isinstance(weight, float):
            if math.isnan(weight) or weight == 0:
                weight = 1e-6
            weighted_neg = weighted_neg + weight * loss
        else:
            weighted_neg = weighted_neg + weight * loss

    return weighted_neg
