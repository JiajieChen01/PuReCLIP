import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.neighbors import LocalOutlierFactor
except Exception:
    LocalOutlierFactor = None


def to_2d_attn(attn_layer: torch.Tensor) -> torch.Tensor:
    if attn_layer.dim() == 2:
        return attn_layer
    if attn_layer.dim() == 3:
        return attn_layer.mean(dim=0)
    if attn_layer.dim() == 4:
        return attn_layer.mean(dim=(0, 1))
    raise ValueError(f"Unsupported attn shape: {tuple(attn_layer.shape)}")


def mean_interpolation(feat_1chw: torch.Tensor, keep_pixels):
    if len(keep_pixels) == 0:
        return feat_1chw

    _, c, h, w = feat_1chw.shape
    dev = feat_1chw.device
    dt = feat_1chw.dtype

    neigh_kernel = torch.ones((c, 1, 3, 3), device=dev, dtype=dt)
    neigh_kernel[:, :, 1, 1] = 0

    xy = torch.tensor(keep_pixels, device=dev, dtype=torch.long)

    spatial_mask = torch.ones((1, 1, h, w), device=dev, dtype=dt)
    spatial_mask[:, :, xy[:, 0], xy[:, 1]] = 0

    blocked = feat_1chw * spatial_mask
    pad_feat = F.pad(blocked, (1, 1, 1, 1))
    pad_mask = F.pad(spatial_mask, (1, 1, 1, 1))

    neigh_sum = F.conv2d(pad_feat, neigh_kernel, groups=c)
    neigh_count = F.conv2d(pad_mask, neigh_kernel[:, :1], groups=1)

    neigh_count_safe = neigh_count.clone()
    neigh_count_safe[neigh_count_safe == 0] = 1
    neigh_mean = neigh_sum / neigh_count_safe

    update_geo = torch.zeros((1, 1, h, w), device=dev, dtype=dt)
    update_geo[:, :, xy[:, 0], xy[:, 1]] = 1

    return feat_1chw * (1 - update_geo) + neigh_mean * update_geo


def sfp_purify_patch_tokens_single(
    tokens_hwc: torch.Tensor,
    attn_2d: torch.Tensor = None,
    purify_method: str = 'SOM',
    purify_topk: int = 10,
    lof_neighbors: int = 30,
    lof_contamination: float = 0.05,
):
    h, w, c = tokens_hwc.shape
    flat = tokens_hwc.reshape(h * w, c)

    outlier_index = []

    if purify_method == 'SOM':
        if attn_2d is None:
            raise ValueError('SOM mode requires attn_2d from attention map.')

        cls_to_patch = attn_2d[0, 1:]
        patch_self = torch.diag(attn_2d[1:, 1:])
        salient_mask = cls_to_patch > patch_self

        salient_values = cls_to_patch[salient_mask]
        salient_locs = torch.nonzero(salient_mask, as_tuple=False).squeeze(1)

        if salient_values.numel() > 0:
            _, order_idx = torch.sort(salient_values, descending=True)
            selected = salient_locs[order_idx[:purify_topk]]
        else:
            selected = torch.empty(0, device=flat.device, dtype=torch.long)

        outlier_index = [(int(loc.item() // w), int(loc.item() % w)) for loc in selected]

    elif purify_method == 'L2':
        norms = torch.norm(flat, dim=1)
        _, order_idx = torch.sort(norms, descending=True)
        selected = order_idx[:purify_topk]
        outlier_index = [(int(loc.item() // w), int(loc.item() % w)) for loc in selected]

    elif purify_method == 'LOF':
        if LocalOutlierFactor is None:
            raise ImportError("scikit-learn is required for LOF purify_method.")
        np_feats = flat.detach().cpu().float().numpy()
        lof = LocalOutlierFactor(
            n_neighbors=min(lof_neighbors, max(2, np_feats.shape[0] - 1)),
            contamination=lof_contamination,
        )
        pred = lof.fit_predict(np_feats)
        selected = np.where(pred == -1)[0]
        outlier_index = [(int(loc // w), int(loc % w)) for loc in selected]

    else:
        raise ValueError(f"Unsupported purify_method: {purify_method}")

    feat_1chw = tokens_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()
    purified = mean_interpolation(feat_1chw, outlier_index)
    purified = purified[0].permute(1, 2, 0).contiguous()
    return purified


def sfp_purify_patch_tokens_batch(
    patch_tokens_bnc: torch.Tensor,
    attn_weights=None,
    feat_h=None,
    feat_w=None,
    attn_layer_idx=-1,
    purify_method='SOM',
    purify_topk=10,
    lof_neighbors=30,
    lof_contamination=0.05,
):
    bsz, n, c = patch_tokens_bnc.shape
    assert feat_h is not None and feat_w is not None, "feat_h and feat_w must be provided"
    assert feat_h * feat_w == n, f"feat_h*feat_w={feat_h*feat_w}, but N={n}"

    purified_list = []

    for b in range(bsz):
        attn_2d_b = None

        if attn_weights is not None and isinstance(attn_weights, torch.Tensor):
            if attn_weights.dim() == 5:
                attn_2d_b = to_2d_attn(attn_weights[attn_layer_idx, b])
            elif attn_weights.dim() == 4:
                shape0, shape1 = attn_weights.shape[:2]
                if shape0 != bsz and shape1 == bsz:
                    attn_2d_b = attn_weights[attn_layer_idx, b]
                elif shape0 == bsz:
                    attn_2d_b = to_2d_attn(attn_weights[b])
                else:
                    raise ValueError(f"Ambiguous 4D attn_weights shape: {attn_weights.shape}")
            elif attn_weights.dim() == 3:
                attn_2d_b = to_2d_attn(attn_weights)
            elif attn_weights.dim() == 2:
                attn_2d_b = attn_weights
            else:
                raise ValueError(f"Unsupported attn_weights shape: {attn_weights.shape}")

        patch_hwc = patch_tokens_bnc[b].reshape(feat_h, feat_w, c)
        patch_hwc = sfp_purify_patch_tokens_single(
            patch_hwc,
            attn_2d=attn_2d_b,
            purify_method=purify_method,
            purify_topk=purify_topk,
            lof_neighbors=lof_neighbors,
            lof_contamination=lof_contamination,
        )
        purified_list.append(patch_hwc.reshape(-1, c))

    purified_patch_tokens = torch.stack(purified_list, dim=0)
    return purified_patch_tokens
