import torch
import numpy as np
import cv2
_CONTOUR_INDEX = 1 if cv2.__version__.split('.')[0] == '3' else 0
import torch.nn.functional as F


def compute_trans_mat(attn_weight):
    aff_mat = attn_weight

    trans_mat = aff_mat / torch.sum(aff_mat, dim=0, keepdim=True)
    trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)

    for _ in range(2):
        trans_mat = trans_mat / torch.sum(trans_mat, dim=0, keepdim=True)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    trans_mat = (trans_mat + trans_mat.transpose(1, 0)) / 2

    for _ in range(1):
        trans_mat = torch.matmul(trans_mat, trans_mat)

    trans_mat = trans_mat

    return trans_mat

def scoremap2bbox(scoremap, threshold, multi_contour_eval=False):
    height, width = scoremap.shape
    scoremap_image = np.expand_dims((scoremap * 255).astype(np.uint8), 2)
    _, thr_gray_heatmap = cv2.threshold(
        src=scoremap_image,
        thresh=int(threshold * np.max(scoremap_image)),
        maxval=255,
        type=cv2.THRESH_BINARY)
    contours = cv2.findContours(
        image=thr_gray_heatmap,
        mode=cv2.RETR_TREE,
        method=cv2.CHAIN_APPROX_SIMPLE)[_CONTOUR_INDEX]

    if len(contours) == 0:
        return np.asarray([[0, 0, 0, 0]]), 1

    if not multi_contour_eval:
        contours = [max(contours, key=cv2.contourArea)]

    estimated_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        x0, y0, x1, y1 = x, y, x + w, y + h
        x1 = min(x1, width - 1)
        y1 = min(y1, height - 1)
        estimated_boxes.append([x0, y0, x1, y1])

    return np.asarray(estimated_boxes), len(contours)

def generate_cam_label(cam_refined_list, w, h):
    refined_cam_to_save = []
    refined_cam_all_scales = []
    for cam_refined in cam_refined_list:
        cam_refined = cam_refined.cpu().numpy().astype(np.float32)
        cam_refined_highres = scale_cam_image([cam_refined], (w, h))[0]
        refined_cam_to_save.append(torch.tensor(cam_refined_highres))

    refined_cam_all_scales.append(torch.stack(refined_cam_to_save,dim=0))

    refined_cam_all_scales = refined_cam_all_scales[0]
    
    return refined_cam_all_scales

def scale_cam_image(cam, target_size=None):
    result = []
    for img in cam:
        img = img - np.min(img)
        img = img / (1e-7 + np.max(img))
        if target_size is not None:
            img = cv2.resize(img, target_size)
        result.append(img)
    result = np.float32(result)
    return result

def _refine_cams(ref_mod, images, cams, valid_key,):
    images = images.unsqueeze(0)
    cams = cams.unsqueeze(0)

    refined_cams = ref_mod(images.float(), cams.float())

    refined_label = refined_cams.argmax(dim=1)
    refined_label = valid_key[refined_label]

    return refined_label.squeeze(0)

def _refine_cams2(ref_mod, images, cams, valid_key, orig_size):

    refined_cams = ref_mod(images, cams)
    refined_cams = F.interpolate(refined_cams, size=orig_size, mode="bilinear", align_corners=False)
    refined_label = refined_cams.argmax(dim=1)
    refined_label = valid_key[refined_label]

    return refined_label


def region_propagate_cam_components(
    cam_refined_list,
    cls_lst,
    attn_aff=None,
    cam_thresh=0.5,
    conf_thresh=0.5,
    region_conf_thresh=0.2,
    region_purity_thresh=0.70,
    min_region_area=4,
    corr_thre=0.0023,
    corr_quantile=0.20,
    conf_temp=1.0,
    include_bg=False,          
    bg_power=0.8,
    raw_cam_thresh=0.05,
    rp_alpha=0.7,
    keep_orig_max=True,
    cap_scale=1.15,
    affinity_filtering=True,
    affinity_weighting=True,
    return_meta=False,
):

    if cam_refined_list is None or len(cam_refined_list) == 0:
        return (cam_refined_list, {}) if return_meta else cam_refined_list

    if torch.is_tensor(attn_aff):
        if attn_aff.dim() == 3:
            attn_aff = torch.mean(attn_aff, dim=0).detach()
        elif attn_aff.dim() == 2:
            attn_aff = attn_aff.detach()
        else:
            attn_aff = None

    cams_fg = torch.stack(cam_refined_list, dim=0).float()  # (K, Ht, Wt)
    k_fg, h_t, w_t = cams_fg.shape
    n_tokens = h_t * w_t

    if attn_aff is not None and attn_aff.shape[0] != n_tokens:
        attn_aff = None

    # Proposal maps still come from foreground CAMs only.
    cams_min = cams_fg.amin(dim=(1, 2), keepdim=True)
    cams_max = cams_fg.amax(dim=(1, 2), keepdim=True)
    cams_norm = (cams_fg - cams_min) / (cams_max - cams_min + 1e-6)

    # Reliability is always background-aware.
    bg_score = torch.pow(1 - torch.max(cams_fg, dim=0, keepdim=True)[0].clamp(0, 1), float(bg_power))
    cams_for_conf = torch.cat([bg_score, cams_fg], dim=0)  
    cams_prob = torch.softmax(cams_for_conf / max(float(conf_temp), 1e-6), dim=0)
    conf_map, pred_map = torch.max(cams_prob, dim=0)

    conf_q = float(np.clip(conf_thresh, 0.05, 0.95))
    dyn_conf_th = torch.quantile(conf_map.reshape(-1), conf_q)

    propagated = cams_fg.clone()

    total_cc = 0
    valid_area_cc = 0
    accepted_cc = 0
    rejected_low_conf = 0
    rejected_low_corr = 0
    rejected_low_purity = 0
    rejected_area = 0
    updated_pixels = 0

    for cls_local_idx in range(k_fg):
        target_conf_cls = cls_local_idx + 1  

        cls_mask_t = (cams_norm[cls_local_idx] > cam_thresh) & (cams_fg[cls_local_idx] > raw_cam_thresh)
        cls_mask = cls_mask_t.detach().cpu().numpy().astype(np.uint8)
        if cls_mask.sum() == 0:
            continue

        num_cc, cc_map = cv2.connectedComponents(cls_mask, connectivity=8)
        if num_cc <= 1:
            continue

        for cc_id in range(1, num_cc):
            total_cc += 1
            region_np = (cc_map == cc_id)
            area = int(region_np.sum())
            if area < min_region_area:
                rejected_area += 1
                continue
            valid_area_cc += 1

            region = torch.from_numpy(region_np).to(cams_fg.device).bool()
            region_flat = region.reshape(-1)
            conf_flat = conf_map.reshape(-1)
            pred_flat = pred_map.reshape(-1)

            target_high_conf = (pred_flat == target_conf_cls) & (conf_flat >= dyn_conf_th)
            region_conf_ratio = (target_high_conf[region_flat]).float().mean()
            if region_conf_ratio < region_conf_thresh:
                rejected_low_conf += 1
                continue

            region_for_prop = region
            corr_score = None
            anchor_flat = region_flat & target_high_conf
            anchor_conf_mean = conf_flat[anchor_flat].mean() if anchor_flat.any() else conf_flat[region_flat].mean()

            if affinity_filtering and attn_aff is not None and attn_aff.dim() == 2:
                if anchor_flat.sum() == 0:
                    rejected_low_conf += 1
                    continue

                anchor_idx = torch.nonzero(anchor_flat, as_tuple=False).squeeze(1)

                corr_sub = attn_aff[:, anchor_idx]  # (Ht*Wt, A)
                corr_score = corr_sub.mean(dim=1)

                if anchor_idx.numel() > 1:
                    self_cols = torch.arange(anchor_idx.numel(), device=anchor_idx.device)
                    anchor_sum = corr_sub[anchor_idx].sum(dim=1)
                    anchor_self = corr_sub[anchor_idx, self_cols]
                    corr_score[anchor_idx] = (anchor_sum - anchor_self) / float(anchor_idx.numel() - 1)

                region_scores = corr_score[region_flat]
                if region_scores.numel() == 0:
                    rejected_low_corr += 1
                    continue

                corr_th_dyn = torch.quantile(region_scores, float(np.clip(corr_quantile, 0.001, 0.95)))
                corr_th_static = torch.tensor(corr_thre, device=corr_score.device, dtype=corr_score.dtype)
                corr_th = torch.maximum(corr_th_dyn, corr_th_static)

                corr_keep_flat = corr_score >= corr_th
                # Conservative version: only refine reliable pixels inside the current component.
                region_for_prop = (region_flat & corr_keep_flat).reshape(h_t, w_t)
                if int(region_for_prop.sum()) < min_region_area:
                    rejected_low_corr += 1
                    continue

            # Class-specific purity: the component from class c must still be predicted as class c.
            region_pred = pred_map[region_for_prop]
            if region_pred.numel() == 0:
                rejected_low_purity += 1
                continue
            purity = (region_pred == target_conf_cls).float().mean()
            if purity < region_purity_thresh:  #####
                rejected_low_purity += 1
                continue

            accepted_cc += 1
            updated_pixels += int(region_for_prop.sum().item())

            evidence_strength = (region_conf_ratio * purity * anchor_conf_mean).detach()
            target_cls = cls_local_idx
            old_val = propagated[target_cls, region_for_prop]

            if affinity_weighting and corr_score is not None:
                local_corr = corr_score[region_for_prop.reshape(-1)]
                corr_min = local_corr.min()
                corr_max = local_corr.max()
                local_weight = (local_corr - corr_min) / (corr_max - corr_min + 1e-6)
                local_weight = 0.5 + 0.5 * local_weight
            else:
                local_weight = torch.ones_like(old_val)

            # Saturating residual update. This fills weak-but-reliable pixels without exploding CAM maxima.
            proposed = old_val + float(rp_alpha) * evidence_strength * local_weight * (1.0 - old_val.clamp(0, 1))
            if keep_orig_max:
                cap = cams_fg[target_cls].max().detach() * float(cap_scale)
                proposed = torch.minimum(proposed, cap.expand_as(proposed))

            propagated[target_cls, region_for_prop] = proposed
            propagated[target_cls] = propagated[target_cls].clamp(min=0.0)

    meta = {
        'total_cc': int(total_cc),
        'valid_area_cc': int(valid_area_cc),
        'accepted_cc': int(accepted_cc),
        'accept_ratio': float(accepted_cc / (valid_area_cc + 1e-6)),
        'dynamic_conf_th': float(dyn_conf_th.detach().cpu().item()),
        'rejected_area': int(rejected_area),
        'rejected_low_conf': int(rejected_low_conf),
        'rejected_low_corr': int(rejected_low_corr),
        'rejected_low_purity': int(rejected_low_purity),
        'updated_pixels': int(updated_pixels),
    }

    out = [propagated[i] for i in range(k_fg)]
    return (out, meta) if return_meta else out


def refine_cams_with_bkg_weclip(cam_refined_list, inputs_denorm, cls_lst,par, size):

    # size is expected as (H, W)
    h, w = size
    cams = generate_cam_label(cam_refined_list, h, w).cuda()
    bg_score = torch.pow(1 - torch.max(cams, dim=0, keepdims=True)[0], 1.).cuda()
    cams = torch.cat([bg_score, cams], dim=0).cuda()

    valid_key = np.pad(cls_lst.numpy()  + 1, (1, 0), mode='constant')
    valid_key = torch.from_numpy(valid_key).cuda()

    with torch.no_grad():
        cam_labels = _refine_cams(par, inputs_denorm, cams, valid_key).unsqueeze(0)

    return cam_labels, cams


def refine_cams_with_aff(attr_map, attn_weights,cls_label, size,caa_thre =0.79, attn_layers=6, seg_attn=None):

    h, w = size
    attn_weight = attn_weights[:, 1:, 1:][-attn_layers:]

    if seg_attn is not None:
        attn_diff = seg_attn - attn_weight
        attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
        diff_th = torch.mean(attn_diff)

        attn_mask = torch.zeros_like(attn_diff)
        attn_mask[attn_diff <= diff_th] = 1
        attn_mask = attn_mask.reshape(-1, 1, 1)
        attn_mask = attn_mask.expand_as(attn_weight)

        ## TODO
        attn_weight = torch.sum(attn_mask*attn_weight, dim=0) / (torch.sum(attn_mask, dim=0) +1e-5)
        attn_weight = attn_weight.detach()
        attn_weight = attn_weight * seg_attn.squeeze(0).detach()
    else:
        attn_weight = torch.mean(attn_weight, dim=0)  # (1, hw, hw)
        attn_weight = attn_weight.detach()

    _trans_mat = compute_trans_mat(attn_weight)
    _trans_mat = _trans_mat.float()

    cls_lst = torch.where(cls_label)[0]
    cam_refined_list = []

    for i, cls in enumerate(cls_lst):
        grayscale_cam =attr_map[:,cls].cpu().numpy().reshape(h // 16, w // 16)
        box, cnt = scoremap2bbox(scoremap=grayscale_cam, threshold=caa_thre, multi_contour_eval=True)
        aff_mask = torch.zeros((grayscale_cam.shape[0], grayscale_cam.shape[1])).cuda()
        for i_ in range(cnt):
            x0_, y0_, x1_, y1_ = box[i_]
            aff_mask[y0_:y1_, x0_:x1_] = 1

        aff_mask = aff_mask.view(1, grayscale_cam.shape[0] * grayscale_cam.shape[1])
        trans_mat = _trans_mat*aff_mask

        cam_to_refine = torch.FloatTensor(grayscale_cam).cuda()
        cam_to_refine = cam_to_refine.view(-1, 1)

        cam_refined = torch.matmul(trans_mat , cam_to_refine).reshape(h // 16, w // 16)
        cam_refined_list.append(cam_refined)

    return cam_refined_list, cls_lst.detach().cpu()