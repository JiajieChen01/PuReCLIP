import torch
import torch.nn as nn
import torch.nn.functional as F
from .segformer_head import SegFormerHead
import numpy as np
import os
from torchvision.transforms import Compose, Normalize
from .decoder.TransDecoder import DecoderTransformer
import clip
from datasets.clip_text import new_class_names, BACKGROUND_CATEGORY, new_class_names_coco, BACKGROUND_CATEGORY_COCO
from .load_attr import attr_aggregate
from utils.puri import sfp_purify_patch_tokens_batch


class ExCEL_model(nn.Module):
    def __init__(
        self,
        clip_model=None,
        embedding_dim=256,
        in_channels=512,
        dataset_name='pascal_voc',
        num_classes=21,
        num_atrr_clusters=112,
        json_file='./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json',
        img_size=320,
        mode='train',
        device='cuda',
        purify_enable=True,
        purify_method='SOM',
        purify_topk=10,
        lof_neighbors=30,
        lof_contamination=0.05,
        sfp_attn_layer_idx=-1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.encoder, _ = clip.load(clip_model, device=device)
        self.encoder.visual.reload_self_attn(layers=6, feat_size=img_size // 16, mode=mode)
        self.encoder.eval()
        self.in_channels = in_channels

        self.decoder_fts_fuse = SegFormerHead(
            in_channels=self.in_channels,
            embedding_dim=self.embedding_dim,
            num_classes=self.num_classes,
            index=12,
        )
        self.decoder = DecoderTransformer(width=self.embedding_dim, layers=3, heads=8, output_dim=self.num_classes)

        text_prompts = new_class_names + BACKGROUND_CATEGORY if num_classes <= 21 else new_class_names_coco + BACKGROUND_CATEGORY_COCO
        self.integral_text_features = clip.encode_text_with_prompt_ensemble(
            self.encoder,
            text_prompts,
            device,
            prompt_templates=['a clean origami {}.'],
        )

        self.text_attr_object, self.attr_flag_object = attr_aggregate(
            self.integral_text_features,
            dataset_name,
            num_classes - 1,
            num_atrr_clusters,
            json_file,
        )

        # ---------- puri helper settings ----------
        self.purify_enable = purify_enable
        self.purify_method = purify_method   
        self.purify_topk = purify_topk
        self.lof_neighbors = lof_neighbors
        self.lof_contamination = lof_contamination
        self.sfp_attn_layer_idx = sfp_attn_layer_idx

    def get_param_groups(self):
        param_groups = [[], [], [], []]  # backbone; backbone_norm; cls_head; seg_head;

        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.decoder_fts_fuse.parameters()):
            param_groups[3].append(param)

        return param_groups

    def forward(self, img, ex_feats=None):
        b, c, h, w = img.shape
        feat_h = h // 16
        feat_w = w // 16

        if ex_feats is not None:
            image_features_, attn_weights_, all_feats_, pre_proj_tokens_ = clip.generate_clip_fts(
                img,
                self.encoder,
                return_weights=True,
                ex_feats=ex_feats,
            )

            raw_cls_token_ = pre_proj_tokens_[:, :1, :]
            raw_patch_token_ = pre_proj_tokens_[:, 1:, :]

            if self.purify_enable:
                purified_raw_patch_token_ = sfp_purify_patch_tokens_batch(
                    raw_patch_token_,
                    attn_weights=attn_weights_,
                    feat_h=feat_h,
                    feat_w=feat_w,
                    attn_layer_idx=self.sfp_attn_layer_idx,
                    purify_method=self.purify_method,
                    purify_topk=self.purify_topk,
                    lof_neighbors=self.lof_neighbors,
                    lof_contamination=self.lof_contamination,
                )
                purified_raw_patch_token_ = torch.cat([raw_cls_token_, purified_raw_patch_token_], dim=1)
                purified_raw_patch_token_ = self.encoder.visual.ln_post(purified_raw_patch_token_) @ self.encoder.visual.proj
                purified_raw_patch_token_ = purified_raw_patch_token_ / purified_raw_patch_token_.norm(dim=2, keepdim=True)
                attr_maps_raw_ = clip.clip_feature_surgery(purified_raw_patch_token_, self.text_attr_object.permute(1, 0))[:, 1:, :self.num_classes - 1]
            else:
                attr_maps_raw_ = clip.clip_feature_surgery(image_features_, self.text_attr_object.permute(1, 0))[:, 1:, :self.num_classes - 1]

            return attr_maps_raw_

        self.encoder.eval()
        image_features, attn_weights, all_feats, pre_proj_tokens = clip.generate_clip_fts(img, self.encoder, return_weights=True)

        raw_cls_token = pre_proj_tokens[:, :1, :]
        raw_patch_token = pre_proj_tokens[:, 1:, :]

        if self.purify_enable:
            purified_raw_patch_token = sfp_purify_patch_tokens_batch(
                raw_patch_token,
                attn_weights=attn_weights,
                feat_h=feat_h,
                feat_w=feat_w,
                attn_layer_idx=self.sfp_attn_layer_idx,
                purify_method=self.purify_method,
                purify_topk=self.purify_topk,
                lof_neighbors=self.lof_neighbors,
                lof_contamination=self.lof_contamination,
            )
            purified_raw_patch_token = torch.cat([raw_cls_token, purified_raw_patch_token], dim=1)
            purified_raw_patch_token = self.encoder.visual.ln_post(purified_raw_patch_token) @ self.encoder.visual.proj
            purified_raw_patch_token = purified_raw_patch_token / purified_raw_patch_token.norm(dim=2, keepdim=True)
            
            attr_maps_raw = clip.clip_feature_surgery(purified_raw_patch_token, self.text_attr_object.permute(1, 0))[:, 1:, :self.num_classes - 1]
        else:
            attr_maps_raw = clip.clip_feature_surgery(image_features, self.text_attr_object.permute(1, 0))[:, 1:, :self.num_classes - 1]

        all_img_tokens = all_feats[:, :, 1:, ...]
        all_img_tokens = all_img_tokens.permute(0, 1, 3, 2)
        all_img_tokens = all_img_tokens.reshape(12, b, all_img_tokens.size(-2), h // 16, w // 16)

        fts = self.decoder_fts_fuse(all_img_tokens)
        attn_fts = fts.clone()
        _, _, fts_h, fts_w = fts.shape
        
        seg, seg_attn_weight_list = self.decoder(fts)

        f_b, f_c, f_h, f_w = attn_fts.shape
        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h * f_w)
        attn_fts_flatten = F.normalize(attn_fts_flatten, dim=1)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = (attn_pred - torch.mean(attn_pred) * 1.0) * 3.0
        attn_pred = torch.sigmoid(attn_pred)

        return seg, attn_fts.clone().detach(), attr_maps_raw, attn_weights, attn_pred