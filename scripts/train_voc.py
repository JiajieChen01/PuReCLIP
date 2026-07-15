import argparse
import datetime
import logging
import os
import random
import sys
sys.path.append("./")
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import voc
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from utils.pyutils import AverageMeter, cal_eta, setup_logger
from utils.tbutils import make_grid_image, make_grid_label
from engine import build_network, build_optimizer, build_validation
from utils.affutils import refine_cams_with_aff, refine_cams_with_bkg_weclip, region_propagate_cam_components, compute_trans_mat
from model.losses import ( get_seg_loss, get_aff_loss,)
from utils.camutils import cams_to_affinity_label, get_mask_by_radius, lam_to_label, cure_attr_map
from utils import imutils
from utils.PAR import PAR
from torch.utils.tensorboard import SummaryWriter


import warnings 
warnings.filterwarnings('ignore')
parser = argparse.ArgumentParser()

##### Parameter settings
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="pascal_voc", type=str, help="custom clip")
parser.add_argument("--attr_json", default="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json", type=str, help="兼容旧参数：单一属性json")
parser.add_argument("--num_attri", default=112, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="number of attribution tokens")
parser.add_argument("--in_channels", default=768, type=int, help="number of attribution tokens")
parser.add_argument("--radius", default=8, type=int, help="number of attribution tokens")

### loss weight
parser.add_argument("--w_seg", default=0.9, type=float, help="weight for the original wo-RP segmentation pseudo labels")
parser.add_argument("--w_seg_rp", default=0.1, type=float, help="auxiliary weight for RP-fused segmentation pseudo labels")
parser.add_argument("--w_diver", default=0.1, type=float, help="weight for the original wo-RP affinity/diversification loss")
parser.add_argument("--w_diver_rp", default=0.0, type=float, help="auxiliary weight for RP-fused affinity/diversification loss")

### training utils
parser.add_argument("--max_iters", default=30000, type=int, help="max training iters")
parser.add_argument("--log_iters", default=200, type=int, help=" logging iters")
parser.add_argument("--eval_iters", default=2000, type=int, help="validation iters")
parser.add_argument("--warmup_iters", default=50, type=int, help="warmup_iters")

### cam utils
parser.add_argument("--high_thre", default=0.7, type=float, help="high_bkg_score")
parser.add_argument("--low_thre", default=0.25, type=float, help="low_bkg_score")
parser.add_argument("--bkg_thre", default=0.5, type=float, help="bkg_score")
parser.add_argument("--cam_scales", default=(1.0, 0.5, 0.75, 1.5), help="multi_scales for cam")
parser.add_argument("--ignore_index", default=255, type=int, help="random index")
parser.add_argument("--pooling", default='gmp', type=str, help="pooling choice for patch tokens")

# patch purify (SFP)
parser.add_argument("--purify_enable", default=True, type=lambda x: x.lower() in ["true", "1", "yes"], help="enable patch token purification")
parser.add_argument("--purify_method", default='SOM', type=str, choices=['SOM', 'L2', 'LOF'], help="purify method")
parser.add_argument("--purify_topk", default=10, type=int, help="top-k outlier patches for SOM/L2")
parser.add_argument("--lof_neighbors", default=30, type=int, help="n_neighbors for LOF")
parser.add_argument("--lof_contamination", default=0.05, type=float, help="contamination for LOF")
parser.add_argument("--sfp_attn_layer_idx", default=-1, type=int, help="attention layer index used by SFP")

# region propagation (CAM-connected components)
parser.add_argument("--rp_enable", default=True, type=lambda x: x.lower() in ["true", "1", "yes"], help="enable region propagation on refined CAMs")
parser.add_argument("--rp_cam_thre", default=0.60, type=float, help="CAM threshold for connected component proposals")
parser.add_argument("--rp_conf_thre", default=0.50, type=float, help="pixel confidence threshold")
parser.add_argument("--rp_region_conf_thre", default=0.20, type=float, help="region high-confidence coverage threshold")
parser.add_argument("--rp_region_purity_thre", default=0.70, type=float, help="region class-purity threshold")
parser.add_argument("--rp_min_area", default=4, type=int, help="minimum connected component area on token grid")
parser.add_argument("--rp_corr_thre", default=0.0023, type=float, help="correlation threshold for corr-like region gating")
parser.add_argument("--rp_corr_quantile", default=0.20, type=float, help="dynamic quantile threshold for corr-like region gating")
parser.add_argument("--rp_raw_cam_thre", default=0.10, type=float, help="raw CAM threshold used with normalized CAM for proposal mask")
parser.add_argument("--rp_alpha", default=1.15, type=float, help="residual update strength for region propagation")
parser.add_argument("--rp_bg_power", default=1.0, type=float, help="background score power for confidence softmax")
parser.add_argument("--rp_keep_orig_max", default=True, type=bool, help="keep original max CAM score")
parser.add_argument("--rp_cap_scale", default=1.15, type=float, help="soft cap scale over per-class original CAM max")

### log utils
parser.add_argument("--pretrained", default=True, type=bool, help="use imagenet pretrained weights")
parser.add_argument("--save_ckpt", default=True, action="store_true", help="save_ckpt")
parser.add_argument("--tensorboard", default=False, type=bool, help="log tb")
parser.add_argument("--seed", default=0, type=int, help="fix random seed")
parser.add_argument("--work_dir", default="w_outputs", type=str, help="w_outputs")
parser.add_argument("--log_tag", default="train_voc", type=str, help="train_voc")

### dataset utils
parser.add_argument("--data_folder", default='/root/WSSS/ExCEL-main/data/Datasets/VOCdevkit/VOC2012', type=str, help="dataset folder")
parser.add_argument("--list_folder", default='datasets/voc', type=str, help="train/val/test list file")
parser.add_argument("--num_classes", default=21, type=int, help="number of classes")
parser.add_argument("--crop_size", default=320, type=int, help="crop_size in training")
parser.add_argument("--train_set", default="train_aug", type=str, help="training split")
parser.add_argument("--val_set", default="train", type=str, help="validation split")
parser.add_argument("--spg", default=4, type=int, help="samples_per_gpu")

### optimizer utils
parser.add_argument("--optimizer", default='PolyWarmupAdamW', type=str, help="optimizer")
parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
parser.add_argument("--warmup_lr", default=1e-6, type=float, help="warmup_lr")
parser.add_argument("--wt_decay", default=1e-2, type=float, help="weights decay")
parser.add_argument("--betas", default=(0.9, 0.999), help="betas for Adam")
parser.add_argument("--power", default=1, type=float, help="poweer factor for poly scheduler")
parser.add_argument("--local_rank","--local-rank", default=-1, type=int, help="local_rank")
parser.add_argument("--num_workers", default=10, type=int, help="num_workers")
parser.add_argument('--backend', default='nccl')

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train(args=None):

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend=args.backend, )
    logging.info("Total gpus: %d, samples per gpu: %d..."%(dist.get_world_size(), args.spg))
    if args.local_rank == 0 and args.tensorboard == True:
        tb_logger = SummaryWriter(log_dir=args.tb_dir)
    else:
        tb_logger = None

    time0 = datetime.datetime.now()
    time0 = time0.replace(microsecond=0)
    device = torch.device(args.local_rank)

    ### build model 
    model, param_groups = build_network(args)
    model.to(device)
    model = DistributedDataParallel(model, device_ids=[args.local_rank], find_unused_parameters=True)
    par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()

    ### build dataloader 
    train_dataset = voc.VOC12ClsDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.train_set,
        stage='train',
        aug=True,
        resize_range=[512, 2048],
        rescale_range=[0.5, 2.0],
        crop_size=args.crop_size,
        img_fliplr=True,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        # split='train',
        # stage='train',
        split='val',
        stage='val',
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=8,
                            pin_memory=False,
                            drop_last=False)

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.spg,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True,
        sampler=train_sampler,
        prefetch_factor=4)

    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=args.num_workers,
                            pin_memory=False,
                            drop_last=False)
    train_sampler.set_epoch(np.random.randint(args.max_iters))
    train_loader_iter = iter(train_loader)
    avg_meter = AverageMeter()

    ### build optimizer 
    optim = build_optimizer(args,param_groups)
    logging.info('\nOptimizer: \n%s' % optim)

    for n_iter in range(args.max_iters):
        global_step = n_iter + 1
        try:
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        except:
            train_loader_iter = iter(train_loader)
            name, inputs, cls_labels, img_box, labels= next(train_loader_iter)

        aff_pseudos_worp = []
        aff_pseudos_wrp = []
        inputs = inputs.to(device, non_blocking=True)
        inputs_denorm = imutils.denormalize_img2(inputs.clone())
        cls_labels = cls_labels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs)

        if n_iter >= 14000:
            attr_maps_raw = cure_attr_map(model,inputs, ex_feats=fts_diver)
            # attr_maps_raw = cure_attr_map_flip(model, inputs, ex_fts=True, flip=False, raw_fts=fts_diver)

        for i, attr_map in enumerate(attr_maps_raw):
            cls_label = cls_labels[i]
            attn_weight = attn_weights[:,i,...]
            seg_attn = attn_pred[i,...].unsqueeze(0) if n_iter >= 14000 else None
            refined_attr_maps, cls_lst = refine_cams_with_aff(attr_map, attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.79)

            pseudo_wo_rp, _ = refine_cams_with_bkg_weclip(refined_attr_maps,inputs_denorm[i],cls_lst,par,size=inputs.shape[2:])
            pseudo_w_rp = pseudo_wo_rp

            if args.rp_enable & (n_iter >= 14000):
                attn_weight_for_rp = attn_weight[:, 1:, 1:][-6:]

                if seg_attn is not None:
                    attn_diff = seg_attn - attn_weight_for_rp
                    attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
                    diff_th = torch.mean(attn_diff)

                    attn_mask = torch.zeros_like(attn_diff)
                    attn_mask[attn_diff <= diff_th] = 1
                    attn_mask = attn_mask.reshape(-1, 1, 1)
                    attn_mask = attn_mask.expand_as(attn_weight_for_rp)

                    attn_weight_for_rp = torch.sum(attn_mask * attn_weight_for_rp, dim=0) / (torch.sum(attn_mask, dim=0) + 1e-5)
                    attn_weight_for_rp = attn_weight_for_rp.detach()
                    attn_weight_for_rp = attn_weight_for_rp * seg_attn.squeeze(0).detach()
                else:
                    attn_weight_for_rp = torch.mean(attn_weight_for_rp, dim=0)
                    attn_weight_for_rp = attn_weight_for_rp.detach()

                trans_mat_for_rp = compute_trans_mat(attn_weight_for_rp).float().detach()

                refined_attr_maps_rp = region_propagate_cam_components(
                    refined_attr_maps,
                    cls_lst,
                    attn_aff=trans_mat_for_rp,
                    cam_thresh=args.rp_cam_thre,
                    conf_thresh=args.rp_conf_thre,
                    region_conf_thresh=args.rp_region_conf_thre,
                    region_purity_thresh=args.rp_region_purity_thre,
                    min_region_area=args.rp_min_area,
                    corr_thre=args.rp_corr_thre,
                    corr_quantile=args.rp_corr_quantile,
                    conf_temp=1.0,
                    bg_power=args.rp_bg_power,
                    raw_cam_thresh=args.rp_raw_cam_thre,
                    rp_alpha=args.rp_alpha,
                    cap_scale=args.rp_cap_scale,
                    keep_orig_max=args.rp_keep_orig_max,
                )
                pseudo_w_rp, _ = refine_cams_with_bkg_weclip(refined_attr_maps_rp, inputs_denorm[i], cls_lst, par, size=inputs.shape[2:])

            aff_pseudos_worp.append(pseudo_wo_rp.detach())
            aff_pseudos_wrp.append(pseudo_w_rp.detach())
        aff_pseudos_worp = torch.cat(aff_pseudos_worp, dim=0)
        aff_pseudos_wrp = torch.cat(aff_pseudos_wrp, dim=0)

        # Single pseudo-label supervision: choose one branch by rp_enable.
        pseudo_used = aff_pseudos_wrp if args.rp_enable else aff_pseudos_worp

        segs = F.interpolate(segs, size=pseudo_used.shape[1:], mode='bilinear', align_corners=False)
        seg_loss = get_seg_loss(segs, pseudo_used.type(torch.long), ignore_index=args.ignore_index)
        seg_pred = torch.argmax(segs.detach(), dim=1)

        mask_size = int(args.crop_size // 16)
        attn_mask = get_mask_by_radius(h=mask_size, w=mask_size, radius=args.radius)
        aff_mask = cams_to_affinity_label(seg_pred, mask=attn_mask) if n_iter >= 24000 else cams_to_affinity_label(pseudo_used, mask=attn_mask)

        bsz, n_tokens, n_cls = attr_maps_raw.shape
        token_side = int(n_tokens ** 0.5)
        if token_side * token_side != n_tokens:
            raise ValueError(f"attr_maps_raw token number {n_tokens} is not a square number.")
        attr_maps_2d = attr_maps_raw.permute(0, 2, 1).reshape(bsz, n_cls, token_side, token_side)
        _, diver_pseudo_labels = lam_to_label(attr_maps_2d, cls_labels.cuda(), img_box=None, ignore_mid=False, bkg_thre=args.bkg_thre, high_thre=args.high_thre, low_thre=args.low_thre, ignore_index=args.ignore_index)
        diver_loss, _, _ = get_aff_loss(attn_pred, aff_mask)

        loss = args.w_seg * seg_loss + args.w_diver * diver_loss

        avg_meter.add({
            'loss': loss.item(),
            'seg_loss': seg_loss.item(),
            'diver_loss': diver_loss.item(),
        })
        optim.zero_grad()
        loss.backward()
        optim.step()

        if (n_iter + 1) % args.log_iters == 0:

            delta, eta = cal_eta(time0, n_iter + 1, args.max_iters)
            cur_lr = optim.param_groups[0]['lr']

            if args.local_rank == 0:
                logging.info(
                    "Iter: %d; Elasped: %s; ETA: %s; LR: %.3e; "
                    "loss: %.4f; seg: %.4f; aff: %.4f"
                    % (
                        n_iter + 1,
                        delta,
                        eta,
                        cur_lr,
                        avg_meter.pop('loss'),
                        avg_meter.pop('seg_loss'),
                        avg_meter.pop('diver_loss'),
                    )
                )
                if tb_logger is not None:
                    grid_img1, grid_cam1 = make_grid_image(inputs.detach(), attr_maps_raw.detach(), cls_label=cls_labels.detach())
                    # _, grid_cam_aff = make_grid_image(inputs.detach(), attr_maps_aff_all.detach(), cls_label=cls_labels.detach())
                    grid_pseudo_aff = make_grid_label(aff_pseudos_worp.detach())
                    grid_pseudo_wrp = make_grid_label(aff_pseudos_wrp.detach())
                    grid_pseudo_mid = make_grid_label(diver_pseudo_labels.detach())
                    grid_gts = make_grid_label(labels.detach())
                    grid_seg_pred = make_grid_label(seg_pred)
                    tb_logger.add_image("visual/img1", grid_img1, global_step=global_step)
                    tb_logger.add_image("visual/cam1", grid_cam1, global_step=global_step)
                    # tb_logger.add_image("visual/cam_aff", grid_cam_aff, global_step=global_step)
                    tb_logger.add_image("visual/pseu_aff_wo_rp", grid_pseudo_aff, global_step=global_step)
                    tb_logger.add_image("visual/pseu_aff_rp_fused", grid_pseudo_wrp, global_step=global_step)
                    tb_logger.add_image("visual/pseu_mid", grid_pseudo_mid, global_step=global_step)
                    tb_logger.add_image("visual/seg_gt", grid_gts, global_step=global_step)
                    tb_logger.add_image("visual/seg_pred", grid_seg_pred, global_step=global_step)
    
        
        if (n_iter + 1) % args.eval_iters == 0 and (n_iter + 1) >= 1:
            ckpt_name = os.path.join(args.ckpt_dir, "model_iter_%d.pth" % (n_iter + 1))
            if args.local_rank == 0:
                logging.info('Validating...')
                if args.save_ckpt and (n_iter + 1) >= 2:
                    torch.save(model.state_dict(), ckpt_name)
            tab_results = build_validation(model=model, par=par, val_loader=val_loader)
            if args.local_rank == 0:
                logging.info("\n"+tab_results)

    return True

if __name__ == "__main__":

    args = parser.parse_args()
    timestamp_1 = "{0:%Y-%m}".format(datetime.datetime.now())
    timestamp_2 = "{0:%d-%H-%M-%S}".format(datetime.datetime.now())
    dataset = os.path.basename(args.list_folder)
    exp_tag = f'{dataset}_{args.log_tag}' if 'debug' in args.log_tag  else f'{dataset}_{args.log_tag}_{timestamp_2}'
    args.work_dir = os.path.join(args.work_dir, 'voc', timestamp_1, exp_tag)
    args.ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    args.pred_dir = os.path.join(args.work_dir, "predictions")
    args.tb_dir = os.path.join(args.work_dir, "tensorboards")


    if args.local_rank == 0:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        os.makedirs(args.pred_dir, exist_ok=True)
        os.makedirs(args.tb_dir, exist_ok=True)

        setup_logger(filename=os.path.join(args.work_dir, 'train.log'))
        logging.info('Pytorch version: %s' % torch.__version__)
        logging.info("GPU type: %s"%(torch.cuda.get_device_name(0)))
        logging.info('\nargs: %s' % args)

    ## fix random seed
    setup_seed(args.seed)
    train(args=args)