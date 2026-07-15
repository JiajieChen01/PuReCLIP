from model.model_excel import ExCEL_model

def build_network(args):

    model = ExCEL_model(
                        clip_model=args.model, embedding_dim=args.embedding_dim, in_channels=args.in_channels, \
                        dataset_name=args.dataset_name, \
                        num_classes=args.num_classes, num_atrr_clusters=args.num_attri,
                        json_file=getattr(args, 'attr_json', './attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json'),
                        img_size=args.crop_size, mode=args.train_set, device='cuda',
                        purify_enable=getattr(args, 'purify_enable', True),
                        purify_method=getattr(args, 'purify_method', 'SOM'),
                        purify_topk=getattr(args, 'purify_topk', 10),
                        lof_neighbors=getattr(args, 'lof_neighbors', 30),
                        lof_contamination=getattr(args, 'lof_contamination', 0.05),
                        sfp_attn_layer_idx=getattr(args, 'sfp_attn_layer_idx', -1))
    param_groups = model.get_param_groups()

    return model, param_groups