# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cpu"
        self.eval = False
        self.n_views = 100 
        self.random_init = False
        self.train_split = False
        self._object_path = "object_mask"
        self.num_classes = 200
        self.feature_field_dir = ""
        self.feature_field_variance = 0.05
        self.feature_field_variance_alpha = 2.0
        self.feature_field_min_views = 2
        self.feature_field_matching_threshold = 0.7
        self.feature_field_same_view_matching_threshold = -1.0
        self.use_improved_matching = True
        self.use_multiview_refinement = False
        self.min_consensus_views = 2
        self.filter_mask_ids_by_reliability = False
        self.feature_field_matching_max_view_gap = 10
        self.feature_field_matching_topk_per_mask = 3
        self.feature_field_matching_one_to_one = True
        self.feature_field_use_geometry_matching = True
        self.feature_field_matching_geometry_sample_points = 120000
        self.feature_field_matching_geometry_max_points_per_mask = 2048
        self.feature_field_matching_geometry_weight = 0.35
        self.feature_field_matching_geometry_threshold = 0.05
        self.feature_field_matching_geometry_semantic_floor = 0.60
        self.feature_field_prevent_view_conflicts = True
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        if hasattr(g, 'source_path'):
            g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002

        self.reg3d_interval = 5  
        self.reg3d_k = 5
        self.reg3d_lambda_val = 2
        self.reg3d_max_points = 200000 
        self.reg3d_sample_size = 800 
        self.lambda_semantic = 1.0
        self.lambda_feature_reg = 0.01

        self.normal_reg_interval = 500 
        self.normal_reg_knn = 10 
        self.lambda_normal_reg = 0.05
        self.smoothness_reg_interval = 500  
        self.lambda_smoothness_reg = 0.02
        self.lambda_opacity_prior = 0.01

        self.gradient_accumulation_steps = 1
        self.enable_mixed_precision = False
        self.checkpoint_interval_auto_save = 5000
        # Object-mask label excluded from the identity loss (e.g. 65535 for
        # pixels outside every mask in script/write_object_masks.py outputs).
        # -100 (CrossEntropyLoss default) keeps the original behaviour.
        self.object_ignore_index = -100

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        if cfgfilepath and os.path.exists(cfgfilepath):
            with open(cfgfilepath) as cfg_file:
                print("Config file found: {}".format(cfgfilepath))
                cfgfile_string = cfg_file.read()
        else:
            print("Config file not found. Proceeding with command-line arguments only.")
    except TypeError:
        print("Config file lookup skipped (model_path unset).")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
