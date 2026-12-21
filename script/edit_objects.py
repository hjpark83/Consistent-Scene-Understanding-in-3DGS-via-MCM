#!/usr/bin/env python3
"""
Object-level editing with the 3D object IDs: remove or isolate objects and render every training view.

  python script/edit_objects.py -s data/lerf/figurines -m output/lerf/figurines/depth_aware \
      --ids output/lerf/figurines/depth_aware/consensus/object_ids.npy --mode remove --objects 12 40

IDs come from --ids (e.g. consensus/object_ids.npy) or, by default, the PLY's `mask_id`.
Writes <out_dir>/<view>.png and the edited point_cloud.ply (hidden Gaussians get zero opacity).
"""
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    lp, pp = ModelParams(parser), PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ids", default="", help="Per-Gaussian object IDs (.npy); default: PLY mask_id")
    parser.add_argument("--mode", choices=["remove", "isolate"], required=True)
    parser.add_argument("--objects", type=int, nargs="+", required=True, help="Object IDs to remove / keep")
    parser.add_argument("--out_dir", default="", help="Default: <model>/edits/<mode>_<ids>")
    args = get_combined_args(parser)

    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(lp.extract(args), gaussians, load_iteration=args.iteration, shuffle=False)
    ids = torch.from_numpy(np.load(args.ids)).cuda() if args.ids else gaussians.mask_ids
    if ids.numel() != gaussians.get_xyz.shape[0]:
        raise SystemExit(f"{ids.numel()} IDs for {gaussians.get_xyz.shape[0]} Gaussians")
    selected = torch.isin(ids, torch.tensor(args.objects, device=ids.device))
    hide = selected if args.mode == "remove" else ~selected
    gaussians._opacity[hide] = -1e10

    tag = "_".join(map(str, sorted(args.objects)))
    out = Path(args.out_dir or Path(args.model_path) / "edits" / f"{args.mode}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    gaussians.save_ply(str(out / "point_cloud.ply"))
    background = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device="cuda")
    for view in tqdm(scene.getTrainCameras(), desc=f"{args.mode} {tag}"):
        img = render(view, gaussians, pp.extract(args), background)["render"]
        img = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(out / f"{view.image_name}.png")
    print(f"{int(hide.sum())} of {hide.numel()} Gaussians hidden -> {out}")


if __name__ == "__main__":
    main()
