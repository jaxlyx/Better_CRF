"""Installed file-to-annotation command."""
from __future__ import annotations
import argparse
from pathlib import Path
from dataclasses import replace

from .api import Model, default_config
from .data import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="C. elegans head-neuron CRF 2.1")
    parser.add_argument("--version", action="version", version="Better CRF 2.1.1")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resource", type=Path, help="External fitted resource; bundled priors by default")
    parser.add_argument("--config", type=Path, help="JSON overrides merged with the resource's selected config")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--activity", type=Path, help="Native-ROI joined inference activity NPZ")
    parser.add_argument("--type", default="auto", choices=["auto","npz","h5","hdf5","csv","tsv","json"])
    parser.add_argument("--coordinate-frame", choices=["native","AP_DV_LR"])
    parser.add_argument("--registration", default="auto", choices=["auto","anchors","blind"])
    parser.add_argument("--scale-normalization", default="rms", choices=["rms", "none"],
                        help="Match centered RMS spread to the training mean; none retains supplied scale.")
    parser.add_argument("--device", choices=["cpu","cuda","auto"])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive.")
    import torch
    torch.set_num_threads(args.threads)
    cfg=default_config(args.resource)
    if args.config is not None:
        cfg=replace(cfg,**read_json(args.config)).validate()
    if args.device is not None:
        cfg=replace(cfg,device=args.device).validate()
    model=Model(args.resource,cfg)
    frame,_=model.predict_file(args.input,args.output,file_type=args.type,
        anchors=read_json(args.anchors) if args.anchors else None,
        activity_file=args.activity,coordinate_frame=args.coordinate_frame,
        registration=args.registration,scale_normalization=args.scale_normalization)
    print(frame[["roi_id","prediction","score"]].to_string(index=False))
    print("Saved:",args.output.resolve())


if __name__=="__main__":
    main()
