"""Lock a score-independent CASMI panel, then evaluate frozen downstream heads."""
import argparse
import json
import torch
from spect_vae.dual_jepa.casmi.transfer import evaluate, prepare_panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--data'); p.add_argument('--library'); p.add_argument('--panel')
    p.add_argument('--output',required=True); p.add_argument('--checkpoint')
    p.add_argument('--route',choices=['fingerprint','spectrum'])
    p.add_argument('--fingerprint-initialization',choices=['jepa','official'],default='jepa')
    p.add_argument('--count',type=int,default=500); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=16); p.add_argument('--device',default='cuda')
    a=p.parse_args(); torch.set_num_threads(2)
    if a.prepare:
        if not a.data or not a.library:p.error('prepare requires --data and --library')
        prepare_panel(a.data,a.library,a.output,a.count)
    else:
        if not a.panel or not a.checkpoint or not a.route:p.error('evaluation requires panel, checkpoint, route')
        print(json.dumps(evaluate(a.panel,a.output,a.checkpoint,a.route,a.device,a.workers,a.batch_size,
                                  fingerprint_initialization=a.fingerprint_initialization)))


if __name__=='__main__':main()
