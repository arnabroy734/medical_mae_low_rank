import torch
import models_vit
from util.datasets import build_dataset_chest_xray
import argparse
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import warnings
warnings.filterwarnings('ignore')

def load_vit_model(path: str, n_class: int, global_pool: True, model: str):
    checkpoint = torch.load(path, weights_only=False)
    pretrained_dict = checkpoint['model']
    model = models_vit.__dict__[model](
        num_classes=n_class,
        global_pool=global_pool
    )
    heads = []
    for key in pretrained_dict.keys():
        if 'head' in key and 'weight' in key:
            heads.append(key)
    new_head = []
    dim = model.head.in_features
    for key in heads[:-1]:
        if 'weight' in key:
            new_head.append(torch.nn.Linear(in_features=dim, out_features=dim))
            new_head.append(torch.nn.Identity())
    new_head.append(torch.nn.Identity())
    model.head = torch.nn.Sequential(*new_head)

    msg = model.load_state_dict(pretrained_dict, strict=False)
    print(msg)
    return model

def plot_effective_rank(
        model: torch.nn.Module,
        matrix: str, # feature or gram
        loader: DataLoader,
        gpu_id: int = 0,
        depth=None
    ):
    model.to(f'cuda:{gpu_id}')
    F = []
    with torch.no_grad():
        for X,y in loader:
            X = X.to(f'cuda:{gpu_id}')
            f = model(X)
            F.append(f.cpu().numpy())
    F = np.vstack(F)
    if matrix == 'feature':
        _,S,_ = np.linalg.svd(F)
    else:
        _,S,_ = np.linalg.svd(F@F.T)

    S = S.flatten()/np.sum(S.flatten())
    rank = -S*np.log(S)
    rank = np.sum(rank)
    if depth == None:
        plt.plot(S, label=f'w/o depth-effc-rank-{rank:0.2f}')
        plt.legend()
    else:
        plt.plot(S, label=f'depth-{depth}-effc-rank-{rank:0.2f}')
        plt.legend()
    plt.yscale('log')
    plt.ylabel(f'normalised singular values of {matrix} matrix')
    return rank

def analyse_rank(
    dataset_name: str,
    n_class: int,
    model_paths : list[str],
    depths: list[int],
    modelname: str,
    matrix: str,
    savename: str
):
    args = argparse.Namespace(
        dataset=dataset_name,
        build_timm_transform=False,
        input_size=224,
        data_path='data_splits/chexpert/chestexpert/',
        valid_list='data_splits/chexpert/chestexpert/valid.csv',
        train_list='data_splits/chexpert/chestexpert/train.csv',
        color_jitter=False,
        aa='rand-m6-mstd0.5-inc1',
        reprob=False,
        remode=False,
        recount=False,
        nb_classes=n_class,
        global_pool=True,
        log_dir = 'logs/'
)
    if dataset_name == 'chexpert':
        ds = build_dataset_chest_xray(split='valid', args=args)
    else:
        pass

    loader = DataLoader(ds, batch_size=64, num_workers=10)
    for path, d in zip(model_paths, depths):
        model = load_vit_model(path=path, n_class=n_class, global_pool=True, model=modelname)
        if d == 0:
            plot_effective_rank(model, matrix, loader, depth=None)
        else:
            plot_effective_rank(model, matrix, loader, 0, depth=d)
    Path.mkdir(Path.cwd()/'logs', parents=True, exist_ok=True)
    plt.savefig(Path.cwd()/f'logs/{savename}.png')
    plt.show()



            
            

