import torch
from torch import Tensor 
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

import numpy as np
import math

import faiss

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

from datetime import datetime
import argparse
import os
import json
from typing import *
import pickle

from model import init_model
from data_loader import make_dataloader, TwoCropTransform
from loss import CPCCLoss, SupConLoss
from param import init_optim_schedule, adjust_learning_rate, warmup_learning_rate, load_params
from utils import *

import geom.pmath as pmath
from geom import poincare
    
def ood_detection(in_train_features,in_train_labels,in_test_features,out_test_features, project_name, save_dir):

    print("OOD Dataset:", project_name)
    
    out = {'Mahalanobis':{'normalized' : {'fpr95':[],'auroc':[],'aupr':[]}, 'unnormalized' : {'fpr95':[],'auroc':[],'aupr':[]}},
             'SSD':{'normalized' : {'fpr95':[],'auroc':[],'aupr':[]}, 'unnormalized' : {'fpr95':[],'auroc':[],'aupr':[]}},
             'KNN':{'normalized' : {'fpr95':[],'auroc':[],'aupr':[]}, 'unnormalized' : {'fpr95':[],'auroc':[],'aupr':[]}},
          } 

    ftrain = np.copy(in_train_features)
    ftest = np.copy(in_test_features)
    food = np.copy(out_test_features)
    ftrain /= np.linalg.norm(ftrain, axis=-1, keepdims=True) + 1e-10
    ftest /= np.linalg.norm(ftest, axis=-1, keepdims=True) + 1e-10
    food /= np.linalg.norm(food, axis=-1, keepdims=True) + 1e-10

    m, s = np.mean(ftrain, axis=0, keepdims=True), np.std(ftrain, axis=0, keepdims=True)

    ftrain = (ftrain - m) / (s + 1e-10)
    ftest = (ftest - m) / (s + 1e-10)
    food = (food - m) / (s + 1e-10)

    clusters = 1
    fpr95_s, auroc_s, aupr_s = get_eval_results(
            np.copy(in_train_features),
            np.copy(in_test_features),
            np.copy(out_test_features),
            np.copy(in_train_labels),
            clusters,
        )
    print("SSD: FPR95", fpr95_s, "AUROC:", auroc_s, "AUPR:", aupr_s) 
    out['SSD']['unnormalized']['fpr95'].append(fpr95_s)
    out['SSD']['unnormalized']['auroc'].append(auroc_s)
    out['SSD']['unnormalized']['aupr'].append(aupr_s)
    
    clusters = 1
    fpr95_sn, auroc_sn, aupr_sn = get_eval_results(
            np.copy(ftrain),
            np.copy(ftest),
            np.copy(food),
            np.copy(in_train_labels),
            clusters,
        )
    print("Normalized SSD: FPR95", fpr95_sn, "AUROC:", auroc_sn, "AUPR:", aupr_sn)
    out['SSD']['normalized']['fpr95'].append(fpr95_sn)
    out['SSD']['normalized']['auroc'].append(auroc_sn)
    out['SSD']['normalized']['aupr'].append(aupr_sn)

    #if in_dataset_name == 'CIFAR10':
    #    K = 50
    #elif in_dataset_name == 'CIFAR100':
    #    K = 200
    #elif in_dataset_name == 'IMAGENET100':
    
    K = 50
    
    index = faiss.IndexFlatL2(in_train_features.shape[1])
    index.add(in_train_features)
    D, _ = index.search(in_test_features, K)
    in_score = D[:,-1]

    D, _ = index.search(out_test_features,K)
    out_score = D[:,-1]

    auroc_k, aupr_k, fpr_k = get_measures(-in_score, -out_score) 
    print("KNN: FPR95", fpr_k, "AUROC:", auroc_k, "AUPR:", aupr_k)
    out['KNN']['unnormalized']['fpr95'].append(fpr_k)
    out['KNN']['unnormalized']['auroc'].append(auroc_k)
    out['KNN']['unnormalized']['aupr'].append(aupr_k)

    index = faiss.IndexFlatL2(ftrain.shape[1])
    index.add(ftrain)
    D, _ = index.search(ftest, K)
    in_score = D[:,-1]

    D, _ = index.search(food,K)
    out_score = D[:,-1]

    auroc_kn, aupr_kn, fpr_kn = get_measures(-in_score, -out_score) 
    print("Normalized KNN: FPR95", fpr_kn, "AUROC:", auroc_kn, "AUPR:", aupr_kn)
    out['KNN']['normalized']['fpr95'].append(fpr_kn)
    out['KNN']['normalized']['auroc'].append(auroc_kn)
    out['KNN']['normalized']['aupr'].append(aupr_kn)
        
    n_cls = args.n_cls
    classwise_mean, precision = get_mean_prec(torch.tensor(in_train_features), torch.tensor(in_train_labels), n_cls)
    in_score_maha = get_Mahalanobis_score(torch.tensor(in_test_features).to(device), n_cls, classwise_mean, precision, in_dist = True)
    out_score_maha = get_Mahalanobis_score(torch.tensor(out_test_features).to(device), n_cls, classwise_mean, precision, in_dist = False)
    auroc_m, aupr_m, fpr_m = get_measures(-in_score_maha, -out_score_maha) 
    print("Mahalanobis: FPR95", fpr_m, "AUROC:", auroc_m, "AUPR:", aupr_m)
    out['Mahalanobis']['unnormalized']['fpr95'].append(fpr_m)
    out['Mahalanobis']['unnormalized']['auroc'].append(auroc_m)
    out['Mahalanobis']['unnormalized']['aupr'].append(aupr_m)

    n_cls = args.n_cls
    classwise_mean, precision = get_mean_prec(torch.tensor(ftrain), torch.tensor(in_train_labels), n_cls)
    in_score_maha = get_Mahalanobis_score(torch.tensor(ftest).to(device), n_cls, classwise_mean, precision, in_dist = True)
    out_score_maha = get_Mahalanobis_score(torch.tensor(food).to(device), n_cls, classwise_mean, precision, in_dist = False)
    auroc_mn, aupr_mn, fpr_mn = get_measures(-in_score_maha, -out_score_maha) 
    print("Normalized Mahalanobis: FPR95", fpr_mn, "AUROC:", auroc_mn, "AUPR:", aupr_mn)
    out['Mahalanobis']['normalized']['fpr95'].append(fpr_mn)
    out['Mahalanobis']['normalized']['auroc'].append(auroc_mn)
    out['Mahalanobis']['normalized']['aupr'].append(aupr_mn)

    for ood_scores in ['Mahalanobis','SSD','KNN']:
        for n in ['normalized','unnormalized']:
            for metric in ['fpr95','auroc','aupr']:
                out[ood_scores][n][metric] = np.mean(out[ood_scores][n][metric]) 
    
    result[project_name] = out
    with open(save_dir+'/OOD.json', 'w') as fp:
        json.dump(result, fp, indent=4)
    
    return result


def main():
    
   
        ood_detection(seeds, dataset_name, ood_dataset_name, exp_name, num_workers, batch_size)
    
    return

def is_ddp_initialized():
    return torch.distributed.is_initialized()

def is_rank_zero():
    # Check if this is the rank 0 process or if DDP is not initialized (i.e., single GPU/CPU mode)
    if is_ddp_initialized():
        return torch.distributed.get_rank() == 0
    return True


def ddp_setup():
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    
    dist.init_process_group()

    device_id = rank
    device = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id) 

    return device, device_id, rank, world_size

def ddp_cleanup():
    dist.destroy_process_group()

    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/path/to/data", type=str, help='directory that you want to save your experiment results')
    parser.add_argument("--timestamp", required=True, help=r'your unique experiment id, hint: datetime.now().strftime("%m%d%Y%H%M%S")') 
    parser.add_argument("--exp_name", required=True, help='ERM | SupCon')
    parser.add_argument("--dataset", required=True, help='CIFAR100 | CIFAR10 | IMAGENET100')
    parser.add_argument("--model_name", type=str, help='resnet18 | resnet34 | resnet50')
    parser.add_argument("--save_freq", type=int, default=-1)
    
    parser.add_argument("--cpcc", required=True, type=int, help='0/1')
    parser.add_argument("--cpcc_metric", default='poincare', type=str, help='distance metric in CPCC, l2/l1/poincare')
    parser.add_argument("--leaf_only", default=0, type=int, help='0 use all nodes, 1 use leaf nodes')
    parser.add_argument("--lamb",type=float,default=1,help='strength of CPCC regularization')
    parser.add_argument("--center", default=0, type=int, help='normalize batch representation')
    parser.add_argument("--poincare_low_dim_project", type=int, help='0/1')
    parser.add_argument("--poincare_head_dim", type=int, default=512)
    parser.add_argument("--hyp_c",type=float,default=1.0,help='curvature of the poincare ball')
    parser.add_argument("--clip_r",type=float,default=2.3,help='Clipping parameter of the poincare ball')
    parser.add_argument("--train_c",type=bool,default=False,help='Whether or not to train the curvature')
    parser.add_argument("--feature_dim", type=int, help='change feature dimension of encoder')

    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seeds", type=int,default=5)
    
    parser.add_argument('--warm', action='store_true',
                            help='warm-up for large batch training')
    
    parser.add_argument('--temp', type=float, default=0.1,
                        help='temperature for loss function')
    
    parser.add_argument('--normalize', type=int, default=0,
                        help='normalize feat embeddings setting, see comments in loss.py')
    
    parser.set_defaults(bottleneck=True)
    parser.set_defaults(augment=True)

    parser.add_argument("--local-rank", type=int, default=0) # DDP
    parser.add_argument('--encoder_manifold', type=str, choices=['euclidean','poincare'])

    
    args = parser.parse_args()
    timestamp = args.timestamp
    exp_name = args.exp_name
    dataset_name = args.dataset
    cpcc = args.cpcc

    num_workers = args.num_workers
    batch_size = args.batch_size
    seeds = args.seeds
    lamb = args.lamb

    temperature = args.temp

    root = f'{args.root}/hypstructure/{dataset_name}' 
    save_dir = root + '/' + timestamp 
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        os.makedirs(save_dir + '/checkpoints')


    # Check if the script is running in a DDP environment
    if 'WORLD_SIZE' in os.environ:
        # Assuming DDP is initialized outside this function if required
        world_size = int(os.environ.get('WORLD_SIZE',0))
        args.world_size = world_size
        if world_size > 1:  # More than one process implies DDP
            local_rank = int(os.getenv('LOCAL_RANK', 0))
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            rank = int(os.environ['RANK'])
            args.rank = rank
            print(f"Running in DDP mode on device: {device}, rank: {rank}/{world_size}")
    else:
        # Default to single GPU/CPU training
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Running in single GPU/CPU mode on device: {device}")
    
    main()
