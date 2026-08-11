"""
Multi-GPU training with PyTorch DistributedDataParallel (DDP).

Launch with torchrun:
    torchrun --nproc_per_node=<NUM_GPUS> squeeze/train_multi_gpu.py --config config.yml

Or with a specific node/port:
    torchrun --nproc_per_node=4 --master_port=29500 squeeze/train_multi_gpu.py --config config.yml
"""

import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as transforms
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from models import ResNet18, ResNet50, ResNet101


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_dist():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


def cleanup_dist():
    dist.destroy_process_group()


def is_main_process():
    return dist.get_rank() == 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_checkpoint(state, is_best, output_dir, filename='checkpoint.pth.tar'):
    path = os.path.join(output_dir, filename)
    torch.save(state, path)
    if is_best:
        shutil.copyfile(path, os.path.join(output_dir, 'model_best.pth.tar'))


def compute_snapshot_epochs(total_epochs: int, num_snapshots: int) -> set:
    if num_snapshots <= 0:
        return set()
    indices = np.linspace(0, total_epochs - 1, num_snapshots)
    return set(int(round(i)) for i in indices)


def save_snapshot(model, epoch: int, snapshot_dir: str, model_name: str = 'model'):
    os.makedirs(snapshot_dir, exist_ok=True)
    path = os.path.join(snapshot_dir, f'{model_name}_ep{epoch:04d}.pth')
    # Unwrap DDP before saving
    state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save({'state_dict': state_dict}, path)
    print(f"[Snapshot] Saved {path}")


def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


# ---------------------------------------------------------------------------
# CutMix
# ---------------------------------------------------------------------------

def cutmix_data(images, targets, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    rand_index = torch.randperm(batch_size, device=images.device)

    targets_a = targets
    targets_b = targets[rand_index]

    _, _, H, W = images.shape
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)

    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    images = images.clone()
    images[:, :, y1:y2, x1:x2] = images[rand_index, :, y1:y2, x1:x2]

    lam = 1.0 - (x2 - x1) * (y2 - y1) / (W * H)
    return images, targets_a, targets_b, lam


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATASET_STATS = {
    'cifar100': {
        'mean': [0.5071, 0.4867, 0.4408],
        'std':  [0.2675, 0.2565, 0.2761],
        'num_classes': 100,
        'input_size': 32,
    },
    'tiny_imagenet': {
        'mean': [0.485, 0.456, 0.406],
        'std':  [0.229, 0.224, 0.225],
        'num_classes': 200,
        'input_size': 64,
    },
    'imagenet1k': {
        'mean': [0.485, 0.456, 0.406],
        'std':  [0.229, 0.224, 0.225],
        'num_classes': 1000,
        'input_size': 224,
    },
    'imagenet-nette': {
        'mean': [0.485, 0.456, 0.406],
        'std':  [0.229, 0.224, 0.225],
        'num_classes': 10,
        'input_size': 224,
    },
    'imagewoof': {
        'mean': [0.485, 0.456, 0.406],
        'std':  [0.229, 0.224, 0.225],
        'num_classes': 10,
        'input_size': 224,
    },
}


def build_loaders(cfg, world_size, rank):
    dataset_name = cfg['dataset_name']
    stats = DATASET_STATS[dataset_name]
    input_size = cfg.get('input_size', stats['input_size'])
    aug_mode = cfg.get('aug_mode', 'rrc')

    normalize = transforms.Normalize(mean=stats['mean'], std=stats['std'])

    if aug_mode == 'randomcrop':
        if input_size > 64:
            resize_size = int(input_size * 256 / 224)
            train_transform = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            train_transform = transforms.Compose([
                transforms.RandomCrop(size=input_size, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
    else:  # 'rrc' or 'rrc_cutmix'
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                size=input_size,
                scale=(cfg.get('min_scale', 0.08), cfg.get('max_scale', 1.0)),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

    val_transform = transforms.Compose([
        transforms.Resize(int(input_size * 256 / 224)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_dataset = ImageFolder(root=cfg['train_dir'], transform=train_transform)
    val_dataset   = ImageFolder(root=cfg['val_dir'],   transform=val_transform)

    # Each GPU sees a non-overlapping shard of the data each epoch.
    # shuffle=False because DistributedSampler handles shuffling via set_epoch().
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
    )

    # batch_size in config is the *per-GPU* batch size.
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        sampler=train_sampler,
        num_workers=cfg['workers'],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg['batch_size'] * 2,
        sampler=val_sampler,
        num_workers=cfg['workers'],
        pin_memory=True,
    )
    return train_loader, val_loader, stats, train_sampler


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(cfg, num_classes, input_size, local_rank):
    name = cfg['model']
    small = input_size <= 64

    if name == 'ResNet18':
        model = ResNet18(num_classes) if small else tv_models.resnet18(weights=None)
    elif name == 'ResNet50':
        model = ResNet50(num_classes) if small else tv_models.resnet50(weights=None)
    elif name == 'ResNet101':
        model = ResNet101(num_classes) if small else tv_models.resnet101(weights=None)
    elif name == 'ResNeXt101':
        model = tv_models.resnext101_32x8d(weights=None)
    elif name == 'MobileNetV2':
        model = tv_models.mobilenet_v2(weights=None)
    elif name == 'ShuffleNetV2':
        model = tv_models.shufflenet_v2_x1_0(weights=None)
    elif name == 'DenseNet121':
        model = tv_models.densenet121(weights=None)
    else:
        raise ValueError(f"Unsupported model: {name}")

    if not small and name in ('ResNet18', 'ResNet50', 'ResNet101', 'ResNeXt101') and num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    if name == 'MobileNetV2' and num_classes != 1000:
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    if name == 'ShuffleNetV2' and num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    if name == 'DenseNet121' and num_classes != 1000:
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    # Optional: convert BatchNorm to SyncBatchNorm for better accuracy across GPUs
    if cfg.get('sync_bn', False):
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model = model.cuda(local_rank)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    return model


# ---------------------------------------------------------------------------
# Train / Validate
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, epoch,
                    cutmix_prob=0.0, cutmix_alpha=1.0, print_freq=100):
    losses = AverageMeter()
    top1   = AverageMeter()
    top5   = AverageMeter()

    model.train()
    t0 = time.time()

    for i, (images, targets) in enumerate(loader):
        images  = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        if cutmix_prob > 0.0 and np.random.rand() < cutmix_prob:
            images, targets_a, targets_b, lam = cutmix_data(images, targets, alpha=cutmix_alpha)
            output = model(images)
            loss = lam * criterion(output, targets_a) + (1.0 - lam) * criterion(output, targets_b)
        else:
            output = model(images)
            loss   = criterion(output, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        prec1, prec5 = accuracy(output, targets, topk=(1, 5))
        n = images.size(0)
        losses.update(loss.item(), n)
        top1.update(prec1.item(), n)
        top5.update(prec5.item(), n)

        if is_main_process() and (i + 1) % print_freq == 0:
            print(
                f"TRAIN Epoch {epoch} [{i+1}/{len(loader)}]  "
                f"loss={losses.avg:.4f}  "
                f"top1={top1.avg:.2f}%  "
                f"top5={top5.avg:.2f}%  "
                f"time={time.time()-t0:.1f}s",
                flush=True,
            )

    if is_main_process():
        print(
            f"TRAIN Epoch {epoch} done: "
            f"loss={losses.avg:.4f}  "
            f"top1={top1.avg:.2f}%  "
            f"top5={top5.avg:.2f}%  "
            f"time={time.time()-t0:.1f}s"
        )
    return losses.avg, top1.avg


@torch.no_grad()
def validate(model, loader, criterion, epoch):
    losses = AverageMeter()
    top1   = AverageMeter()
    top5   = AverageMeter()

    model.eval()
    t0 = time.time()

    for images, targets in loader:
        images  = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        output = model(images)
        loss   = criterion(output, targets)

        prec1, prec5 = accuracy(output, targets, topk=(1, 5))
        n = images.size(0)
        losses.update(loss.item(), n)
        top1.update(prec1.item(), n)
        top5.update(prec5.item(), n)

    # Aggregate metrics across all ranks
    for meter in (losses, top1, top5):
        t = torch.tensor([meter.sum, meter.count], dtype=torch.float64, device='cuda')
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        meter.sum, meter.count = t[0].item(), t[1].item()
        meter.avg = meter.sum / meter.count

    if is_main_process():
        print(
            f"VAL   Epoch {epoch}: "
            f"loss={losses.avg:.4f}  "
            f"top1={top1.avg:.2f}%  "
            f"top5={top5.avg:.2f}%  "
            f"time={time.time()-t0:.1f}s"
        )
    return top1.avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path, num_snapshots_override=None, snapshot_epochs_override=None):
    local_rank, rank, world_size = setup_dist()

    cfg = load_config(config_path)

    if is_main_process():
        os.makedirs(cfg['output_dir'], exist_ok=True)
        aug_mode = cfg.get('aug_mode', 'rrc')
        print(f"aug_mode: {aug_mode}")
        print(f"World size: {world_size}  (per-GPU batch: {cfg['batch_size']}, "
              f"effective batch: {cfg['batch_size'] * world_size})")

    dist.barrier()  # wait for rank 0 to create output_dir

    train_loader, val_loader, stats, train_sampler = build_loaders(cfg, world_size, rank)
    num_classes = cfg.get('num_classes', stats['num_classes'])
    input_size  = cfg.get('input_size',  stats['input_size'])

    model = build_model(cfg, num_classes, input_size, local_rank)
    criterion = nn.CrossEntropyLoss().cuda(local_rank)

    # Scale LR linearly with world_size (linear scaling rule).
    # If you prefer to keep the same LR regardless, set lr_scale: false in config.
    base_lr = float(cfg['lr'])
    if cfg.get('lr_scale', True):
        lr = base_lr * world_size
    else:
        lr = base_lr
    weight_decay = float(cfg.get('weight_decay', 1e-4))

    if cfg.get('optimizer', 'adamw') == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(cfg.get('momentum', 0.9)),
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    epochs = cfg['epochs']
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=cfg.get('eta_min', 0.0),
    )

    cutmix_prob  = float(cfg.get('cutmix_prob',  0.0))
    cutmix_alpha = float(cfg.get('cutmix_alpha', 1.0))
    if is_main_process() and cfg.get('aug_mode', 'rrc') == 'rrc_cutmix':
        print(f"CutMix: prob={cutmix_prob}  alpha={cutmix_alpha}")

    # Resume
    start_epoch = 0
    best_acc1   = 0.0
    ckpt_path   = os.path.join(cfg['output_dir'], 'checkpoint.pth.tar')
    if cfg.get('resume', False) and os.path.isfile(ckpt_path):
        # Load on CPU first to avoid GPU memory spikes on rank 0
        ckpt = torch.load(ckpt_path, map_location='cpu')
        # DDP wraps the model; state_dict keys may or may not have 'module.' prefix
        state_dict = ckpt['state_dict']
        if not any(k.startswith('module.') for k in state_dict):
            state_dict = {f'module.{k}': v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch']
        best_acc1   = ckpt['best_acc1']
        if is_main_process():
            print(f"Resumed from epoch {start_epoch}, best_acc1={best_acc1:.2f}%")

    val_freq = cfg.get('val_freq', 10)

    # ---- snapshot schedule (rank 0 only) ----
    if snapshot_epochs_override is not None:
        snapshot_epochs = set(e - 1 for e in snapshot_epochs_override)
        if is_main_process():
            print(f"[Snapshot] Explicit snapshots at epochs: {sorted(snapshot_epochs_override)}")
    else:
        num_snapshots = num_snapshots_override if num_snapshots_override is not None \
            else cfg.get('num_snapshots', 0)
        snapshot_epochs = compute_snapshot_epochs(epochs, num_snapshots)
        if is_main_process() and snapshot_epochs:
            print(f"[Snapshot] {num_snapshots} snapshots at epochs: "
                  f"{sorted(e + 1 for e in snapshot_epochs)}")
    snapshot_dir = os.path.join(cfg['output_dir'], 'snapshots')

    for epoch in range(start_epoch, epochs):
        # Required so each GPU sees a different random shard each epoch
        train_sampler.set_epoch(epoch)

        train_one_epoch(model, train_loader, optimizer, criterion, epoch,
                        cutmix_prob=cutmix_prob, cutmix_alpha=cutmix_alpha,
                        print_freq=cfg.get('print_freq', 100))

        if epoch % val_freq == 0 or epoch == epochs - 1:
            top1 = validate(model, val_loader, criterion, epoch)
        else:
            top1 = 0.0

        scheduler.step()

        if is_main_process():
            is_best   = top1 > best_acc1
            best_acc1 = max(top1, best_acc1)

            # Save state_dict without DDP 'module.' wrapper for portability
            save_checkpoint(
                {
                    'epoch':      epoch + 1,
                    'state_dict': model.module.state_dict(),
                    'best_acc1':  best_acc1,
                    'optimizer':  optimizer.state_dict(),
                    'scheduler':  scheduler.state_dict(),
                },
                is_best,
                cfg['output_dir'],
            )

            if epoch in snapshot_epochs:
                save_snapshot(model, epoch + 1, snapshot_dir, model_name=cfg['model'])

        dist.barrier()  # keep all ranks in sync before the next epoch

    if is_main_process():
        print(f"\nTraining done. Best top-1: {best_acc1:.2f}%")

    cleanup_dist()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yml',
                        help='Path to YAML config file')
    parser.add_argument('--num-snapshots', type=int, default=None,
                        help='Number of epoch snapshots to save (evenly spaced; '
                             'overrides num_snapshots in config)')
    parser.add_argument('--snapshot-epochs', type=int, nargs='+', default=None,
                        help='Explicit 1-based epoch numbers at which to save snapshots '
                             '(overrides --num-snapshots). E.g. --snapshot-epochs 100 150 200')
    args = parser.parse_args()
    main(args.config,
         num_snapshots_override=args.num_snapshots,
         snapshot_epochs_override=args.snapshot_epochs)
