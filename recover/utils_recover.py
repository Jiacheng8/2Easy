import torch.nn as nn
import numpy as np
import torch
from torch import distributed
import glob
import random
import os
import sys
import torchvision.models as models
import torch.optim as optim

# get the directory of the current file
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from models import *
import cv2

def format_int_to_str(number):
    return "{:05}".format(number)


def get_second_idx(all_idx, exclude_idx):
    remaining_idx = [i for i in all_idx if i != exclude_idx]
    sample_idx = random.choice(remaining_idx)
    return sample_idx


def distributed_is_initialized():
    if distributed.is_available():
        if distributed.is_initialized():
            return True
    return False


def lr_policy(lr_fn):
    def _alr(optimizer, iteration, epoch):
        lr = lr_fn(iteration, epoch)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    return _alr


def lr_cosine_policy(base_lr, warmup_length, epochs):
    def _lr_fn(iteration, epoch):
        if epoch < warmup_length:
            lr = base_lr * (epoch + 1) / warmup_length
        else:
            e = epoch - warmup_length
            es = epochs - warmup_length
            lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
        return lr

    return lr_policy(_lr_fn)


def beta_policy(mom_fn):
    def _alr(optimizer, iteration, epoch, param, indx):
        mom = mom_fn(iteration, epoch)
        for param_group in optimizer.param_groups:
            param_group[param][indx] = mom

    return _alr


def mom_cosine_policy(base_beta, warmup_length, epochs):
    def _beta_fn(iteration, epoch):
        if epoch < warmup_length:
            beta = base_beta * (epoch + 1) / warmup_length
        else:
            beta = base_beta
        return beta

    return beta_policy(_beta_fn)


def clip(image_tensor, args, use_fp16=False):
    '''
    adjust the input based on mean and variance
    '''
    if use_fp16:
        mean = np.array(args.mean_norm, dtype=np.float16)
        std = np.array(args.std_norm, dtype=np.float16)
    else:
        mean = np.array(args.mean_norm)
        std = np.array(args.std_norm)
    for c in range(3):
        m, s = mean[c], std[c]
        image_tensor[:, c] = torch.clamp(image_tensor[:, c], -m/s, (1 - m)/s)
    return image_tensor


def denormalize(image_tensor, args, use_fp16=False):
    if use_fp16:
        mean = np.array(args.mean_norm, dtype=np.float16)
        std = np.array(args.std_norm, dtype=np.float16)
    else:
        mean = np.array(args.mean_norm)
        std = np.array(args.std_norm)

    for c in range(3):
        m, s = mean[c], std[c]
        image_tensor[:, c] = torch.clamp(image_tensor[:, c] * s + m, 0, 1)

    return image_tensor


class BNFeatureHook():
    def __init__(self, module, target_mean=None, target_var=None):
        # External target stats; None means use module.running_mean / running_var
        self.module = module
        self.target_mean = target_mean
        self.target_var  = target_var
        self.feature_enabled = True
        self.timing_enabled = False
        self._timing_events = []
        self.input_var = None
        self.r_feature = None
        self.batch_mean = None
        self.batch_var = None
        self.running_mean = None
        self.running_var = None
        self.hook = None
        self._hook_registered = False
        self.enable()

    def set_target(self, target_mean, target_var):
        """Dynamically update the BN target stats used in r_feature computation.

        Call before the forward pass each iteration.
        Pass (None, None) to revert to the module's own running stats.
        """
        self.target_mean = target_mean
        self.target_var  = target_var

    def hook_fn(self, module, input, output):
        if not self.feature_enabled:
            self.r_feature = None
            self.batch_mean = None
            self.batch_var = None
            self.running_mean = None
            self.running_var = None
            return

        if self.timing_enabled and input[0].is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_event = None
            end_event = None

        x = input[0]
        self.input_var = None
        var, mean = torch.var_mean(x, [0, 2, 3], unbiased=False)

        t_mean = module.running_mean.data if self.target_mean is None else self.target_mean
        t_var  = module.running_var.data  if self.target_var  is None else self.target_var
        self.batch_mean = mean
        self.batch_var = var
        self.running_mean = t_mean
        self.running_var = t_var
        self.r_feature = torch.norm(t_var - var, 2) + torch.norm(t_mean - mean, 2)

        if start_event is not None:
            end_event.record()
            self._timing_events.append((start_event, end_event))

    def reset_timing(self):
        self._timing_events.clear()

    def consume_timing_ms(self):
        total_ms = 0.0
        for start_event, end_event in self._timing_events:
            end_event.synchronize()
            total_ms += start_event.elapsed_time(end_event)
        self._timing_events.clear()
        return total_ms

    def enable(self):
        if self._hook_registered:
            return
        self.hook = self.module.register_forward_hook(self.hook_fn)
        self._hook_registered = True

    def disable(self):
        if not self._hook_registered:
            return
        self.hook.remove()
        self.hook = None
        self._hook_registered = False
        self.input_var = None
        self.r_feature = None
        self.batch_mean = None
        self.batch_var = None
        self.running_mean = None
        self.running_var = None

    def close(self):
        self.disable()


def get_image_prior_losses(inputs_jit):
    diff1 = inputs_jit[:, :, :, :-1] - inputs_jit[:, :, :, 1:]
    diff2 = inputs_jit[:, :, :-1, :] - inputs_jit[:, :, 1:, :]
    diff3 = inputs_jit[:, :, 1:, :-1] - inputs_jit[:, :, :-1, 1:]
    diff4 = inputs_jit[:, :, :-1, :-1] - inputs_jit[:, :, 1:, 1:]

    loss_var_l2 = torch.norm(diff1) + torch.norm(diff2) + torch.norm(diff3) + torch.norm(diff4)
    loss_var_l1 = (diff1.abs() / 255.0).mean() + (diff2.abs() / 255.0).mean() + (
            diff3.abs() / 255.0).mean() + (diff4.abs() / 255.0).mean()
    loss_var_l1 = loss_var_l1 * 255.0

    return loss_var_l1, loss_var_l2


def load_model(model, num_classes):
    if model == 'ResNet18':
        net = ResNet18(num_classes)
    elif model == 'ResNet50':
        net = ResNet50(num_classes)
    elif model == 'ResNet101':
        net = ResNet101(num_classes)
    elif model in ('Densenet121', 'DenseNet121'):
        net = DenseNet121(num_classes)
    elif model in ('Densenet169', 'DenseNet169'):
        net = DenseNet169(num_classes)
    elif model in ('Densenet201', 'DenseNet201'):
        net = DenseNet201(num_classes)
    elif model in ('Densenet161', 'DenseNet161'):
        net = DenseNet161(num_classes)
    elif model == 'MobileNetV2':
        net = MobileNetV2(num_classes)
    elif model == 'ShuffleNetV2':
        net = ShuffleNetV2(net_size=1,ncls=num_classes)
    elif model == 'ShuffleNetV2_0_5':
        net = ShuffleNetV2(net_size=0.5,ncls=num_classes)
    elif model == 'ConvNetW128':
        net =  net = conv.ConvNet(channel=3, num_classes=num_classes, net_width=128, net_depth=3, net_act='relu', net_norm='instancenorm', net_pooling='avgpooling', im_size=(64,64))
    else:
        raise ValueError('Model not supported')
    return net


# Evaluate the model
def evaluate_loader(model, criterion, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
    acc = correct / total
    loss = total_loss / len(dataloader)
    return acc, loss


def load_verifier_model(chosen_name,args):
    model_path = args.verifier_weight_path
    model = load_model(chosen_name,args.ncls)
    state_dict = torch.load(model_path,weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model
    
    
def normalize(image,args):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    image = image.astype(np.float32) / 255.0

    mean = args.mean_norm
    std = args.std_norm

    normalized_image = (image - mean) / std
    return normalized_image


def initialize_patch_data(start_label_idx, end_label_idx, args, num_call):
    if args.store_initialised_images:
        initialisation_dir = os.path.join(args.initialisation_dir, args.exp_name, f'call_{num_call}', f'{start_label_idx}_to_{end_label_idx}')
        os.makedirs(initialisation_dir, exist_ok=True)
        print(f"Initialisation dir: {initialisation_dir}")
    # Load pre-made patches
    patch_dir = os.path.join(args.patch_dir, args.patch_diff)
    
    all_images = []
    # Load the patches

    for i in range(start_label_idx, end_label_idx):
        current_class_name = format_int_to_str(i)
        current_class_dir = os.path.join(patch_dir, current_class_name)
        curr_file_name = os.path.join(current_class_dir, f'class{current_class_name}_id{"{:05}".format(num_call)}.jpg')
        final_img = normalize(cv2.imread(curr_file_name),args)
        final_img_display = cv2.imread(curr_file_name)
        
    
        # save the img to the initialisation dir to show the quality of the patches
        # you can comment this line if you don't want to see the quality
        if args.store_initialised_images:
            new_img_file = os.path.join(initialisation_dir, f'{str(i)}.jpg')
            cv2.imwrite(new_img_file, final_img_display)
        # append the final image to the list
        all_images.append(final_img)
    
    # change the list to a numpy array
    initialised_data = np.array(all_images)
    initialised_data = np.transpose(initialised_data, (0, 3, 1, 2))  # Now shape is (N, C, H, W)
    N, C, _, _= initialised_data.shape
    init_input_size = args.input_size_lis[0]
    # Downsample if needed
    if init_input_size != args.input_size:
        downsampled_data = np.zeros((N, C, init_input_size, init_input_size), dtype=np.float32)
        for i in range(N):
            for j in range(C):
                downsampled_data[i, j] = cv2.resize(initialised_data[i, j], (init_input_size, init_input_size), interpolation=cv2.INTER_LINEAR)
        print("Downsampled the data")
    else:
        downsampled_data = initialised_data
    # convert the data to tensor
    patch_data = torch.tensor(downsampled_data, dtype=torch.float, device="cuda",requires_grad=True)
    init_data = torch.tensor(initialised_data, dtype=torch.float, device="cuda")
    return patch_data, init_data


def load_recover_model(recover_model_name_list, args, device):
    all_recover_model_list = []
    BN_hooks = []
    weight_list = []
    for curr_recover_model_name in recover_model_name_list:
        if args.pretrained_model_type == 'offline':
            arch = os.path.splitext(os.path.basename(curr_recover_model_name))[0].split('_')[0]
            if args.dataset_name == 'imagewoof' or args.dataset_name == 'imagenet-nette':
                # code for imagenet100
                if arch == 'ResNet18':
                    curr_recover_model = models.resnet18(weights=None)
                    curr_recover_model.fc = nn.Linear(curr_recover_model.fc.in_features, args.ncls)
                elif arch == 'ResNet50':
                    curr_recover_model = models.resnet50(weights=None)
                    curr_recover_model.fc = nn.Linear(curr_recover_model.fc.in_features, args.ncls)
                elif arch in ('Densenet121', 'DenseNet121'):
                    curr_recover_model = models.densenet121(weights=None)
                    in_features = curr_recover_model.classifier.in_features
                    curr_recover_model.classifier = torch.nn.Linear(in_features, args.ncls)
                elif arch == 'MobileNetV2':
                    curr_recover_model = models.mobilenet_v2(weights=None)
                    in_features = curr_recover_model.classifier[-1].in_features
                    curr_recover_model.classifier[-1] = torch.nn.Linear(in_features, args.ncls)
                elif arch == 'AlexNet':
                    curr_recover_model = models.alexnet(weights=None)
                    curr_recover_model.classifier[-1] = torch.nn.Linear(curr_recover_model.classifier[-1].in_features, args.ncls)
                elif arch == 'ShuffleNetV2':
                    curr_recover_model = models.shufflenet_v2_x1_0(weights=None)
                    curr_recover_model.fc = nn.Linear(curr_recover_model.fc.in_features, args.ncls)
                else:
                    raise ValueError('Model not supported')
                state_dict = torch.load(curr_recover_model_name, weights_only=True)
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                curr_recover_model.load_state_dict(state_dict)
            elif args.dataset_name=='imagenet1k':
                if arch == 'ResNet18':
                    curr_recover_model = models.resnet18(weights=None)
                elif arch == 'ResNet50':
                    curr_recover_model = models.resnet50(weights=None)
                elif arch in ('Densenet121', 'DenseNet121'):
                    curr_recover_model = models.densenet121(weights=None)
                elif arch == 'MobileNetV2':
                    curr_recover_model = models.mobilenet_v2(weights=None)
                elif arch == 'ShuffleNetV2':
                    curr_recover_model = models.shufflenet_v2_x1_0(weights=None)
                elif arch == 'ResNeXt101':
                    curr_recover_model = models.resnext101_32x8d(weights=None)
                else:
                    raise ValueError('Model not supported')
                state_dict = torch.load(curr_recover_model_name, weights_only=True)
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                curr_recover_model.load_state_dict(state_dict)
            # load process for cifar100, cifar10, and tinyimagenet
            else:
                arch = os.path.splitext(os.path.basename(curr_recover_model_name))[0].split('_ep')[0]
                curr_recover_model = load_model(arch, args.ncls)
                state_dict = torch.load(curr_recover_model_name, weights_only=True)
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                curr_recover_model.load_state_dict(state_dict)
        # online model loading for imagenet1k
        else:
            curr_recover_model = load_online_model(curr_recover_model_name, args)
        curr_recover_model = curr_recover_model.to(device)
        
        # freeze the compare model
        curr_recover_model.eval()
        for p in curr_recover_model.parameters():
            p.requires_grad = False
        all_recover_model_list.append(curr_recover_model)
        
        # Process BN features
        curr_BN_hook = []
        for module in curr_recover_model.modules():
            if isinstance(module, nn.BatchNorm2d):
                curr_BN_hook.append(BNFeatureHook(module))
        BN_hooks.append(curr_BN_hook)
    
    return all_recover_model_list, BN_hooks, weight_list


def load_online_model(model_name, args):
    if args.dataset_name == 'imagenet1k':
        if model_name == 'MobileNetV2':
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        elif model_name == 'ResNet18':
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif model_name == 'ResNet50':
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif model_name == 'Densenet121':
            model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        elif model_name == 'EfficientNet':
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        elif model_name == 'ShuffleNetV2':
            model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        elif model_name == 'AlexNet':
            model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        elif model_name == 'ResNeXt101':
            model = models.resnext101_32x8d(weights=models.ResNeXt101_32X8D_Weights.IMAGENET1K_V2)
        else:
            raise ValueError(f"Model {model_name} is not supported")
    else:
        raise NotImplementedError(f"Online model loading for {args.dataset_name} is not supported yet")

    return model

# utils_recover.py
class FeatureExtractor(nn.Module):
    def __init__(self, model, arch_name: str):
        super().__init__()
        self.model = model
        self.arch_name = arch_name.lower()
        self._feat = None
        self._hook = None
        self._register_hook()

    def _register_hook(self):
    # Most robust: hook the input of the LAST nn.Linear in the model.
        last_linear = None
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                last_linear = module

        if last_linear is None:
            raise ValueError("FeatureExtractor: cannot find any nn.Linear layer to hook. "
                            "Please specify a hook layer manually.")

        def hook_fn(module, inp, out):
        # inp[0] is the feature tensor going into the classifier
            self._feat = inp[0]

        self._hook = last_linear.register_forward_hook(hook_fn)

    

        
    @torch.no_grad()
    def forward_feat(self, x):
        self._feat = None
        _ = self.model(x)
        return self._feat

# utils_recover.py
def list_patch_paths_for_class(args, class_id: int, max_pool: int):
    patch_dir = os.path.join(args.patch_dir, args.patch_diff)
    cls = format_int_to_str(class_id)
    cls_dir = os.path.join(patch_dir, cls)

    paths = []
    # assume files exist as class{cls}_idxxxxx.jpg
    # simplest: iterate 0..max_pool-1 and check exists
    for pid in range(max_pool):
        p = os.path.join(cls_dir, f"class{cls}_id{pid:05d}.jpg")
        if os.path.exists(p):
            paths.append(p)
    return paths

# utils_recover.py
@torch.no_grad()
def build_anchor_pool(args, device, feat_extractor, max_pool=200):
    """
    returns:
      pool_imgs[c] : Tensor [Nc, 3, H, W] on device (normalized)
      pool_feats[c]: Tensor [Nc, D] on device (normalized)
      pool_comp[c] : Tensor [Nc] (optional)
    """
    pool_imgs, pool_feats, pool_comp = {}, {}, {}
    for c in range(args.ncls):
        paths = list_patch_paths_for_class(args, c, max_pool)
        imgs = []
        for p in paths:
            img = cv2.imread(p)  # BGR
            img = normalize(img, args)  # your existing normalize() -> float HWC RGB? (跟你当前一致就行)
            imgs.append(img)
        if len(imgs) == 0:
            continue
        arr = np.array(imgs)                   # [N, H, W, C]
        arr = np.transpose(arr, (0, 3, 1, 2))   # [N, C, H, W]
        x = torch.tensor(arr, dtype=torch.float, device=device)

        # resize to a canonical size for features (use args.input_size or first stage size)
        canon = args.input_size_lis[0]
        if x.shape[-1] != canon:
            x = F.interpolate(x, size=(canon, canon), mode="bilinear", align_corners=False)

        feats = feat_extractor.forward_feat(x)
        feats = F.normalize(feats, dim=1)

        pool_imgs[c] = x
        pool_feats[c] = feats

        # optional complexity (see below)
    return pool_imgs, pool_feats

# utils_recover.py
@torch.no_grad()
def retrieve_anchor_fit_only(args, device, feat_extractor, inputs, targets, pool_imgs, pool_feats):
    """
    inputs: Tensor [B,3,H,W] (current stage size)
    targets: Tensor [B]
    returns anchor_imgs: Tensor [B,3,H,W] (same size as inputs)
    """
    H = inputs.shape[-1]
    x = inputs
    canon = args.input_size_lis[0]
    if H != canon:
        x = F.interpolate(x, size=(canon, canon), mode="bilinear", align_corners=False)

    q = feat_extractor.forward_feat(x)
    q = F.normalize(q, dim=1)

    anchors = []
    for i in range(inputs.shape[0]):
        c = int(targets[i].item())
        feats = pool_feats[c]     # [Nc, D]
        imgs  = pool_imgs[c]      # [Nc, 3, canon, canon]
        # squared L2 distance
        d2 = torch.sum((feats - q[i:i+1])**2, dim=1)  # [Nc]
        idx = torch.argmin(d2).item()
        a = imgs[idx:idx+1]
        if canon != H:
            a = F.interpolate(a, size=(H, H), mode="bilinear", align_corners=False)
        anchors.append(a)
    return torch.cat(anchors, dim=0)

def build_anchor_pool_from_patchdir(args, device, feat_extractor, max_pool_per_class=200, canon_size=32):
    return build_anchor_pool(args=args, device=device, feat_extractor=feat_extractor,
                             max_pool_per_class=max_pool_per_class, canon_size=canon_size)
    
# ---- RETA compatibility wrapper ----
# ---- RETA compatibility wrapper (fixed) ----
def build_anchor_pool_from_patchdir(args, device, feat_extractor, max_pool_per_class=200, canon_size=32, **kwargs):
    """
    Compatibility wrapper for recover_RETA.py.

    Your repo's build_anchor_pool() appears to accept only 3-4 positional args:
      build_anchor_pool(args, device, feat_extractor[, pool_size])

    So we only pass pool_size and ignore canon_size here.
    If you want canon_size behavior, we can later extend build_anchor_pool itself.
    """
    if "build_anchor_pool" not in globals():
        raise AttributeError("utils_recover.py has no build_anchor_pool; please implement pool builder.")

    fn = globals()["build_anchor_pool"]

    # First try keyword pool_size / max_pool_per_class
    try:
        return fn(args=args, device=device, feat_extractor=feat_extractor, pool_size=max_pool_per_class, **kwargs)
    except TypeError:
        pass
    try:
        return fn(args=args, device=device, feat_extractor=feat_extractor, max_pool_per_class=max_pool_per_class, **kwargs)
    except TypeError:
        pass
    try:
        return fn(args=args, device=device, feat_extractor=feat_extractor, max_pool=max_pool_per_class, **kwargs)
    except TypeError:
        pass

    # Then try positional with 4th arg as pool size
    try:
        return fn(args, device, feat_extractor, max_pool_per_class)
    except TypeError:
        pass

    # Finally try minimal 3-arg version
    try:
        return fn(args, device, feat_extractor)
    except TypeError as e:
        raise TypeError(
            "build_anchor_pool_from_patchdir failed: build_anchor_pool signature is unexpected. "
            "Please print inspect.signature(build_anchor_pool) and update wrapper."
        ) from e
