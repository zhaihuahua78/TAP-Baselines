"""Adapted from BoostAdapter (runner.py and utils.py). See LICENSE and ../SOURCES.md."""
import math
import torch
import torch.nn.functional as F
import numpy as np
import operator
import copy
import time
from enum import Enum

def get_entropy(loss, clip_weights):
    max_entropy = math.log2(clip_weights.size(1))
    return float(loss / max_entropy)

def get_output_entropy(outputs):
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True)
    return -(logits * torch.exp(logits)).sum(dim=-1)

def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

def select_confident_samples(feat, logits, topTPT):
    batch_entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
    idxTPT = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * topTPT)]
    return feat[idxTPT], logits[idxTPT], idxTPT

def avg_entropy(outputs):
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True)
    avg_logits = logits.logsumexp(dim=0) - np.log(logits.shape[0])
    min_real = torch.finfo(avg_logits.dtype).min
    avg_logits = torch.clamp(avg_logits, min=min_real)
    return -(avg_logits * torch.exp(avg_logits)).sum(dim=-1)

def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = float(correct[: topk].reshape(-1).float().sum(0, keepdim=True).cpu().numpy())
    acc = 100 * acc / target.shape[0]
    return acc

def get_clip_logits(images, clip_model, clip_weights, infer_ori_image=False):
    with torch.no_grad():
        if isinstance(images, list):
            images = torch.cat(images, dim=0).cuda()
        else:
            images = images.cuda()

        image_features = clip_model.encode_image(images)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        clip_logits = 100. * image_features @ clip_weights
        ori_feat = image_features.detach().clone()
        ori_output = clip_logits.detach().clone()

        if image_features.size(0) > 1:
            if infer_ori_image:
                loss = softmax_entropy(clip_logits[:1])
                prob_map = clip_logits[:1].softmax(1)
                pred = int(clip_logits[:1].topk(1, 1, True, True)[1].t()[0])
                return image_features[:1], clip_logits[:1], loss, prob_map, pred, ori_feat, ori_output
            else:
                batch_entropy = softmax_entropy(clip_logits)
                selected_idx = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * 0.1)]
                output = clip_logits[selected_idx]
                image_features = image_features[selected_idx].mean(0).unsqueeze(0)
                clip_logits = output.mean(0).unsqueeze(0)

                loss = avg_entropy(output)
                prob_map = output.softmax(1).mean(0).unsqueeze(0)
                pred = int(output.mean(0).unsqueeze(0).topk(1, 1, True, True)[1].t())
        else:
            loss = softmax_entropy(clip_logits)
            prob_map = clip_logits.softmax(1)
            pred = int(clip_logits.topk(1, 1, True, True)[1].t()[0])

        return image_features, clip_logits, loss, prob_map, pred, ori_feat, ori_output

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)

        return fmtstr.format(**self.__dict__)

class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch, logger):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        logger.info('\t'.join(entries))

    def display_summary(self, logger):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        logger.info(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def update_cache(cache, pred, features_loss, shot_capacity, include_prob_map=False, fifo=True):
    with torch.no_grad():
        item = features_loss if not include_prob_map else features_loss[:2] + [features_loss[2]]
        if pred in cache:
            cache[pred].append(item)
            if fifo:
                if len(cache[pred])>shot_capacity:
                    cache[pred] = cache[pred][1:]
            else:
                cache[pred] = sorted(cache[pred], key=operator.itemgetter(1))
                cache[pred] = cache[pred][:shot_capacity]
        else:
            cache[pred] = [item]

def compute_cache_logits(image_features, cache, alpha, beta, clip_weights, neg_mask_thresholds=None):
    """Compute logits using positive/negative cache."""
    with torch.no_grad():
        cache_keys = []
        cache_values = []
        for class_index in sorted(cache.keys()):
            for item in cache[class_index]:
                cache_keys.append(item[0])
                if neg_mask_thresholds:
                    cache_values.append(item[2])
                else:
                    cache_values.append(class_index)
        if len(cache_keys) == 0:
            return torch.zeros(1)[0]

        cache_keys = torch.cat(cache_keys, dim=0).permute(1, 0)
        if neg_mask_thresholds:
            cache_values = torch.cat(cache_values, dim=0)
            cache_values = (((cache_values > neg_mask_thresholds[0]) & (cache_values < neg_mask_thresholds[1])).type(torch.int8)).cuda().half()
        else:
            cache_values = (F.one_hot(torch.Tensor(cache_values).to(torch.int64), num_classes=clip_weights.size(1))).cuda().half()

        affinity = image_features @ cache_keys
        cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
        return alpha * cache_logits

def run_test_tda(pos_cfg, neg_cfg, loader, clip_model, clip_weights, logger, args, cfg):
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    batch_time = AverageMeter('Time', ':6.3f', Summary.AVERAGE)
    progress = ProgressMeter(
        len(loader),
        [top1],
        prefix='Test: ')

    with torch.no_grad():
        pos_cache, neg_cache, accuracies = {}, {}, []

        pos_enabled, neg_enabled = pos_cfg['enabled'], neg_cfg['enabled']

        if args.mode in ["clip"]:
            pos_enabled = False
            neg_enabled = False

        if pos_enabled:
            pos_params = {k: pos_cfg[k] for k in ['shot_capacity', 'alpha', 'beta']}
        if neg_enabled:
            neg_params = {k: neg_cfg[k] for k in ['shot_capacity', 'alpha', 'beta', 'entropy_threshold', 'mask_threshold']}

        end = time.time()
        for idx, (images, target) in enumerate(loader):
            infer_ori_image = args.datasets in "caltech101/dtd/eurosat/fgvc/food101/oxford_flowers/oxford_pets/stanford_cars/sun397/ucf101/ \
            contrast/jpeg/pixelate/elastic/ \
            defocus/glass/zoom/motion/ \
            saturate/ \
            gaussian/shot/impulse/speckle/ \
            fog/frost/snow/brightness"

            image_features, clip_logits, loss, prob_map, pred, ori_feat, ori_output = get_clip_logits(images, clip_model, clip_weights, infer_ori_image=infer_ori_image)
            target, prop_entropy = target.cuda(), get_entropy(loss, clip_weights)


            if pos_enabled:
                if args.mode in ["tda"]:
                    update_cache(pos_cache, pred, [image_features, loss], pos_params['shot_capacity'], fifo=False)
                else:
                    update_cache(pos_cache, pred, [image_features, loss], pos_params['shot_capacity'], fifo=False)


                if args.mode in ["boostadapter"]:
                    select_feat, select_output, select_idx = select_confident_samples(ori_feat, ori_output, 0.1)
                    select_entropy = get_output_entropy(select_output)

                    cur_pos_cache = copy.deepcopy(pos_cache)
                    for i in range(select_entropy.shape[0]):
                        cur_pred = int(select_output[i].argmax(dim=-1).item())
                        cur_feat = select_feat[i]
                        update_cache(cur_pos_cache, cur_pred, [cur_feat.unsqueeze(0), select_entropy[i].item()], pos_params['shot_capacity'] + cfg['delta'], fifo=False)

            if neg_enabled and neg_params['entropy_threshold']['lower'] < prop_entropy < neg_params['entropy_threshold']['upper']:
                update_cache(neg_cache, pred, [image_features, loss, prob_map], neg_params['shot_capacity'], True)

            final_logits = clip_logits.clone()
            if pos_enabled and pos_cache:
                if args.mode in ["tda"]:
                    final_logits += compute_cache_logits(image_features, pos_cache, pos_params['alpha'], pos_params['beta'], clip_weights)
                elif args.mode in ["boostadapter"]:
                    final_logits += compute_cache_logits(image_features, cur_pos_cache, pos_params['alpha'], pos_params['beta'], clip_weights)

            if neg_enabled and neg_cache:
                final_logits -= compute_cache_logits(image_features, neg_cache, neg_params['alpha'], neg_params['beta'], clip_weights, (neg_params['mask_threshold']['lower'], neg_params['mask_threshold']['upper']))


            acc = cls_acc(final_logits, target)
            accuracies.append(acc)
            end = time.time()

            top1.update(acc, 1)
            batch_time.update(time.time() - end, 1)
            end = time.time()

            if idx % 500 == 0:
                progress.display(idx, logger)
        progress.display_summary(logger)

        return sum(accuracies)/len(accuracies)
