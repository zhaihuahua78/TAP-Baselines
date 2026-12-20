"""APE-T adaptation for the shared ViT-B/16 feature extractor. See README."""
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, cfg, text, labels):
        super().__init__()
        # Scale the RN50 channel budget proportionally to the CLIP embedding width.
        width, classes = text.shape
        count = max(1, round(cfg['training_feat_num'] * width / 1024))
        t = text.float()
        similarity = (t.sum(1).square() - t.square().sum(1)) / (classes * (classes-1))
        a, b = cfg['w_training']
        score = b * t.var(1) - a * similarity
        self.register_buffer('indices', score.topk(count).indices)
        self.register_buffer('labels', labels)
        self.delta = nn.Parameter(t.new_zeros(classes, count))
        self.scale = nn.Parameter(t.new_ones(len(labels), 1))

    def forward(self, keys, values, text):
        shift = torch.zeros_like(text).index_copy(0, self.indices, self.delta.T.to(text.dtype))
        return keys + shift.T[self.labels], values * self.scale.to(values.dtype), text + shift


def logits(images, weights, beta, alpha):
    keys, values, text = weights
    return 100 * images @ text + alpha * (torch.exp(beta * (images @ keys.T - 1)) @ values)


@torch.no_grad()
def select(cfg, images, labels, weights):
    keys, values, text = weights
    base = 100 * images @ text
    affinity = images @ keys.T
    def grid(i):
        n = cfg['search_step'][i]
        return [0.1 + j * (cfg['search_scale'][i] - 0.1) / n for j in range(n)]
    best = -1
    alphas = grid(1)
    for beta in grid(0):
        cache = torch.exp(beta * (affinity - 1)) @ values
        counts = torch.stack([((base + a * cache).argmax(1) == labels).sum() for a in alphas])
        count, index = counts.max(0)
        if int(count) > best:
            best, choice = int(count), (beta, alphas[int(index)])
    return choice


def fit(cfg, model, keys, values, text, val_x, val_y, test_x, test_y):
    from datasets import build_dataset
    from datasets.utils import build_data_loader
    from torchvision import transforms as T
    from protocol import bind
    dataset = build_dataset(cfg['dataset'], cfg['root_path'], cfg['shots'])
    bind(dataset)
    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1), interpolation=T.InterpolationMode.BICUBIC),
                     T.RandomHorizontalFlip(), T.ToTensor(),
                     T.Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
    loader = build_data_loader(data_source=dataset.train_x, batch_size=256,
                               tfm=aug, is_train=True, shuffle=True)
    keys = keys.T.contiguous()
    labels = values.argmax(1)
    if labels.tolist() != [x.label for x in dataset.train_x]:
        raise ValueError('Support cache labels do not match the training set')
    adapter = Residual(cfg, text, labels)
    opt = torch.optim.AdamW(adapter.parameters(), lr=cfg['lr'], eps=cfg['eps'], weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['train_epoch'] * len(loader))
    default = (cfg['init_beta'], cfg['init_alpha'])
    best = -1
    for epoch in range(cfg['train_epoch']):
        for images, target in loader:
            with torch.no_grad():
                x = F.normalize(model.encode_image(images.to(text.device)), dim=1)
            pred = logits(x, adapter(keys, values, text), *default)
            loss = F.cross_entropy(pred.float(), target.to(text.device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Invalid APE-T training loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
        with torch.no_grad():
            current = adapter(keys, values, text)
            correct = int((logits(val_x, current, *default).argmax(1) == val_y).sum())
            if correct > best:
                best, best_epoch, weights = correct, epoch, current
            print('Validation', epoch, correct, len(val_y))
    beta, alpha = select(cfg, val_x, val_y, weights)
    print('SELECT', best_epoch, beta, alpha, len(adapter.indices))
    with torch.no_grad():
        pred = logits(test_x, weights, beta, alpha)
        return 100 * int((pred.argmax(1) == test_y).sum()) / len(test_y)
