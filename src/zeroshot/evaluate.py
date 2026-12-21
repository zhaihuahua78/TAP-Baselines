"""Run a single test stream in a fresh process, without labelled supports."""
import json
import logging
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

import clip
from protocol import DATA, class_names, rows, test_order
from zeroshot.ZERO.model import TEMPLATES, vote

ROOT = Path(__file__).resolve().parent
PROMPTS = {
    'caltech101': ['itap of a {}.', 'a bad photo of the {}.', 'a origami {}.',
                   'a photo of the large {}.', 'a {} in a video game.',
                   'art of the {}.', 'a photo of the small {}.'],
    'dtd': ['{} texture.'],
    'eurosat': ['a centered satellite photo of {}.'],
    'food101': ['a photo of {}, a type of food.'],
    'oxford_pets': ['a photo of a {}, a type of pet.'],
    'ucf101': ['a photo of a person doing {}.'],
}


class TestImages(torch.utils.data.Dataset):
    def __init__(self, transform, multi, seed):
        folder, pairs = rows('test')
        self.files = [(Path(folder)/pairs[i][0], pairs[i][1]) for i in test_order(len(pairs), seed)]
        self.count = 0
        self.transform = transform
        self.augment = transforms.Compose([transforms.RandomResizedCrop(224),
                                             transforms.RandomHorizontalFlip(), transform]) if multi else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path, label = self.files[i]
        with Image.open(path) as f:
            image = f.convert('RGB')
        x = self.transform(image)
        if self.augment is not None:
            x = [x] + [self.augment(image) for _ in range(63)]
        self.count += 1
        return x, label


@torch.no_grad()
def classifier(model, method, ds):
    patterns = PROMPTS[ds]
    if method == 'ZERO':
        patterns = TEMPLATES
    elif method == 'ZLaP' and ds == 'caltech101':
        patterns = ['a photo of a {}.']
    extra = json.loads((ROOT/'DPE'/f'{ds}.json').read_bytes()) if method == 'DPE' else {}
    vectors = []
    for label in class_names():
        label = label.replace('_', ' ')
        prompts = [p.format(label) for p in patterns]
        if method == 'DPE':
            prompts.extend(extra[label])
        z = model.encode_text(clip.tokenize(prompts).cuda())
        vectors.append(F.normalize(F.normalize(z, dim=1).mean(0), dim=0))
    return torch.stack(vectors, dim=1)


def evaluate(method, ds, seed, model, transform):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    data = TestImages(transform, method in ('ZERO','BoostAdapter'), seed)
    if len(data) != DATA[ds][-1]:
        raise ValueError('Unexpected test size')
    loader = torch.utils.data.DataLoader(data, batch_size=64 if method=='ZLaP' else 1,
                                         shuffle=False, num_workers=0)
    result = score(method, ds, seed, model, loader, data)
    if data.count != len(data):
        raise ValueError('Incomplete test stream')
    print('TEST_COUNT', data.count)
    return result


def score(method, ds, seed, model, loader, data):
    weights = classifier(model, method, ds)
    logger = logging.getLogger(method)
    if method == 'ZERO':
        correct = 0
        with torch.no_grad():
            for views, label in tqdm(loader):
                x = F.normalize(model.encode_image(torch.cat(views).cuda()), dim=1)
                pred = vote(x @ weights, model.logit_scale.exp())
                correct += int(pred.item() == label.item())
        return 100*correct/len(data)
    if method == 'ZLaP':
        from zeroshot.ZLaP.model import predict
        images, labels = [], []
        with torch.no_grad():
            for x, y in tqdm(loader):
                images.append(model.encode_image(x.cuda()).float())
                labels.extend(y.tolist())
        pred = predict(F.normalize(torch.cat(images), dim=1), F.normalize(weights.T.float(), dim=1))
        return 100*float(np.mean(pred == np.asarray(labels)))

    cfg = yaml.safe_load((ROOT/method/f'{ds}.yaml').read_bytes())
    if method == 'TDA':
        from zeroshot.TDA.model import run_test_tda
        return run_test_tda(cfg['positive'], cfg['negative'], loader, model, weights)
    if method == 'DPE':
        from zeroshot.DPE.model import run_test_dpe
        return run_test_dpe(cfg['positive'], cfg['learning_rate'], loader, model, weights, ds)
    if method == 'BoostAdapter':
        from zeroshot.BoostAdapter.model import run_test_tda
        args = SimpleNamespace(mode='boostadapter', datasets=ds)
        return run_test_tda(cfg['positive'], cfg['negative'], loader, model, weights, logger, args, cfg)
    if method == 'DOTA':
        from zeroshot.DOTA.model import DOTA, run_test_dota, setup_seeds
        setup_seeds(seed)
        state = DOTA(cfg, *weights.shape, torch.full(weights.shape, 0.001)).eval()
        return run_test_dota(cfg, loader, model, weights, state, logger)['overall_fusion_accuracy']
    raise ValueError(method)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    method, ds, seed = os.environ['METHOD'], os.environ['DS'], int(os.environ['SEED'])
    if os.environ['SHOT'] != '0':
        raise ValueError('Expected zero-shot protocol')
    model, transform = clip.load('ViT-B/16', device='cuda')
    model.eval().requires_grad_(False)
    print('Zero-shot', method, ds, seed, 'test images', DATA[ds][-1])
    accuracy = float(evaluate(method, ds, seed, model, transform))
    print('RESULT', accuracy)
