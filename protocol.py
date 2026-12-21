import hashlib, json, os, random
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

DATA = {
    'dtd': ('dtd','images','DescribableTextures','DTD',47,1128,1692),
    'caltech101': ('caltech-101','101_ObjectCategories','Caltech101','Caltech101',100,1649,2465),
    'eurosat': ('eurosat','2750','EuroSAT','eurosat',10,5400,8100),
    'oxford_pets': ('oxford_pets','images','OxfordPets','Pets',37,736,3669),
    'ucf101': ('ucf101','UCF-101-midframes','UCF101','UCF101',101,1898,3783),
    'food101': ('food-101','images','Food101','Food101',101,20200,30300)
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@lru_cache(None)
def layout(root,ds):
    folder,images,name,_,c,nv,nt=DATA[ds]
    split=Path(root)/folder/f'split_zhou_{name}.json'
    digest=sha(split)
    if digest!=json.loads(Path(__file__).with_name('splits.json').read_text())[ds]:
        raise ValueError(f'Unexpected split {split}')
    j=json.loads(split.read_bytes())
    seen=set()
    for mode in ('train','val','test'):
        if set(x[1] for x in j[mode])!=set(range(c)):
            raise ValueError(mode)
        for p,y,_ in j[mode]:
            if p in seen or '..' in Path(p).parts or Path(p).is_absolute():
                raise ValueError(f'Invalid or overlapping image {p}')
            seen.add(p)
    if (len(j['val']),len(j['test']))!=(nv,nt):
        raise ValueError(ds)
    return Path(root)/folder/images,j,digest

@lru_cache(maxsize=90)
def support(root,ds,k,seed):
    folder,j,digest=layout(root,ds)
    classes=defaultdict(list)
    for item in j['train']:
        classes[item[1]].append(item)
    rng=random.Random(seed)
    items=[item for group in classes.values() for item in rng.sample(group,k)]
    return dict(paths=[(folder/x[0]).relative_to(root).as_posix() for x in items],
                labels=[x[1] for x in items],val=len(j['val']),test=len(j['test']),split_sha256=digest)

def class_names():
    ds=os.environ['DS']
    _,j,_=layout(os.environ['DATA_ROOT'],ds)
    names={y:c.replace('_',' ') for _,y,c in j['train']}
    return [names[i] for i in range(DATA[ds][4])]

def rows(mode):
    root=os.environ['DATA_ROOT']
    ds=os.environ['DS']
    folder,j,_=layout(root,ds)
    if mode=='train':
        info=support(root,ds,int(os.environ['SHOT']),int(os.environ['SEED']))
        return root,list(zip(info['paths'],info['labels']))
    return str(folder),[(x[0],x[1]) for x in j[mode]]

def bind(dataset):
    from datasets.utils import Datum
    for mode in ('val','test'):
        folder,pairs=rows(mode)
        expected=[(Path(folder)/p,y) for p,y in pairs]
        if [(Path(x.impath),x.label) for x in getattr(dataset,mode)]!=expected:
            raise ValueError(f'Unexpected {mode} set')
    folder,pairs=rows('train')
    names={x.label:x.classname for x in dataset.train_x}
    dataset._train_x=[Datum(impath=str(Path(folder)/p),label=y,classname=names[y]) for p,y in pairs]
    if list(dataset.train_x)!=dataset._train_x:
        raise ValueError('Support binding failed')


def test_order(n, seed):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def test_info(root, ds, seed):
    _, split, digest = layout(root, ds)
    order = test_order(len(split['test']), seed)
    return dict(split_sha256=digest, seed=seed, test=len(order),
                order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest())
