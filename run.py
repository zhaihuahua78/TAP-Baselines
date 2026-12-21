"""Single GPU, serial evaluation. No dependency on the original project checkout."""
import argparse, csv, itertools, json, os, platform, statistics, subprocess, sys, tarfile, time
from pathlib import Path
from protocol import DATA, layout, support, sha, test_info

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
OUT=ROOT/'results'
WORK=ROOT/'work'
BACKBONE='ViT-B/16'
FEW = ['GDA-CLIP', 'ProKeR_CLAP_joint', 'CLAP', 'TIMO-S', 'APE-T', 'DMN']
ZERO = ['TDA', 'ZLaP', 'DPE', 'BoostAdapter', 'ZERO', 'DOTA']
DEFAULT = FEW + ZERO
GROUP = {'GDA-CLIP':'TIMO', 'ProKeR_CLAP_joint':'ProKeR', 'CLAP':'ProKeR',
         'TIMO-S':'TIMO', 'APE-T':'TIMO', 'DMN':'DMN', 'TOGA':'TOGA',
         **{method:'zeroshot' for method in ZERO}}
SHOTS=[1,2,4,8,16]
SEEDS=[1,2,3]

def budgets(method):
    return [0] if method in ZERO else SHOTS

def record(data, method, ds, shot, seed):
    if shot not in budgets(method):
        raise ValueError(f'Invalid budget {method} {shot}')
    return test_info(data,ds,seed) if method in ZERO else support(data,ds,shot,seed)

def record_file(method):
    return 'test.json' if method in ZERO else 'support.json'

def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def verify():
    manifest=ROOT/'manifest.json'
    for f,h in json.loads(manifest.read_text()).items():
        if sha(ROOT/f)!=h:
            raise ValueError(f'Changed source: {f}')
    return sha(manifest)

def lookup(log,tag):
    hits=[line.split()[1:] for line in log.read_text(encoding='utf8',errors='replace').splitlines() if line.startswith(tag+' ')]
    if len(hits)!=1:
        raise ValueError(f'Expected one {tag} in {log}')
    return hits[0]

def identity(method,ds,k,seed,info,version):
    return dict(method=method,dataset=ds,shot=k,seed=seed,backbone=BACKBONE,
                split_sha256=info['split_sha256'],package_sha256=version)

def checked(cell,meta,info):
    p=cell/'result.json'
    if not p.exists():
        return None
    r=json.loads(p.read_bytes())
    if (any(r.get(a)!=b for a,b in meta.items()) or r.get('status')!='completed'
        or json.loads((cell/record_file(meta['method'])).read_bytes())!=info
        or not 0<=r['top1_pct']<=100 or not (cell/'run.log').exists()
        or float(lookup(cell/'run.log','RESULT')[0])!=r['top1_pct']):
        raise ValueError(f'Inconsistent result, inspect {cell}')
    if meta['method'] in ZERO and int(lookup(cell/'run.log','TEST_COUNT')[0]) != info['test']:
        raise ValueError(f'Invalid test count {cell}')
    if meta['method']=='DMN' and list(map(float,lookup(cell/'val.log','SELECT')))!=r['val_selected']:
        raise ValueError(f'Invalid validation weights {cell}')
    return r['top1_pct']

def execute(data,m,ds,k,seed,version):
    info=record(data,m,ds,k,seed)
    meta=identity(m,ds,k,seed,info,version)
    cell=OUT/m/ds/str(k)/str(seed)
    if checked(cell,meta,info) is not None:
        return
    print('Running',m,ds,k,seed,flush=True)
    import torch,yaml
    repo=SRC/GROUP[m]
    task=WORK/GROUP[m]/ds
    job=task/str(k)/str(seed)
    job.mkdir(parents=True,exist_ok=True)
    cell.mkdir(parents=True,exist_ok=True)
    save(cell/record_file(meta['method']),info)
    start=time.monotonic()
    env=dict(os.environ,DATA_ROOT=str(data),TIPADAPTER_DATA=str(data),TIPADAPTER_BACKBONE=BACKBONE,
             METHOD=m,DS=ds,SHOT=str(k),SEED=str(seed),CELL_DIR=str(job),FEATURES=str(task),
             PYTHONPATH=os.pathsep.join(map(str,[ROOT,SRC])),PYTHONUNBUFFERED='1',PYTHONUTF8='1',
             PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',PYTHONHASHSEED=str(seed))
    def call(cmd,name='run.log'):
        logfile=cell/name
        with logfile.open('w',encoding='utf8') as log:
            print('argv',json.dumps(cmd),file=log,flush=True)
            code=subprocess.run([sys.executable,*cmd],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f'Exit {code}, inspect {logfile}')
        return logfile
    selected=[]
    if m in ZERO:
        log=call(['evaluate.py'])
        if int(lookup(log,'TEST_COUNT')[0]) != info['test']:
            raise ValueError('Incomplete test stream')
    elif GROUP[m]=='TIMO':
        cfgpath=repo/'configs'/(ds+'.yaml')
        cfg=yaml.safe_load(cfgpath.read_text(encoding='utf8'))
        if cfg['dataset']!=ds:
            raise ValueError(cfgpath)
        cfg.update(root_path=str(data),backbone=BACKBONE,shots=k,seed=seed)
        config=job/'config.yaml'
        config.write_text(yaml.safe_dump(cfg),encoding='utf8')
        cache=repo/'caches'/BACKBONE/str(seed)/ds
        marker=job/'ready.json'
        required=['common.done','val_f.pt','val_l.pt','test_f.pt','test_l.pt','text_weights_cupl_t_all.pt','text_weights_gpt_t.pt',
                  f'keys_{k}shots.pt',f'values_{k}shots.pt',f'{k}_vecs_f.pt',f'{k}_labels_f.pt']
        if not (marker.exists() and json.loads(marker.read_bytes())==info and all((cache/f).exists() for f in required)):
            call(['extract_features_all.py'],'extract.log')
            if not all((cache/f).exists() for f in required):
                raise RuntimeError(f'Incomplete cache {cache}')
            save(marker,info)
        log=call(['main.py','--config',str(config),'--shot',str(k),'--seed',str(seed)])
        selected=list(map(float,lookup(log,'SELECT')))
    elif m in ('CLAP','ProKeR_CLAP_joint'):
        weights=Path.home()/'.cache'/'clip'
        weights.mkdir(parents=True,exist_ok=True)
        log=call(['main.py','--method',m,'--dataset',ds,'--shots',str(k),'--seeds',str(seed),
                  '--dataset-path',str(data),'--test-path',str(task/'eval'),'--shots-path',str(task/'shots'),
                  '--cache-dir',str(weights),'--hp-selection','tip-adapter','--backbone',BACKBONE])
        path=repo/'configs'/BACKBONE/('configs_'+m.lower())/'hyperparameters.json'
        selected={'fixed':json.loads(path.read_bytes())[str(k)]}
    elif m=='DMN':
        args=['dmn_main.py',str(data),'--test_sets',DATA[ds][3],'--n_shot',str(k),'--use_searched_param','--ft',
              '-a',BACKBONE,'-b','32','--seed',str(seed),'--log',str(job/'dmn')]
        val=call(args+['--dataset_mode','val'],'val.log')
        selected=list(map(float,lookup(val,'SELECT')))
        if len(selected)!=3 or selected[0]!=1 or min(selected)<=0:
            raise ValueError(val)
        env['LOCKED_WEIGHTS']=json.dumps(selected,allow_nan=False)
        log=call(args+['--dataset_mode','test'])
    else:
        cfg=yaml.safe_load((repo/'configs'/f'{ds}.yaml').read_text(encoding='utf8'))
        if cfg['backbone'][0]!=BACKBONE or cfg['dataset']!=ds:
            raise ValueError(ds)
        log=call(['main_v24.py','--config',f'configs/{ds}.yaml','--shots',str(k),'--root_path',str(data),
                  '--wandb_mode','disabled','--num_workers','0','--seed',str(seed)])
        selected={'epoch_zero_based':int(lookup(log,'RESULT')[2])}
    score=float(lookup(log,'RESULT')[0])
    if not 0<=score<=100:
        raise ValueError(score)
    save(cell/'result.json',dict(**meta,top1_pct=score,val_selected=selected,status='completed',
         seconds=round(time.monotonic()-start,2),gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
         cuda=torch.version.cuda,python=platform.python_version()))
    checked(cell,meta,info)

def summary(data,methods,version):
    complete=True
    for m in methods:
        count=0
        folder=OUT/m
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'summary.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['dataset','shot','seed1','seed2','seed3','mean','std_ddof0'])
            for ds,k in itertools.product(DATA,budgets(m)):
                scores=[]
                for seed in SEEDS:
                    info=record(data,m,ds,k,seed)
                    meta=identity(m,ds,k,seed,info,version)
                    scores.append(checked(folder/ds/str(k)/str(seed),meta,info))
                count+=sum(v is not None for v in scores)
                stats=['',''] if None in scores else [statistics.mean(scores),statistics.pstdev(scores)]
                w.writerow([ds,k,*scores,*stats])
        total=len(DATA)*len(budgets(m))*len(SEEDS)
        print(m,f'{count}/{total}',flush=True)
        complete &= count==total
    return complete

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','smoke','run','status','pack'])
    p.add_argument('--data',type=Path,default=ROOT/'DATA')
    scope=p.add_mutually_exclusive_group()
    scope.add_argument('--methods',nargs='+',choices=GROUP)
    scope.add_argument('--suite',choices=['all','few','zero'],default='all')
    p.add_argument('--datasets',nargs='+',choices=DATA,default=list(DATA))
    p.add_argument('--shots',nargs='+',type=int,choices=SHOTS,help='Only applies to few-shot tasks')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    a=p.parse_args()
    if a.methods is None:
        a.methods={'all':DEFAULT,'few':FEW,'zero':ZERO}[a.suite]
    if len(set(a.methods))!=len(a.methods):
        p.error('Duplicate method')
    if a.shots and any(m in ZERO for m in a.methods):
        p.error('Select --suite few or choose few-shot --methods when specifying --shots')
    a.shots=a.shots or SHOTS
    data=a.data.resolve()
    version=verify()
    for ds in a.datasets:
        folder,j,_=layout(data,ds)
        for k in SHOTS:
            if len({tuple(support(data,ds,k,s)['paths']) for s in SEEDS})!=3:
                raise ValueError(ds)
        if a.action=='check':
            for part in ('train','val','test'):
                for path,*_ in j[part]:
                    if not (folder/path).is_file():
                        raise FileNotFoundError(folder/path)
            print(ds,'OK',flush=True)
    if a.action=='check':
        print('Verified package and data',version)
        return
    if a.action in ('run','smoke'):
        import torch, torchvision
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA PyTorch required')
        WORK.mkdir(exist_ok=True)
        stamp=WORK/'version.json'
        key=[version,str(data),str(torch.__version__),str(torchvision.__version__)]
        if stamp.exists() and json.loads(stamp.read_bytes())!=key:
            raise RuntimeError('Use a fresh extraction for a changed environment')
        save(stamp,key)
        if sys.platform!='win32':
            import fcntl
            lock=(ROOT/'queue.lock').open('a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures=[]
        for m in a.methods:
            todo=[('caltech101' if m=='DMN' else 'dtd',budgets(m)[0],1)] if a.action=='smoke' else itertools.product(a.datasets,[0] if m in ZERO else a.shots,a.seeds)
            for ds,k,s in todo:
                try:
                    execute(data,m,ds,k,s,version)
                except Exception as exc:
                    failures.append((m,ds,k,s,str(exc)))
                    print('FAILED',failures[-1],flush=True)
                    break
        summary(data,a.methods,version)
        if failures:
            raise SystemExit(str(failures))
    else:
        ok=summary(data,a.methods,version)
        if a.action=='pack':
            if not ok:
                raise SystemExit('Missing results. Run status before packing.')
            label = 'all' if a.methods==DEFAULT else 'few' if a.methods==FEW else 'zero' if a.methods==ZERO else '_'.join(a.methods)
            target=ROOT/('return_'+label+'.tar.gz')
            with tarfile.open(target,'w:gz') as archive:
                for m in a.methods:
                    archive.add(OUT/m,arcname=m)
                archive.add(ROOT/'manifest.json',arcname='manifest.json')
            print(target)

if __name__=='__main__':
    main()
