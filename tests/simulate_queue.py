import tempfile,shutil,sys,os,tarfile,csv
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch
source=Path(__file__).resolve().parents[1]
data=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else source/'DATA'
with tempfile.TemporaryDirectory() as tmp:
    pkg=Path(tmp)/'simulation'
    pkg.mkdir()
    for f in ['run.py','manifest.json','protocol.py','splits.json','requirements.txt']:
        shutil.copyfile(source/f,pkg/f)
    shutil.copytree(source/'src',pkg/'src',ignore=shutil.ignore_patterns('caches','__pycache__'))
    sys.path.insert(0,str(pkg))
    import run
    v=run.verify()
    pair=['APE-T','DMN']
    assert all(run.DEFAULT.count(m)==1 for m in pair)
    assert not {'APE','DMN-TF'} & set(run.DEFAULT)
    def fake(args,cwd,env,stdout,**kwargs):
        if args[1]=='evaluate.py':
            assert env['SHOT']=='0' and env['METHOD'] in run.ZERO
            print('TEST_COUNT',run.DATA[env['DS']][-1],file=stdout)
            print('RESULT',50+int(env['SEED']),file=stdout)
        elif args[1]=='extract_features_all.py':
            c=cwd/'caches'/run.BACKBONE/env['SEED']/env['DS']
            c.mkdir(parents=True,exist_ok=True)
            k=env['SHOT']
            for n in ['common.done','test_f.pt','val_f.pt','test_l.pt','val_l.pt','text_weights_cupl_t_all.pt','text_weights_gpt_t.pt',f'keys_{k}shots.pt',f'values_{k}shots.pt',f'{k}_vecs_f.pt',f'{k}_labels_f.pt']:
                (c/n).touch()
        elif '--dataset_mode' in args:
            assert '--ft' in args
            if args[-1]=='val':print('SELECT 1 2 3',file=stdout)
            else:
                assert env['LOCKED_WEIGHTS']=='[1.0, 2.0, 3.0]'
                print('RESULT 56',file=stdout)
        else:
            if env['METHOD']=='APE-T':
                assert cwd.name=='TIMO' and args[1]=='main.py'
                print('SELECT 0 1 2 256\nRESULT',50+int(env['SEED']),file=stdout)
                return SimpleNamespace(returncode=0)
            print('SELECT 2 3\nRESULT 50 epoch_zero_based 4',file=stdout)
        return SimpleNamespace(returncode=0)
    with patch.object(torch.cuda,'get_device_name',return_value='mock'),patch.object(run.subprocess,'run',side_effect=fake) as mock:
        for m in run.GROUP:
            run.execute(data,m,'dtd',run.budgets(m)[0],1,v)
            n=mock.call_count
            run.execute(data,m,'dtd',run.budgets(m)[0],1,v)
            assert mock.call_count==n
        assert not run.summary(data,run.DEFAULT,v)
        with patch.object(run.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            try:run.execute(data,'GDA-CLIP','dtd',1,2,v)
            except RuntimeError:pass
            else:raise AssertionError
        assert not (run.OUT/'GDA-CLIP/dtd/1/2/result.json').exists()
        import contextlib,io
        # Exercise the documented two-method CLI without touching real results.
        import torchvision
        def run_pair(action):
            sys.argv=['run.py',action,'--data',str(data),'--methods',*pair]
            run.main()
        with patch.object(torch.cuda,'is_available',return_value=True),contextlib.redirect_stdout(io.StringIO()):
            run_pair('smoke')
            run_pair('run')
            calls=mock.call_count
            run_pair('run')
            assert mock.call_count==calls
            run_pair('status')
            run_pair('pack')
        with tarfile.open(pkg/'return_APE-T_DMN.tar.gz') as archive:
            names=archive.getnames()
            for method in pair:
                assert sum(n.startswith(method+'/') and n.endswith('/result.json') for n in names)==90
                with (run.OUT/method/'summary.csv').open(newline='') as stream:
                    rows=list(csv.DictReader(stream))
                assert len(rows)==30
                expected=(2/3)**0.5 if method=='APE-T' else 0
                assert all(abs(float(row['std_ddof0'])-expected)<1e-10 for row in rows)
            assert sum(n.endswith('/val.log') for n in names)==90
        print('PASS: APE-T + fine-tuned DMN, 180 results, resume, three-seed summaries and pack')
        with contextlib.redirect_stdout(io.StringIO()):
            for ds in run.DATA:
                for k in run.SHOTS:
                    for seed in run.SEEDS:
                        run.execute(data,'GDA-CLIP',ds,k,seed,v)
        sys.argv=['run.py','pack','--data',str(data),'--methods','GDA-CLIP']
        run.main()
        assert (pkg/'return_GDA-CLIP.tar.gz').exists()
        with patch.object(torch.cuda,'is_available',return_value=True),contextlib.redirect_stdout(io.StringIO()):
            for suite,total in [('zero',108),('all',648)]:
                for action in ['smoke','run','run','status','pack']:
                    sys.argv=['run.py',action,'--data',str(data),'--suite',suite]
                    n=mock.call_count
                    run.main()
                    if action=='run' and run.summary(data,run.ZERO if suite=='zero' else run.DEFAULT,v):
                        calls=mock.call_count
                        run.main()
                        assert mock.call_count==calls
                with tarfile.open(pkg/f'return_{suite}.tar.gz') as archive:
                    names=archive.getnames()
                    assert sum(n.endswith('/result.json') for n in names)==total
                    assert sum(n.endswith('/test.json') for n in names)==108
        print('PASS: 108 zero-shot and 648 combined records')
        log=run.OUT/'ZERO/dtd/0/1/run.log'
        log.write_text('TEST_COUNT 1\nRESULT 51\n')
        try:run.summary(data,['ZERO'],v)
        except ValueError:pass
        else:raise AssertionError
        (run.OUT/'GDA-CLIP/dtd/1/2/support.json').write_text('{}')
        try:run.summary(data,['GDA-CLIP'],v)
        except ValueError:pass
        else:raise AssertionError
    print('PASS: simulated backend, resume, missing, failure, pack, wrong support')

