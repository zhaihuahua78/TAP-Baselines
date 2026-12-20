import tempfile,shutil,sys,os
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
    def fake(args,cwd,env,stdout,**kwargs):
        if args[1]=='extract_features_all.py':
            c=cwd/'caches'/run.BACKBONE/env['SEED']/env['DS']
            c.mkdir(parents=True,exist_ok=True)
            for n in ['common.done','test_f.pt','val_f.pt','test_l.pt','val_l.pt','text_weights_cupl_t_all.pt','text_weights_gpt_t.pt','keys_1shots.pt','values_1shots.pt','1_vecs_f.pt','1_labels_f.pt']:
                (c/n).touch()
        elif '--dataset_mode' in args:
            assert '--ft' in args
            if args[-1]=='val':print('SELECT 1 2 3',file=stdout)
            else:
                assert env['LOCKED_WEIGHTS']=='[1.0, 2.0, 3.0]'
                print('RESULT 56',file=stdout)
        else:
            print('SELECT 2 3\nRESULT 50 epoch_zero_based 4',file=stdout)
        return SimpleNamespace(returncode=0)
    with patch.object(torch.cuda,'get_device_name',return_value='mock'),patch.object(run.subprocess,'run',side_effect=fake) as mock:
        for m in run.GROUP:
            run.execute(data,m,'dtd',1,1,v)
            n=mock.call_count
            run.execute(data,m,'dtd',1,1,v)
            assert mock.call_count==n
        assert not run.summary(data,run.DEFAULT,v)
        with patch.object(run.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            try:run.execute(data,'GDA','dtd',1,2,v)
            except RuntimeError:pass
            else:raise AssertionError
        assert not (run.OUT/'GDA/dtd/1/2/result.json').exists()
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):
            for ds in run.DATA:
                for k in run.SHOTS:
                    for seed in run.SEEDS:
                        run.execute(data,'GDA',ds,k,seed,v)
        sys.argv=['run.py','pack','--data',str(data),'--methods','GDA']
        run.main()
        assert (pkg/'return_GDA.tar.gz').exists()
        (run.OUT/'GDA/dtd/1/2/support.json').write_text('{}')
        try:run.summary(data,['GDA'],v)
        except ValueError:pass
        else:raise AssertionError
    print('PASS: simulated backend, resume, missing, failure, pack, wrong support')

