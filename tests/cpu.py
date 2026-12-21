"""Run from repository root. Synthetic tensors exercise computation, never write metrics."""
from pathlib import Path
import os
import sys
import torch
import contextlib
import io

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/'src'/'ProKeR'),str(root/'src')]
import run
from trainers import ProKeR_CLAP_joint, CLAP
from trainers.proker_clap import ProKeR_CLAP_Head, RBF_Kernel
from torch.nn import functional as F

torch.manual_seed(17)
torch.set_num_threads(1)
assert run.DEFAULT == run.FEW + run.ZERO
assert run.ZERO == ['TDA','ZLaP','DPE','BoostAdapter','ZERO','DOTA']
assert run.FEW == ['GDA-CLIP','ProKeR_CLAP_joint','CLAP','TIMO-S','APE-T','DMN']
run.verify()
os.chdir(root/'src'/'ProKeR')
x = F.normalize(torch.randn(100,16))
y = torch.arange(100)%10
text = x[:10].T
for method in (CLAP,ProKeR_CLAP_joint):
    with contextlib.redirect_stderr(io.StringIO()):
        output = method(x,y,x[:20],y[:20],x[20:30],text,'dtd',1,1,'tip-adapter','ViT-B/16')
    assert output.shape == (10,10) and torch.isfinite(output).all()
    print(method.__name__,'OK')
kernel = lambda z: RBF_Kernel(z,x,3)
K = kernel(x)
head = ProKeR_CLAP_Head(text.T,kernel,K,0.05,x,y)
alpha = torch.linalg.solve(20*K+torch.eye(len(x)),head.labels-x@text)
expected = (x@text + K@alpha)*head.logit_scale.exp()
torch.testing.assert_close(head(x), expected,atol=0.001,rtol=0.001)
print('Joint kernel solve OK')
sys.path[1] = str(root/'src'/'TIMO')
del sys.modules['utils']
from ape_train import Residual, select, logits
from utils import image_guide_text_search
from models import TIMO
from unittest.mock import patch
cfg=dict(training_feat_num=700,w_training=[.2,.8],search_step=[4,3],search_scale=[3,2],dataset='dtd')
a=Residual(cfg,text,y)
values=F.one_hot(y,10).float()
weights=a(x,values,text)
assert torch.equal(weights[0],x)
F.cross_entropy(logits(x,weights,1,3),y).backward()
assert torch.isfinite(a.delta.grad).all() and torch.isfinite(a.scale.grad).all()
b,c=select(cfg,x,y,weights)
assert torch.isfinite(logits(x,weights,b,c)).all()
print('APE-T forward, backward and validation OK')
prompts=F.normalize(torch.randn(10,8,16),dim=-1)
guided,matching=image_guide_text_search(cfg,prompts,x,y,text.T)
# CPU stand-in only for the original implementation's explicit device transfers.
with patch.object(torch.Tensor,'cuda',lambda self,*args,**kw:self):
    score=TIMO(cfg,x,y,x,y,guided,prompts,matching,vecs_labels=(x,y),grid_search=True,n_quick_search=10)
assert 0<=score<=100
print('TIMO-S selection OK')

# Verify the trained DMN state can be restored without the evaluation memory.
from types import SimpleNamespace
sys.path[1] = str(root/'src'/'DMN')
for name in list(sys.modules):
    if name.split('.')[0] in {'clip','utils'}:
        del sys.modules[name]
from dmn_main import DualMem
args=SimpleNamespace(shared_param=False, mapping='bias', position='all', indice=torch.arange(16))
model=SimpleNamespace(image_feature_memory=x.view(10,10,16),text_feat=text.T, fixed_global_feat=x.view(10,10,16),
                      image_features_global=x[:10], logit_scale=torch.tensor(1.))
head=DualMem(args,feat_dim=16,class_num=10)
opt=torch.optim.AdamW(head.parameters(),lr=0.001)
def predict(net):
    return net.get_image_pred_fewshot_global(model,True,True)+net.get_text_prediction(model,True,True)
F.cross_entropy(predict(head), y[:10]).backward()
opt.step()
fresh=DualMem(args,feat_dim=16,class_num=10)
fresh.load_state_dict(head.state_dict())
torch.testing.assert_close(predict(fresh),predict(head))
print('DMN fine-tuning and restore OK')


sys.path.insert(0,str(run.SRC))
from zeroshot.ZERO.model import vote
from zeroshot.ZLaP.model import predict
assert vote(torch.tensor([[0.,1.]]*64),100.).item()==1
assert predict(torch.eye(3),torch.eye(3)).tolist()==[0,1,2]
print('PASS: ZERO voting and ZLaP propagation')
