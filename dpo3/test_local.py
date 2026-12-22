import torch,copy
import experiment as e
from types import SimpleNamespace
from unittest.mock import patch
from transformers import AutoTokenizer
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.emb=torch.nn.Embedding(9,9)
    def forward(self,input_ids,use_cache=False):
        return SimpleNamespace(logits=self.emb(input_ids))
torch.manual_seed(42)
net=Tiny()
a={'input_ids':[1,2,3,4],'prompt_tokens':2}
b={'input_ids':[1,2,5,6],'prompt_tokens':2}
def margin():
    return sum(net.emb.weight.log_softmax(-1)[i,j] for i,j in [(2,3),(3,4)])-sum(net.emb.weight.log_softmax(-1)[i,j] for i,j in [(2,5),(5,6)])
before=margin().item()
e.objective(net,[(a,b)]*10,'dpo')
assert margin().item()>before
e.objective(net,[(a,b)]*10,'sft')
r=e.rows('data/pool.jsonl')
assert len({x['conversation_id'] for x in r})==1600
val={str(x['history']) for x in e.rows('data/full_val.inputs.jsonl')}
assert not any(str(x['history']) in val for x in r)
t=AutoTokenizer.from_pretrained('sft',local_files_only=True)
assert max(e.tokenize_sample(x,t)['total_tokens'] for x in r)<=2048
raw={x['id']:dict(raw_valid_target=True,hit_generation_limit=False) for x in r}
pred={x['id']:dict(x['target']) for x in r}
pred[r[0]['id']]['emotion_label']='joy' if r[0]['target']['emotion_label']!='joy' else 'anger'
pred[r[1]['id']]['user_profile']={k:['fake'] for k in r[1]['target']['user_profile']}
with patch.object(e,'idx',side_effect=[pred,raw,{x['id']:x for x in r}]):
    assert [x['field'] for x in e.candidates()]==['emotion_label','user_profile']
e.report()
print('LOCAL CHECKS PASS')
