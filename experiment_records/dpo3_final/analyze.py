"""Run next to the archive, with numpy installed."""
import tarfile,json,hashlib,csv,os
from collections import Counter
from pathlib import Path
import numpy as np
os.chdir(Path(__file__).resolve().parent)
out=Path('分析结果');out.mkdir(exist_ok=True)
def write(name,r):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(r)
a=Path('dpo3_final_experiment.tar.gz')
sha=lambda x:hashlib.sha256(x).hexdigest()
assert sha(a.read_bytes())==Path(str(a)+'.sha256').read_text().split()[0]
t=tarfile.open(a)
def raw(n):return t.extractfile(n).read()
def rows(n):return list(map(json.loads,raw(n).splitlines()))
def idx(n):
 r=rows(n);d={x['id']:x for x in r};assert len(d)==len(r);return d
def check(x,y):assert abs(x-y)<1e-10,(x,y)
truth=idx('data/full_val.answers.jsonl');ids=list(truth);N=len(ids);assert N==2354
def emo(d):return np.array([d[i]['emotion_label'] for i in ids])
y=emo(truth);labels=sorted(set(y));assert len(labels)==16
meta=Path('val_groups.json')
if not meta.exists():
 m=next(Path('../../submission').glob('AI*ln7/evidence/report_records/work_cloud/data/prepared/mapping.jsonl'))
 meta.write_text(json.dumps({x['id']:x['sources'][0]['conversation_id'] for x in map(json.loads,m.open(encoding='utf8')) if x['split']=='val'}))
groups=json.loads(meta.read_text());g,z=np.unique([groups[i] for i in ids],return_inverse=True)
print('clusters',len(g))
prof=[['模型','画像','精确率','召回率','Micro F1','完全匹配率','参考标签数','预测标签数','TP','FP','FN']]
cl=[['模型','情绪','参考数','预测数','正确数','精确率','召回率','F1']]
summary=[['模型','正确数','Accuracy','Macro F1','原始合规率','性格F1','兴趣F1','风格F1']]
scores=[];preds=[]
for name,prefix in zip(['Base','原SFT','继续SFT','DPO'],['data/base_','data/full_all_','val_sft/','val_dpo/']):
 d=idx(prefix+'submission.jsonl');assert d.keys()==truth.keys()
 m=json.loads(raw(prefix+'local_metrics.json'))
 assert sha(raw(prefix+'submission.jsonl'))==m['submission_sha256'] and sha(raw('data/full_val.answers.jsonl'))==m['answers_sha256']
 if prefix.startswith('val'):
  rr=idx(prefix+'raw_outputs.jsonl');assert rr.keys()==truth.keys()
  check(sum(r['raw_valid_target'] for r in rr.values())/N,m['raw_valid_target_rate'])
 p=emo(d);preds.append(p);ok=y==p;v=[np.ones(N),ok];f=[]
 for l in labels:
  gold=y==l;pred=p==l;tp=gold&pred;den=gold.astype(int)+pred
  f.append(2*tp.sum()/den.sum());check(f[-1],m['emotion_per_class'][l]['f1'])
  cl.append([name,l,gold.sum(),pred.sum(),tp.sum(),tp.sum()/max(1,pred.sum()),tp.sum()/gold.sum(),f[-1]])
  v.extend([tp,den])
 check(ok.mean(),m['emotion_accuracy']);check(np.mean(f),m['emotion_macro_f1'])
 line=[name,ok.sum(),ok.mean(),np.mean(f),m['raw_valid_target_rate']]
 for k in ('personality_traits','interests','style'):
  pairs=[(set(truth[i]['user_profile'][k]),set(d[i]['user_profile'][k])) for i in ids]
  u,b,h,exact=np.array([(len(x),len(j),len(x&j),x==j) for x,j in pairs]).T
  U,B,H=u.sum(),b.sum(),h.sum();mf=2*H/(U+B)
  check(mf,m['profile'][k]['micro_f1']);check(exact.mean(),m['profile'][k]['exact_match'])
  prof.append([name,k,H/max(B,1),H/U,mf,exact.mean(),U,B,H,B-H,U-H]);line.append(mf);v.extend([h,u+b])
 summary.append(line);scores.append(np.stack([np.bincount(z,weights=c) for c in v],axis=1))
write('模型对照',summary);write('分类指标',cl);write('画像拆解',prof)
for row in prof[4:]:print(row[0],row[1],*[round(float(x),4) for x in row[2:]])
s,p=preds[2:];fix=(s!=y)&(p==y);bad=(s==y)&(p!=y)
assert set(ids[i] for i in np.where(fix|bad)[0])==set(idx('changed.jsonl'))
diff=[['情绪','样本数','继续SFT预测数','DPO预测数','改对','改错','净增正确','继续SFT的F1','DPO的F1']]
for l in labels:
 c=[row for row in cl if row[1]==l];r=[l,int(sum(y==l)),int(sum(s==l)),int(sum(p==l)),int(sum(fix&(y==l))),int(sum(bad&(y==l)))]
 diff.append(r+[r[4]-r[5],c[2][-1],c[3][-1]]);print(*diff[-1][:7])
write('配对变化',diff)
for mask in (bad,fix):print(Counter(zip(y[mask].tolist(),(p if mask is bad else s)[mask].tolist())).most_common(8))
q=rows('pairs.jsonl');print(Counter(x['rejected']['emotion_label'] for x in q if x['field']=='emotion_label'))
print(Counter((k,len(x['chosen']['user_profile'][k])-len(x['rejected']['user_profile'][k])) for x in q if x['field']=='user_profile' for k in x['chosen']['user_profile'] if set(x['chosen']['user_profile'][k])!=set(x['rejected']['user_profile'][k])))
for mode in ['sft','dpo']:
 m=json.loads(raw('run_'+mode+'/training_metadata.json'))
 assert m['data_sha256']==sha(raw('pairs.jsonl')) and m['parent']==sha(raw('sft/adapter_model.safetensors'))
rng=np.random.default_rng(42);w=rng.multinomial(len(g),np.ones(len(g))/len(g),size=5000)
def calc(a):
 b=w@a
 f=2*b[:,2:34:2]/np.maximum(1,b[:,3:34:2])
 return np.column_stack([b[:,1]/b[:,0],f.mean(axis=1),2*b[:,34::2]/b[:,35::2]])
ci=[['对照','指标','差值百分点','95%下限','95%上限']]
for j in [2,1]:
 delta=100*(calc(scores[3])-calc(scores[j]))
 for k,ix in enumerate([2,3,5,6,7]):
  ci.append([summary[j+1][0],summary[0][ix],100*(summary[4][ix]-summary[j+1][ix]),*np.percentile(delta[:,k],[2.5,97.5])])
  if j==2:print(ci[-1][1],*[round(float(x),2) for x in ci[-1][2:]])
write('DPO配对区间',ci)
write('逐项变化',[['ID','参考','继续SFT','DPO','方向']]+[[ids[i],y[i],s[i],p[i],'改对' if fix[i] else '改错'] for i in np.where(fix|bad)[0]])
