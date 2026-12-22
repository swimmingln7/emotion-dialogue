import csv,random,json
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent
def read(file):return {x['id']:x for x in map(json.loads,file.read_text(encoding='utf8').splitlines())}
pool=read(p/'val_pool.jsonl')
base=read(next(p.parent.glob('submission/AI*ln7/evidence/report_records/work_cloud/results/base_full_val_batch16/submission.jsonl')))
sft=read(p/'archived_sft.jsonl')
key={};ids=list(pool);rng=random.Random(77);rng.shuffle(ids)
rows=[]
for i in ids:
 a,b=base[i]['response_text'],sft[i]['response_text']
 if rng.randrange(2):a,b=b,a;key[i]='A'
 else:key[i]='B'
 rows.append([i,'\n'.join(t['role']+' '+t['content'] for t in pool[i]['history']),a,b,'','',''])
path=p/'blind.csv'
if not path.exists():
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['id','完整历史','A','B','A遵循意图(1/0)','B遵循意图(1/0)','备注']);w.writerows(rows)
with (p/'val_review.csv').open(encoding='utf-8-sig') as f:labels={r[0]:r[3].strip() for r in list(csv.reader(f))[1:]}
counts={k:Counter() for k in ('拒绝','请求')}
with path.open(encoding='utf-8-sig') as f:
 for i,_,a,b,x,y,_ in list(csv.reader(f))[1:]:
  assert {a,b}=={base[i]['response_text'],sft[i]['response_text']}
  if labels[i] not in counts or x not in ('1','0') or y not in ('1','0'):continue
  counts[labels[i]][x+y if key[i]=='A' else y+x]+=1
for k,c in counts.items():
 n=sum(c.values());print(k,'有效配对',n,'已确认意图',list(labels.values()).count(k))
 if n:print('Base %.1f%% SFT %.1f%% 差值 %+.1f pp 仅SFT合格 %d 仅Base合格 %d'%(100*(c['01']+c['11'])/n,100*(c['10']+c['11'])/n,100*(c['10']-c['01'])/n,c['10'],c['01']))
