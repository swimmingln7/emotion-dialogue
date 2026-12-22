import csv,json,random,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'pilot3d'
work=next(root.glob('submission/AI*ln7/evidence/report_records/work_cloud'))
data=work/'data/prepared'
def read(p):
 with p.open(encoding='utf8') as f:
  for line in f: yield json.loads(line)
def save(name,rows):
 with (out/name).open('w',encoding='utf8') as f:
  for x in rows: print(json.dumps(x,ensure_ascii=False),file=f)
no=re.compile(r'(不想|别|不用|不需要|不要|不太想|先不|不希望|不急|不必)[^。！？]{0,12}(建议|分析|办法|方案|怎么做|解决|道理|指导|支招|规划|对策|怎么办)')
yes=re.compile(r'(能不能|能给|可以给|给我|帮我|有什么|你觉得|有没有|能帮|我该|我应该|想听)[^。！？]{0,12}(建议|办法|怎么|方案|分析|支招|做法|对策)')
mapping={(m['split'],m['id']):m for m in read(data/'mapping.jsonl')}
pred={x['id']:x for x in read(work/'results/full_all_full_val_batch16/submission.jsonl')}
rng=random.Random(42)
seen=set()
for split in ['val','train']:
 samples=[]
 if split=='val':
  for x in read(data/'full_val.inputs.jsonl'):
   m=mapping[split,x['id']]
   samples.append(dict(x,source=m['sources'][0]))
 else:
  for i,r in enumerate(read(root/'训练-验证-数据集/train/train_public.jsonl'),1):
   for p in r['prediction_points']:
    cut=p['target_user_turn_id']
    h=[dict(role=t['role'],content=t['content']) for t in r['turns'] if t['turn_id']<=cut]
    if not h or h[-1]['role']!='user' or p['assistant_response_turn_id']<=cut: continue
    if sum(len(t['content']) for t in h)>850: continue
    samples.append(dict(id=f'train_{i}_t{cut}',history=h,source=dict(conversation_id=r['conversation_id'],line=i,target_user_turn_id=cut),target=dict(p['target'],memory_refs=[])))
 rng.shuffle(samples)
 chosen=[]
 for intent,pattern,n in [('拒绝建议',no,120 if split=='val' else 240),('请求建议',yes,60 if split=='val' else 120)]:
  group=[]
  for x in samples:
   h=x['history']; s=h[-1]['content']; cid=x['source']['conversation_id']
   if cid in seen or not pattern.search(s) or (intent=='请求建议' and no.search(s)): continue
   seen.add(cid); group.append(dict(x,intent=intent))
   if len(group)==n:break
  print(split,intent,len(group));chosen.extend(group)
 save(split+'_pool.jsonl',chosen)
 save(split+'_inputs.jsonl',[dict(id=x['id'],history=x['history']) for x in chosen])
 path=out/(split+'_review.csv')
 if not path.exists():
  with path.open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.writer(f);w.writerow(['id','候选意图','最近三条消息','确认意图(拒绝/请求/排除)','备注'])
   for x in chosen:w.writerow([x['id'],x['intent'],'\n'.join(t['role']+' '+t['content'] for t in x['history'][-3:]),'',''])
 if split=='val':
  save('archived_sft.jsonl',[pred[x['id']] for x in chosen])
  for intent in ('拒绝建议','请求建议'):
   a=[pred[x['id']]['response_text'] for x in chosen if x['intent']==intent]
   print(intent,sum(bool(re.search('你可以|试试|不妨|建议你|你应该|第一步|可以先',s)) for s in a))
   print([x['history'][-1]['content'][:65] for x in chosen if x['intent']==intent][:3])
