import sys, json, csv, math
sys.path[:0]=["src","src/demo","."]
import repondre
from retrieval.hybride import classement_bm25, fusion_rrf
from retrieval.dense import IndexDense, MODELE_DEFAUT
from src.pipeline.traitement import pipeline
OUT=sys.argv[1]
c=repondre.charger(); idx=IndexDense(c,MODELE_DEFAUT); P=pipeline()
G=json.load(open('reports/gold/transfert_traduction_raghybride_k3/resultats.json',encoding='utf-8'))
Q=[]
for q in G['questions']:
  if q['categorie']=='avec_article': Q.append(dict(id=q['id'],groupe=q['langue'],orig=q['question_origine'],q=q['question'],acc=q['acceptes']))
for r in csv.DictReader(open('data/dev/questions_dev_v2.csv',encoding='utf-8-sig')):
  if r['type']=='dans_perimetre' and r['article_reference'].strip():
    Q.append(dict(id=r['id'],groupe='fr_dev' if r['langue']=='fr' else r['langue']+'_dev',orig=r['question'],q=r['question'],acc=[r['article_reference'].strip()]))
def minmax(pairs):
  if not pairs: return {}
  v=[s for _,s in pairs]; lo,hi=min(v),max(v); return {a:(s-lo)/(hi-lo) if hi>lo else 0 for a,s in pairs}
def wrrf(ls,ws,k=60):
  sc={}
  for l,w in zip(ls,ws):
    for i,a in enumerate(l,1): sc[a]=sc.get(a,0)+w/(k+i)
  return [a for a,_ in sorted(sc.items(),key=lambda x:-x[1])]
rows=[]
for x in Q:
  q=x['q']; lg=repondre.detecter_langue(q)
  o,s,_=c[lg].classer(q)
  bmpairs=[];seen=set()
  for i in o:
    a=c[lg].articles[i]['article']
    if a not in seen and s[i]>0: seen.add(a); bmpairs.append((a,s[i]))
  bm=classement_bm25(c[lg],q)
  de=idx.classer(q); dl=[a for a,_ in de]
  dar=[a for a,_ in idx.classer(q,langues=['ar'])]; dfr=[a for a,_ in idx.classer(q,langues=['fr'])]
  pp=[a['article'] for a,_ in P.classer(P.traiter(q)['jetons'],P.traiter(q)['langue_detectee'])]
  nb,nd=minmax(bmpairs),minmax(de)
  comb=[a for a,_ in sorted({a:nb.get(a,0)+nd.get(a,0) for a in set(nb)|set(nd)}.items(),key=lambda z:-z[1])]
  sys_={'bm25_brut':bm,'bm25_pipeline_app':pp,'e5_croise':dl,'e5_ar':dar,'e5_fr':dfr,
   'rrf60_actuel':[a for a,_ in fusion_rrf([bm,dl])],'rrf10':[a for a,_ in fusion_rrf([bm,dl],k=10)],
   'rrf60_bm2x':wrrf([bm,dl],[2,1]),'rrf60_pipeline+e5':[a for a,_ in fusion_rrf([pp,dl])],'combsum_minmax':comb}
  rk={k:next((i for i,a in enumerate(v,1) if a in x['acc']),None) for k,v in sys_.items()}
  rows.append({**x,'langue_detectee':lg,'rangs':rk,'top5':{k:v[:5] for k,v in sys_.items()},
    'bm25_scores_top5':[(a,round(v,2)) for a,v in bmpairs[:5]],'e5_scores_top5':[(a,round(v,3)) for a,v in de[:5]]})
  print(x['id'],rk,flush=True)
def dcg(l,acc): return sum(1/math.log2(i+1) for i,a in enumerate(l[:5],1) if a in acc)
res={}
for g in ['TOUT_gold','arabe','tunisien','arabizi','fr_dev']:
  R=[r for r in rows if (g=='TOUT_gold' and r['groupe'] in('arabe','tunisien','arabizi')) or r['groupe']==g]
  if not R: continue
  res[g]={'n':len(R)}
  for k in rows[0]['rangs']:
    rr=[r['rangs'][k] for r in R]
    nd=sum(dcg(r['top5'][k],r['acc'])/sum(1/math.log2(i+1) for i in range(1,min(len(r['acc']),5)+1)) for r in R)/len(R)
    res[g][k]={**{f'R@{n}':sum(1 for v in rr if v and v<=n) for n in (1,3,5,10)},'MRR':round(sum(1/v for v in rr if v)/len(R),3),'nDCG@5':round(nd,3)}
json.dump({'resume':res,'questions':rows},open(OUT,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
for g,v in res.items():
  print('==',g,v['n'])
  for k,m in v.items():
    if k!='n': print(f'  {k:22s}',m)
