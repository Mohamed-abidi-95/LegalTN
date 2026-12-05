import sys, json
sys.path[:0]=["src","src/demo","."]
import repondre
from retrieval.hybride import classement_bm25, fusion_rrf
from retrieval.dense import IndexDense, MODELE_DEFAUT
from traduction import dialecte
from src.pipeline.traitement import pipeline
from evaluation.baseline_bm25 import tokens
Q0="Ken el 3amel ykasser haja ghalet, ynajjem el employeur y7asbou 3liha ?"
q=dialecte.traduire(Q0)["question"]; print("TRAD:",q)
c=repondre.charger(); idx=IndexDense(c,MODELE_DEFAUT)
cible={"11","12","13"}
def pos(l): return {a:(l.index(a)+1 if a in l else None) for a in sorted(cible)}
lg=repondre.detecter_langue(q); print("langue",lg,"tokens AR:",tokens(q,"ar"))
o,s,t=c[lg].classer(q); bm=classement_bm25(c[lg],q)
print("BM25 brut top10:",[(c[lg].articles[i]["article"],round(s[i],2)) for i in o[:10]], pos(bm))
de=idx.classer(q); dl=[a for a,_ in de]
print("E5 top10:",[(a,round(x,3)) for a,x in de[:10]], pos(dl))
for L in ("fr","ar"):
  d2=[a for a,_ in idx.classer(q,langues=[L])]; print("E5 seul",L,d2[:5],pos(d2))
f=fusion_rrf([bm,dl]); fl=[a for a,_ in f]
print("RRF top10:",[(a,round(x,5)) for a,x in f[:10]], pos(fl))
p=pipeline().repondre(q,k=5); print("Pipeline app BM25 top5:",[(x["article"],x["score"]) for x in p["candidats"]], "abst",p["abstention"])
print("Pipeline etapes:",[e["sortie"] for e in p["etapes"]][-3:])
# question originale sans traduction
print("SANS TRAD langue",repondre.detecter_langue(Q0), "BM25 fr:",classement_bm25(c["fr"],Q0)[:5], "E5:",[a for a,_ in idx.classer(Q0)][:5])
