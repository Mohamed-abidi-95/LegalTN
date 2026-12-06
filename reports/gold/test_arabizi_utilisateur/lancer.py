"""Lance les 25 questions arabizi fournies par l'utilisateur sur l'API (port 8000), 3 modes."""
import csv, json, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).parent
Q = list(csv.DictReader(open(D / "questions.csv", encoding="utf-8")))
def appel(q, mode, qualite="standard"):
    b = json.dumps({"question": q, "mode": mode, "qualite": qualite}).encode()
    t = time.time()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:8000/repondre", data=b,
                   headers={"Content-Type": "application/json"}), timeout=900).read())
    d["_secondes"] = round(time.time() - t, 1)
    return d
sortie = []
for x in Q:
    ligne = {**x}
    for nom, mode, qual in (("bm25", "bm25", "standard"), ("rag_standard", "rag", "standard"), ("rag_max", "rag", "max")):
        d = appel(x["question"], mode, qual)
        if mode == "bm25":
            ligne[nom] = {"abstention": d["abstention"], "top3": [c["article"] for c in d.get("candidats", [])]}
        else:
            ligne[nom] = {"abstention": d["abstention"], "type_abstention": d.get("type_abstention"),
                          "passages": d.get("passages_fournis"), "cites": [a["article"] for a in d.get("articles_cites", [])],
                          "modele": d.get("modele"), "reponse": d.get("reponse"), "secondes": d["_secondes"]}
        ligne.setdefault("traduction", (d.get("traduction") or {}).get("question"))
    sortie.append(ligne)
    print(x["id"], {k: ligne[k] for k in ("bm25", "rag_standard", "rag_max")}, flush=True)
json.dump(sortie, open(D / "resultats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
