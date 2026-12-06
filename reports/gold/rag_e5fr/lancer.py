"""RAG standard de bout en bout via l'API (port 8000) : Gold 50 + test arabizi 25. Comparaison avec les mesures
précédentes (Gold : transfert_traduction_raghybride_k3 ; AZ : test_arabizi_utilisateur/resultats.json)."""
import csv, json, time, urllib.request
from pathlib import Path
D = Path(__file__).parent; R = D.parents[2]
Q = []
for q in json.load(open(R / "reports/gold/transfert_traduction_raghybride_k3/resultats.json", encoding="utf-8"))["questions"]:
    Q.append({"id": q["id"], "groupe": q["langue"], "categorie": q["categorie"], "question": q["question_origine"],
              "acc": q["acceptes"], "avant": q["rag"]})
for r in csv.DictReader(open(R / "reports/gold/test_arabizi_utilisateur/questions.csv", encoding="utf-8")):
    Q.append({"id": r["id"], "groupe": "az", "categorie": "hors" if r["attendu"] == "abstention" else "avec_article",
              "question": r["question"], "acc": [] if r["attendu"] == "abstention" else r["attendu"].split("|")})
for x in Q:
    b = json.dumps({"question": x["question"], "mode": "rag"}).encode()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:8000/repondre", data=b,
                   headers={"Content-Type": "application/json"}), timeout=900).read())
    x["apres"] = {"passages": d.get("passages_fournis"), "cites": [a["article"] for a in d.get("articles_cites", [])],
                  "abstention": d["abstention"], "recherche": d.get("passages_recherche"), "traduction_fr": d.get("traduction_fr")}
    print(x["id"], x["apres"], flush=True)
json.dump(Q, open(D / "resultats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
