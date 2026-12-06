"""Gemini comme générateur du RAG standard (mêmes passages que qwen) sur les 75 questions de reports/gold/rag_e5fr."""
import json, urllib.request
from pathlib import Path
D = Path(__file__).parent
Q = json.load(open(D.parent / "rag_e5fr" / "resultats.json", encoding="utf-8"))
for x in Q:
    b = json.dumps({"question": x["question"], "mode": "rag", "generateur": "gemini"}).encode()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:8000/repondre", data=b,
                   headers={"Content-Type": "application/json"}), timeout=900).read())
    x["gemini"] = {"passages": d.get("passages_fournis"), "cites": [a["article"] for a in d.get("articles_cites", [])],
                   "abstention": d["abstention"], "modele": d.get("modele")}
    print(x["id"], x["gemini"], flush=True)
json.dump(Q, open(D / "resultats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
