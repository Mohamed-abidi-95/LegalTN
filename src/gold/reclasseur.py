"""Gold - stratégie 80 %, étape 2 : reclasseur (cross-encoder multilingue) sur le top 20 de l'hybride.

Mesure de recherche seulement (pas de LLM) : on reclasse les 20 premiers articles de la recherche hybride
avec un cross-encoder (question, texte de l'article) et on compare R@1 / R@3 avant et après.
Texte de l'article : version dans l'écriture de la question (arabe si la question est en arabe), sinon l'autre.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path[:0] = ["src", "src/demo"]
import repondre  # noqa: E402
from retrieval.hybride import classement_bm25, fusion_rrf  # noqa: E402

SOURCE = Path("reports/gold/transfert_traduction/resultats.json")
PROFONDEUR = 20


def textes_par_article(corpus):
    t = {}
    for lg in ("fr", "ar"):
        for a in corpus[lg].articles:
            t.setdefault(a["article"], {}).setdefault(lg, a["texte"][:1500])
    return t


def rang(cl, acc):
    for i, lab in enumerate(cl, 1):
        if lab in acc:
            return i
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--sortie", default="reports/gold/reclasseur")
    a = p.parse_args()
    import torch
    from sentence_transformers import CrossEncoder
    from retrieval.dense import IndexDense, MODELE_DEFAUT
    corpus = repondre.charger()
    index = IndexDense(corpus, MODELE_DEFAUT)
    textes = textes_par_article(corpus)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ce = CrossEncoder(a.modele, device=dev, max_length=512,
                      model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
    d = json.loads(SOURCE.read_text(encoding="utf-8"))
    lignes, t0 = [], time.time()
    for q in d["questions"]:
        if q["categorie"] != "avec_article":
            continue
        acc = set(q["acceptes"])
        lg = repondre.detecter_langue(q["question"])
        bm = classement_bm25(corpus[lg], q["question"])
        dense = [lab for lab, _ in index.classer(q["question"])]
        hyb = [lab for lab, _ in fusion_rrf([bm, dense])][:PROFONDEUR]
        paires = [(q["question"], textes[l].get(lg) or textes[l].get("fr") or textes[l].get("ar", "")) for l in hyb]
        scores = ce.predict(paires, batch_size=4)
        rer = [l for _, l in sorted(zip(scores, hyb), key=lambda x: -float(x[0]))]
        lignes.append({"id": q["id"], "langue": q["langue"], "hybride": hyb[:5], "reclasse": rer[:5],
                       "rang_hybride": rang(hyb, acc), "rang_reclasse": rang(rer, acc)})
        print(q["id"], rang(hyb, acc), "->", rang(rer, acc), flush=True)
    resume = {}
    for g in ("toutes", "arabe", "tunisien", "arabizi"):
        ls = [l for l in lignes if g == "toutes" or l["langue"] == g]
        resume[g] = {"n": len(ls)}
        for s in ("hybride", "reclasse"):
            resume[g][s] = {f"R@{k}": sum(1 for l in ls if l["rang_" + s] and l["rang_" + s] <= k) for k in (1, 3, 5)}
    out = Path(a.sortie)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"modele": a.modele, "profondeur": PROFONDEUR, "appareil": dev, "secondes": round(time.time() - t0),
            "source": str(SOURCE)}
    (out / "resultats.json").write_text(json.dumps({"meta": meta, "resume": resume, "questions": lignes},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"meta": meta, "resume": resume}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
