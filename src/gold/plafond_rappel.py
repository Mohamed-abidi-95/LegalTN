"""Gold - étape 1 de la stratégie 80 % : plafond de rappel de la recherche.

Diagnostic sans LLM ni réglage : pour chaque question avec article (jeu Gold, questions déjà traduites
par la couche dialecte, depuis le cache), rang du premier article accepté dans BM25, e5 et l'hybride.
Si le bon article est souvent dans le top 10-20 mais pas dans le top 3, un reclasseur peut aider ;
sinon il faut améliorer la recherche elle-même.
"""
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "src/demo"]
import repondre  # noqa: E402
from retrieval.hybride import classement_bm25, fusion_rrf  # noqa: E402

SOURCE = Path("reports/gold/transfert_traduction/resultats.json")
SORTIE = Path("reports/gold/plafond_rappel.json")
SEUILS = (1, 3, 5, 10, 20, 50)


def rang(classement, acceptes):
    for i, lab in enumerate(classement, 1):
        if lab in acceptes:
            return i
    return None


def main():
    from retrieval.dense import IndexDense, MODELE_DEFAUT
    corpus = repondre.charger()
    index = IndexDense(corpus, MODELE_DEFAUT)
    d = json.loads(SOURCE.read_text(encoding="utf-8"))
    lignes = []
    for q in d["questions"]:
        if q["categorie"] != "avec_article":
            continue
        acc = set(q["acceptes"])
        lg = repondre.detecter_langue(q["question"])
        bm = classement_bm25(corpus[lg], q["question"])
        dense = [lab for lab, _ in index.classer(q["question"])]
        hyb = [lab for lab, _ in fusion_rrf([bm, dense])]
        lignes.append({"id": q["id"], "langue": q["langue"], "rang_bm25": rang(bm, acc),
                       "rang_dense": rang(dense, acc), "rang_hybride": rang(hyb, acc)})
    resume = {}
    for g in ("toutes", "arabe", "tunisien", "arabizi"):
        ls = [l for l in lignes if g == "toutes" or l["langue"] == g]
        resume[g] = {"n": len(ls)}
        for s in ("bm25", "dense", "hybride"):
            resume[g][s] = {f"R@{k}": sum(1 for l in ls if l["rang_" + s] and l["rang_" + s] <= k) for k in SEUILS}
    SORTIE.write_text(json.dumps({"source": str(SOURCE), "resume": resume, "questions": lignes},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resume, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
