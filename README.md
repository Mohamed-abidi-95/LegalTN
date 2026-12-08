# LegalTN

Assistant juridique pour le **Code du travail tunisien** bilingue arabe/français (édition IORT,
PDF de 291 pages). Une question en **français, arabe, tunisien ou arabizi** reçoit une réponse
qui cite l'article exact (numéro, page, extrait en FR et en AR), ou une abstention si la question
sort du Code ou si aucun article ne permet d'y répondre de façon fiable.

Deux modes dans l'interface :

- **Recherche classique** : pipeline sans modèle neuronal (règles, lexiques, SymSpell, BM25) ;
  renvoie les articles et leurs extraits.
- **Réponse rédigée (RAG)** : traduction du dialecte, recherche des articles, réponse rédigée par
  un modèle de langage **à partir des seuls articles retrouvés**, puis vérification que chaque
  article cité fait partie des articles fournis (sinon : abstention).

## Résultats principaux

Chiffres tirés de [`experiments.md`](experiments.md) (journal de toutes les mesures).

| Mesure | Résultat |
|---|---|
| Articles inventés par le LLM seul → avec citation vérifiée (dev) | 37 → **0** |
| RAG, 75 questions arabe / tunisien / arabizi : qwen2.5:3b local → Gemini | 43 → **52/75** (p = 0,022) |
| Jeu Gold (37 questions avec article) : Silver → meilleure configuration | 9 → **31/37** |
| Second jeu arabizi (25 questions), Gemini | 16/20 bonnes réponses, 5/5 refus corrects |

Les jeux Gold et arabizi ont servi à comparer des configurations : ces chiffres sont à confirmer
sur un jeu de validation séparé puis sur le test protégé (`data/test_locked/`, jamais utilisé
pour régler).

## Architecture du mode RAG

```
Question (FR / AR / tunisien / arabizi)
  → traduction du dialecte vers l'arabe standard et le français (Gemini, cache, repli local)
  → recherche : e5 multilingue sur la traduction française (arabe, dialecte)
                ou hybride BM25 + e5, fusion RRF (français) → 3 articles
  → rédaction : Gemini (par défaut) ou qwen2.5:3b local (Ollama), sortie JSON
  → vérification des citations → réponse citée, ou abstention typée
     (« hors périmètre » / « article non trouvé »)
```

Option **« RAG qualité max »** : 3 reformulations de la question, reclasseur
`BAAI/bge-reranker-v2-m3` sur le top 20, 5 articles, Gemini.

## Installer et lancer

Prérequis : Windows, **Python 3.11 ou plus**.

```powershell
.\demarrer.ps1
```

Le script crée `.venv`, installe `requirements.txt` et lance l'API et l'interface sur
**http://127.0.0.1:8000** (port : `.\demarrer.ps1 -Port 18765`). Le serveur écoute en local.

Composants optionnels du mode RAG (sans eux, l'application revient aux étapes plus simples) :

| Composant | Rôle | Sans lui |
|---|---|---|
| `GEMINI_API_KEY` dans un fichier `.env` à la racine (ignoré par git) | traduction du dialecte, rédaction Gemini | pas de traduction, rédaction par qwen |
| [Ollama](https://ollama.com) + `ollama pull qwen2.5:3b` | rédaction locale | si Gemini indisponible aussi : recherche classique seule |
| `sentence-transformers` + `torch` | recherche e5 et reclasseur | recherche BM25 seule |

En mode RAG avec Gemini, seuls la question et des articles publics du Code sont envoyés à l'API.

## Utiliser

- **Interface web** : http://127.0.0.1:8000. Cocher « Réponse rédigée (RAG) », choisir le modèle
  (Gemini ou qwen). Le bouton « Voir les étapes » (mode debug) montre la question après chaque
  étape du pipeline classique.
- **API** : `GET /health` ; `POST /repondre` avec
  `{"question": "...", "k": 3, "mode": "bm25" | "rag", "generateur": "gemini" | "qwen", "qualite": "standard" | "max"}`.
  La réponse contient l'abstention (et son type), les articles cités ou candidats, la traduction
  éventuelle et `latence_ms`.
- **Ligne de commande** (recherche classique) :
  `.venv\Scripts\python -X utf8 src/demo/repondre.py --debug "Quel est le préavis pour un CDI ?"`

## Pipeline de traitement des questions (mode classique)

`src/pipeline/traitement.py`, une fonction testable par étape :

1. détection de langue (fr, ar, tunisien, arabizi) ;
2. translittération arabizi → arabe (mots français connus et nombres gardés) ;
3. mots vides, retirés avant la normalisation de ى ; négations et modaux jamais retirés ;
4. normalisation (FR : minuscules, accents ; AR : أإآ→ا, ة→ه, ى→ي, diacritiques, tatweel) ;
5. lexique tunisien → standard et sigles (CDI, CDD, SMIG, SMAG, CNSS) ;
6. racinisation arabe légère (reste ≥ 3 lettres) ;
7. correction orthographique SymSpell (pas sur les mots translittérés de l'arabizi) ;
8. synonymes juridiques ;
9. BM25 (k1 = 1,5, b = 0,75), abstention sous le seuil 9,085.

## Tests

```powershell
.venv\Scripts\python -m pytest -q -p no:cacheprovider
```

Dernier résultat : **118 réussis, 1 xfail, 0 échec**. Les tests ne font aucun appel réseau
(clé Gemini neutralisée) et ne lancent aucune mesure sur les jeux gelés : ils vérifient leurs SHA-256.

## Chiffres de référence

| Élément | Valeur |
|---|---|
| Index de recherche | 498 entrées FR, 493 AR (chaque article du corpus indexé, hors plages abrogées) |
| Alignement AR/FR | 494 appariés, 21 abrogés (plage), 4 hors Code |
| Dev v2 (`data/dev/questions_dev_v2.csv`) | 56 questions : 27 dans le périmètre, 29 hors |
| Jeu Gold (`data/raw/arabic/questions_gold_premiere_revue.csv`) | 50 questions : arabe, tunisien, arabizi, hors périmètre |
| Jeux gelés (`data/test_locked/`) | 40 questions, 30 OCR, 30 baseline OCR, 100 obligations |

## Reproduire

| Commande | Sortie |
|---|---|
| `python src/executer_alignement.py --sortie reports/mon_alignement` | alignement AR/FR |
| `python -X utf8 src/evaluation/evaluer_pipeline_dev.py --rapports reports/mon_pipeline` | ablation du pipeline (dev) |
| `python -X utf8 src/gold/evaluer_questions_gold.py --traduire --rag-hybride --k-hybride 3 --rapports reports/mon_gold` | RAG sur le jeu Gold |
| `python -m src.ner_crf.reproduire_baseline_conll` | reproduction CoNLL-2002 (CRF) |

Les scripts refusent d'écrire dans un dossier existant non vide : choisir un dossier neuf.
Rapports d'audit : [`reports/gold/audit_rag/AUDIT_RAG.md`](reports/gold/audit_rag/AUDIT_RAG.md).

## Limites connues

- Petits jeux d'évaluation (9 à 20 questions par langue) ; les meilleures configurations ont été
  choisies en observant le jeu Gold.
- Même avec Gemini, 16 questions sur 57 citent un article voisin mais faux : la recherche limite.
- Par défaut, l'application dépend d'une API en ligne (Gemini) ; repli local sans réseau.
- Sous-articles (6-2, 14 quinquies) encore rangés sous le numéro de l'article parent.
- Annotations humaines (obligations, NER) et validation humaine du LLM-juge à faire.
- Licence de l'édition IORT à clarifier avant tout partage public du corpus.

Historique : [`experiments.md`](experiments.md), [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md),
[`PIPELINE.md`](PIPELINE.md).
