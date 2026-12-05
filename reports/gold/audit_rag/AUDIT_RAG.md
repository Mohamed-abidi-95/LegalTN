# Audit technique du pipeline RAG — LegalTN

- **Date :** 5 décembre 2026 · branche `gold/traduction-dialecte`
- **Méthode :** lecture du code, exécution des composants en lecture seule. Aucun fichier du projet modifié (seul ce dossier `reports/gold/audit_rag/` a été créé).
- **Données :** jeu Gold (37 questions avec article : 15 arabe, 13 tunisien, 9 arabizi, questions déjà traduites par Gemini, depuis le cache) et dev français (21 questions dans le périmètre). Le test protégé n'a pas été ouvert.
- **Reproduction :** `python -X utf8 reports/gold/audit_rag/evalr.py reports/gold/audit_rag/mesures_recherche.json` (venv D:) ; cas arabizi : `cas.py`.
- **Réserve :** le jeu Gold a déjà servi à choisir des réglages (top 3, reformulations) ; 37 questions → une question = 2,7 points. Les écarts de 1 à 2 questions ne sont pas significatifs.

---

## 1. Architecture réelle (d'après le code)

```
Question (FR / AR / tunisien / arabizi)
  │
  ├─ api.py : dialecte.traduire()  ── Gemini 3.1 flash-lite (cache JSON, repli = question d'origine)
  │        (seulement si écriture arabe ou arabizi détecté)
  │
  ├── mode "bm25" (bouton RAG désactivé)                   ├── mode "rag" (bouton RAG activé)
  │   src/pipeline/traitement.py  Pipeline.repondre        │   api.repondre_rag → rag.repondre_rag("P2V")
  │   8 étapes : langue 4 voies, translittération,         │   rag.passages_hybrides (k = 3)
  │   mots vides, normalisation, lexique tunisien,         │     ├ BM25 « brut » : retrieval.hybride.classement_bm25
  │   RACINISATION, SymSpell, synonymes                    │     │   = demo/repondre.Corpus → baseline_bm25.tokens
  │   → BM25 (k1 1,5 ; b 0,75) → seuil 9,085               │     │   (normalisation légère, SANS racinisation)
  │   → articles + extrait (pas de LLM)                    │     ├ e5 : retrieval.dense.IndexDense (FR + AR, max par n°)
  │                                                        │     └ fusion RRF k = 60, poids égaux → top 3
  │                                                        │   formater_passages (FR + AR, 1 500 car. chacun)
  │                                                        │   qwen2.5:3b (Ollama, JSON imposé, T = 0)
  │                                                        │   verifier_citations : citation hors passages → abstention
  └────────────────────────────────────────────────────────┴─ interface : toute abstention affichée « Question hors du Code du travail »
```

Granularité : **un document = un article** (pas de chunking) ; deux index séparés FR (496 lignes) et AR (491 lignes), reliés par le numéro d'article.

---

## 2. Diagnostic

| # | Problème | Où | Preuve | Gravité |
|---|---|---|---|---|
| D1 | **Deux BM25 différents.** Le mode classique utilise le pipeline complet (racinisation, lexique, synonymes) ; la recherche hybride utilise un BM25 brut sans racinisation ni retrait de « ال ». | `src/rag/rag.py:85` (`classement_bm25`) → `src/retrieval/hybride.py:36` → `src/demo/repondre.py:43` → `src/evaluation/baseline_bm25.py:47` (`tokens`) ; à comparer avec `src/pipeline/traitement.py:205` | Gold, R@3 : BM25 brut 17/37, BM25 du pipeline 27/37. Cas arabizi : article 12 au rang 29 (brut) contre 1 (pipeline). | **Critique** |
| D2 | **Sous-articles fusionnés sous le numéro parent.** « 6-2 », « 6-3 », « 6-4 » sont étiquetés « 6 », « 26-2 » est étiqueté « 26 », « 14 quinquies » est étiqueté « 14 ». | `baseline_bm25.py:55-66` (`intitule_fr`/`intitule_ar` : la regex ne lit pas « -N » ni « quinquies/خامسا ») | FR : 496 lignes pour 439 étiquettes (24 numéros en double) ; AR : 491 pour 441 (18). `rag._textes` ne garde que le **premier** texte d'un numéro : le LLM peut recevoir le mauvais article, et un sous-article ne peut jamais être cité seul. | **Élevée** |
| D3 | **Le message d'abstention ne dit pas pourquoi.** L'API remplace le message par celui du mode BM25 (« ne correspond à aucun article ») et l'interface affiche « Question hors du Code du travail » pour toute abstention, y compris quand le RAG n'a simplement pas trouvé l'article. | `api.py:212-213` ; `static/app.js:39`, `:327` | Cas arabizi : question dans le périmètre, affichée comme hors périmètre. | Moyenne (honnêteté de l'interface) |
| D4 | **e5 discrimine mal sur ce corpus.** Les scores cosinus sont très serrés. | `src/retrieval/dense.py` (préfixes `query:`/`passage:` corrects, vecteurs normalisés, produit scalaire = cosinus, dimension 768) | Cas arabizi : les 10 premiers articles e5 ont tous entre 0,834 et 0,847 ; l'article 12 est 25e. | Moyenne |
| D5 | Les en-têtes et références de loi (« الفصل 12 », « نقح بالقانون عدد 62 لسنة 1996 ») sont indexés comme du contenu. | `baseline_bm25.tokens`, `dense._encoder_corpus` | Bruit lexical et sémantique sur les articles modifiés en 1996 (les plus nombreux). | Faible (hypothèse, non mesurée) |
| D6 | Troncature : 1 500 caractères par langue envoyés au LLM ; 512 jetons pour e5. | `rag.py:32`, `dense.py` | 21 articles FR et 3 articles AR font plus de 1 500 caractères. | Faible |
| D7 | Au chargement d'e5, sentence-transformers interroge huggingface.co (5 tentatives quand il n'y a pas de réseau). | `dense.py:IndexDense` | Journal du cas arabizi : `getaddrinfo failed … Retry 5/5`. Coût unique au démarrage. | Faible (latence) |

Vérifié **correct** :
- préfixes e5 (`query: ` / `passage: `) ;
- normalisation L2 des vecteurs et cache des vecteurs indexé par l'empreinte du texte ;
- RRF déterministe avec déduplication ;
- les articles 11, 12 et 13 sont complets et non tronqués dans les deux langues (FR 434 / 346 / 208 caractères ; AR 257 / 237 / 124) ;
- garde-fou de citation P2V.

---

## 3. Mesures de recherche (aucun LLM)

Jeu Gold, 37 questions (rang du premier article accepté parmi les 496) :

| Système | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|
| BM25 brut (celui de l'hybride) | 13 | 17 | 19 | 28 | 0,454 | 0,364 |
| BM25 du pipeline (mode classique) | 15 | **27** | 28 | 30 | 0,557 | 0,471 |
| e5 croisé (FR + AR) | 14 | 24 | 26 | 31 | 0,538 | 0,473 |
| e5, index AR seul | 14 | 24 | 26 | 31 | 0,538 | 0,473 |
| e5, index FR seul | 10 | 14 | 19 | 29 | 0,398 | 0,333 |
| **RRF k = 60, actuel** (BM25 brut + e5) | **18** | **27** | 27 | 30 | **0,606** | 0,523 |
| RRF k = 10 | 17 | 25 | 28 | 32 | 0,590 | 0,522 |
| RRF k = 60, BM25 pondéré ×2 | 18 | 27 | 28 | 28 | 0,604 | 0,517 |
| **RRF k = 60, BM25 du pipeline + e5** | 17 | **27** | **29** | **34** | 0,603 | **0,550** |
| CombSUM (scores min-max) | 13 | 24 | 29 | 30 | 0,525 | 0,476 |

R@3 par groupe :

| Système | Arabe (15) | Tunisien (13) | Arabizi (9) | FR dev (21) |
|---|---|---|---|---|
| BM25 brut | 10 | 5 | 2 | 20 |
| BM25 du pipeline | 14 | 8 | 5 | 20 |
| e5 croisé | 10 | 9 | 5 | 21 |
| RRF actuel | 13 | 9 | 5 | 21 |
| RRF pipeline + e5 | 13 | 9 | 5 | 21 |

MRR par groupe, RRF actuel puis RRF pipeline + e5 :
- arabe : 0,727 puis 0,807 ;
- tunisien : 0,529 puis 0,503 ;
- arabizi : 0,517 puis 0,409.

Lecture :
1. Le **R@3 = 27/37** connu est confirmé. Le RRF actuel compense en partie un BM25 faible : un BM25 brut à 17/37 associé à e5 à 24/37 donne 27/37.
2. **Le dev français est saturé** : 21/21 pour presque tous les systèmes. Il ne permet plus de comparer quoi que ce soit, il faut un jeu plus difficile.
3. Remplacer le BM25 brut par celui du pipeline ne change pas le R@3 (27), mais monte **R@10 de 30 à 34** et le nDCG@5 de 0,523 à 0,550. C'est utile si l'on reclasse ou si l'on donne plus de passages au LLM. Ces écarts restent de l'ordre de 1 à 4 questions.
4. **Aucune fusion ne dépasse R@3 = 27.** Pour le top 3, la fusion n'est pas le goulot ; le classement fin l'est. Rappel d'une mesure antérieure : le reclasseur bge-m3 seul a donné R@3 26, sans gain.
5. Le **plafond** sur le top 10 est de 34/37 : 3 questions restent introuvables quel que soit le système.

---

## 4. La question arabizi, étape par étape

« Ken el 3amel ykasser haja ghalet, ynajjem el employeur y7asbou 3liha ? »

| Étape | Résultat | Articles 11 / 12 / 13 |
|---|---|---|
| Traduction Gemini (cache) | هل يمكن للمؤجر محاسبة العامل في حال تسببه في كسر شيء عن طريق الخطأ؟ — fidèle | — |
| Jetons du BM25 brut | هل، يمكن، **للموجر**، محاسبه، **العامل**، حال، تسببه، كسر، شيء، طريق، **الخطا** (« هل » n'est pas un mot vide ; préfixes ال / لل conservés) | Rangs 50 / **29** / 39 |
| e5 croisé | Top 10 : 239, 128, 413, 262, 26… (scores 0,834 à 0,847) | Rangs 93 / 25 / 12 |
| e5, index FR seul | 414, 416, 413, 26… | Rangs 23 / 82 / 9 |
| **RRF (BM25 brut + e5)** | 26, 128, 370 → envoyés au LLM | Rangs 66 / 14 / 11 |
| qwen + P2V | Aucun passage pertinent → abstention (comportement correct étant donné les passages) | — |
| Interface | « Question hors du Code du travail » (faux : c'est un échec de recherche) | — |
| *Pour comparaison :* BM25 du pipeline (racinisation : عامل، خطا، موجر) | 12 (13,14), 34, 26, 14 quater, 15 | Article 12 au rang **1** |
| *Sans traduction :* BM25 FR et e5 sur l'arabizi brut | 445, 26, 20… / 354, 311, 372, 13… | 13 au rang 4 avec e5 |

**Où les articles sont perdus :** dès l'étape de recherche, avant la fusion. Le BM25 utilisé par l'hybride ne les voit pas, à cause de l'absence de racinisation : « الخطا » ne correspond pas à « خطا », ni « للموجر » à « المؤجر ». e5 ne les voit pas non plus. La fusion ne pouvait donc pas les remonter. L'observation « BM25 trouve l'article 12 en premier, l'hybride le perd » compare en réalité deux BM25 différents.

**Type d'échec :** échec de recherche, et non absence d'information ni échec de génération. Le seuil n'y est pour rien : le mode RAG n'applique pas le seuil BM25.

---

## 5. Causes principales

**Confirmées (mesurées) :**
1. **Le BM25 de l'hybride est le BM25 faible** (D1) : R@3 17/37 contre 27/37 pour le BM25 du pipeline. C'est la cause du cas arabizi.
2. **e5-base discrimine mal le vocabulaire juridique arabe** (D4) : 24/37 en R@3 seul. Il est bon en français (21/21 en dev), mais ce jeu est saturé.
3. **Le top 3 est le goulot pour la génération.** L'article est dans le top 10 pour 30 à 34 questions sur 37, mais dans le top 3 pour seulement 27.

**Confirmé dans le code, impact non mesuré :**
4. **Fusion des sous-articles** (D2). Elle touche environ 40 numéros. Aucune question Gold ne vise un sous-article « -N », donc l'impact n'est pas mesuré ici.

**Hypothèses à tester :**
5. Les en-têtes de loi indexés diluent les scores (D5).
6. Les questions vagues (« ما هي الزيادات في الأجور ») demandent une expansion de requête et pas seulement une meilleure recherche.

---

## 6. Plan de correction (du moins au plus coûteux)

| Ordre | Changement | Problème résolu | Coût / complexité | Risque | Vérification |
|---|---|---|---|---|---|
| 1 | **Utiliser le BM25 du pipeline dans l'hybride** (`Pipeline.classer` à la place de `classement_bm25`) | D1 | ~20 lignes, aucun calcul supplémentaire | Moyen : l'arabizi a un MRR plus bas (0,517 → 0,409). Garder l'ancienne voie sous option | Déjà mesuré : R@10 30 → 34, nDCG@5 0,523 → 0,550, R@3 inchangé. À confirmer sur le jeu de validation |
| 2 | **Message d'abstention distinct** : « article non trouvé » ou « hors périmètre » (hors périmètre seulement si le score BM25 est sous le seuil) | D3 | Faible (API + interface) | Nul sur les mesures | Test unitaire de l'API |
| 3 | **Corriger l'étiquetage des sous-articles** (« 6-2 » → « 6-2 », « quinquies ») | D2 | Moyen : la regex, plus la vérification de l'alignement, des caches e5 (recalcul automatique) et des étiquettes Gold | Moyen : les numéros changent, il faut revalider les jeux | Nombre d'étiquettes = nombre d'articles ; rejouer toutes les mesures |
| 4 | **Augmenter k (5) + reclasseur** sur le top 20 | Goulot du top 3 | +1 à 3 s par question (GPU) | Déjà mesuré : qwen avec 5 passages s'abstient davantage | Déjà mesuré : Gemini + 5 passages reclassés donne 25/37 |
| 5 | **Expansion de requête** (3 reformulations en arabe juridique, RRF) | Vocabulaire dialecte et vague | 1 appel Gemini, mis en cache | Dépendance externe | Déjà mesuré : 31/37 (optimiste, à valider) |
| 6 | Retirer les références de loi des textes indexés | D5 | Faible | Faible | Ablation sur le jeu Gold |
| 7 | Calibrer l'abstention (score de fusion → probabilité) | Abstentions injustifiées | Moyen | Faible | Courbe de fiabilité, ECE sur la validation (objectif Platinum) |
| — | Fine-tuning d'e5 | — | **Pas recommandé** : déjà tenté, sans gain (voir `experiments.md`) | | |

Non retenu : un chunking plus fin. Les articles sont courts (médiane FR 434 caractères, AR 298) et chacun a une valeur juridique autonome ; découper ferait perdre la référence.

---

## 7. Plan expérimental

1. **Jeu de mesure :** les 50 questions de validation, une fois que l'humain les a vérifiées, plus le Gold. Le dev français est saturé ; ne pas l'utiliser pour décider.
2. **Une modification à la fois**, avec le script `evalr.py` (R@1/3/5/10, MRR, nDCG@5 par groupe), puis la génération RAG complète (bon article cité, abstention à tort, abstention correcte).
3. **Critère d'adoption :** gain d'au moins 2 questions sur la validation, sans perte sur le hors périmètre. Sinon, l'écart est indiqué comme non significatif (intervalle de confiance par bootstrap).
4. **Le test protégé** n'est utilisé qu'une fois, à la fin, sur la configuration figée.

---

## 8. Architecture cible (compatible avec les contraintes)

```
Question → traduction dialecte (Gemini, cache, repli) → [option] 3 reformulations
  → BM25 du pipeline (racinisation, lexique) ┐
  → e5 (index AR + FR)                       ┴→ RRF k = 60 → top 20 → [option] reclasseur bge-m3
  → top k (3, ou 5 avec un générateur plus fort) → LLM (JSON, P2V) → vérification des citations
  → abstention typée : « hors périmètre » | « article non trouvé » | « source insuffisante »
Index : 1 document = 1 article, étiquettes uniques (sous-articles distincts).
```

Seuls les points 1 et 2 du plan relèvent d'une correction de bug. Les autres sont des choix à valider avec l'équipe et le professeur. Aucune modification n'a été faite.
