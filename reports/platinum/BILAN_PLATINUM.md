# LegalTN — Bilan du palier Platinum

- **Date :** 6 décembre 2026.
- **Source des exigences :** `D:\LegalTN\Projets_NLP_2026-2027.pdf`, section 3 « Échelle Bronze → Platinum » et fiche du projet P3.
- **Règle :** un élément n'est « fait » que s'il existe une preuve dans le dépôt. Aucun chiffre n'est donné sans mesure.

## 1. Ce que demande le cours

**Règle commune (Platinum, « diffusable », W14)**
- **Système :** une ressource publiée (jeu annoté, suite de tests, charte), une calibration, un module quantique comparé, une étude d'utilité.
- **Rigueur :** un rapport du niveau d'un atelier de conférence, une généralisation à un second jeu ou à une seconde langue.

**Fiche LegalTN (P3)**
> « Corpus aligné et jeu d'obligations publiés, abstention calibrée, étude d'utilité avec des étudiants en droit ou administration, rapport niveau atelier. »

## 2. État réel, exigence par exigence

| # | Exigence | État | Preuve dans le dépôt | Ce qui manque |
|---|---|---|---|---|
| 1 | **Corpus aligné AR/FR publié** | 🟡 Prêt techniquement, non publié | `data/processed/articles_ar.csv`, `articles_fr_corrige.csv`, `alignement_fr_ar_v6.csv` (496 articles FR, 491 AR) | Fiche de données (datasheet), licence, vérification des droits sur le texte du Code. Correction de l'étiquetage des sous-articles (audit du 05/12 : « 6-2 » étiqueté « 6 »). Dépôt public (GitHub ou Hugging Face), avec votre accord |
| 2 | **Jeu d'obligations publié** | 🔴 Non fait | `data/dev/obligations_candidats_dev_v1.csv` : 200 phrases candidates, **0 annotée** ; `double_annotation/obligations_annotateur_B.csv` : 50 lignes, **0 annotée** ; guide `obligations_guide_annotation_v1.md` | L'annotation humaine (qui / modal / quoi / quand) des 200 phrases, puis le second annotateur sur 50 phrases, puis le kappa. **Seuls des humains peuvent le faire** |
| 3 | **Abstention calibrée** | 🔴 Non fait | Seuil BM25 fixe 9,085 (réglé sur le dev) ; abstention du LLM (P2V) ; abstention typée depuis le 05/12 | Un score de confiance, une courbe de fiabilité et l'ECE, un seuil choisi sur le dev et mesuré sur la validation. **Faisable par Claude** avec les données existantes |
| 4 | **Étude d'utilité** (étudiants en droit / administration) | 🔴 Non fait | — | Protocole, participants (5 à 10), passation, analyse. **Claude peut préparer le protocole ; la passation exige de vraies personnes** |
| 5 | **Module quantique comparé** (règle commune) | 🔴 Non fait | — | Ce qui est attendu pour LegalTN est à demander au professeur ; il n'est pas cité dans la fiche P3 |
| 6 | **Rapport niveau atelier** | 🟡 Matière disponible | `experiments.md`, `reports/gold/RAPPORT_GOLD.md`, `limitations_brouillon.md`, QR1 (IC 95 %), QR2, `reports/gold/audit_rag/AUDIT_RAG.md` | Rédaction de 4 à 8 pages : méthode, résultats avec intervalles de confiance, limites |
| 7 | **Généralisation** (second jeu ou seconde langue) | 🟡 Partiel | Le transfert vers le tunisien et l'arabizi est déjà mesuré (Gold) ; jeu de validation de 50 questions préparé (`reports/gold/validation/`) ; test arabizi de 25 questions fourni le 06/12 (`reports/gold/test_arabizi_utilisateur/`) | Vérification humaine du jeu de validation, puis une mesure unique |

**Bilan : 0 exigence sur 7 terminée, 3 partielles, 4 non commencées.** Le Platinum n'est pas validable en l'état.

## 3. Prérequis Gold encore ouverts

Platinum suppose le Gold acquis. Il reste :
- le LLM-juge comparé à un **humain** (23 réponses à annoter dans `reports/gold/llm_juge/annotation_humaine.csv`) ;
- le jeu de validation vérifié par un humain, puis une mesure unique ;
- le tableau Bronze / Silver / Gold sur un même jeu ;
- la mesure finale unique sur `data/test_locked/`.

## 4. Plan, de ce que Claude peut faire seul à ce qui exige l'équipe

| Ordre | Tâche | Qui | Durée estimée |
|---|---|---|---|
| 1 | **Calibration de l'abstention** : score de confiance (fusion RRF et BM25), courbe de fiabilité, ECE, seuil réglé sur le dev, mesure sur le Gold | Claude | ~2 h |
| 2 | **Corpus publiable** : correction des sous-articles, fiche de données, README, licence proposée (sans publier) | Claude, puis validation par l'équipe | ~2 h |
| 3 | **Protocole d'étude d'utilité** : tâches, questionnaire (temps, justesse, confiance, SUS), consentement, grille d'analyse | Claude | ~1 h |
| 4 | **Brouillon du rapport atelier** à partir des résultats existants | Claude | ~3 h |
| 5 | Annotation des obligations (200 + 50 en double), puis calcul du kappa par Claude | **Équipe** | plusieurs heures |
| 6 | Passation de l'étude d'utilité (5 à 10 étudiants en droit) | **Équipe** | 1 à 2 jours |
| 7 | Module quantique : demander au professeur ce qui est attendu | **Équipe** | — |
| 8 | Publication du corpus et des jeux | **Équipe**, après vérification des droits | — |

**Échéance :** les soutenances finales sont prévues la semaine du 7 décembre. Les points 5 et 6 ne tiendront probablement pas dans ce délai. Mieux vaut les présenter honnêtement comme « en cours », avec le protocole prêt.
