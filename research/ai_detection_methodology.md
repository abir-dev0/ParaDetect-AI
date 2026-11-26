# Méthodologie et Évaluation Scientifique de la Détection de Texte IA dans ParaDetect AI+ (Phase 2)

## 1. Vue d'Ensemble & Cadre Théorique
Dans **ParaDetect AI+**, le module de détection de texte généré par modèle de langage (LLM) a été développé et évalué selon des standards rigoureux de recherche en NLP. Contrairement aux outils commerciaux opaques qui délivrent des pourcentages arbitraires, ParaDetect AI+ implémente une approche transparente, multi-modèles et explicitement calibrée sur des données de référence authentiques (**HC3**, **Wikipedia Académique FR** et corpus scientifique local).

---

## 2. Constitution du Corpus Étendu ($N=643$) et Étanchéité des Partitions

### 2.1. Provenance des données
- **HC3 (Human ChatGPT Comparison Corpus)** : $600$ passages authentiques issus des sous-ensembles spécialisés *wiki_csai* (informatique théorique) et *medicine* (sciences médicales), associant à chaque question une réponse humaine réelle et une réponse ChatGPT.
- **Corpus Académique Francophone** : $43$ articles de synthèse scientifique humaine (HAL open archive, Wikipédia académique française, thèses) appariés à des générations et reformulations équivalentes issues de **Mistral-7B**, **LLaMA-3**, **ChatGPT** et **GPT-4**.

### 2.2. Partitionnement par Groupe sans Fuite de Données
Le split a été réalisé à l'aide de `GroupShuffleSplit` sur les identifiants de thématiques/prompts (`group_id`) :
- **Entraînement** : $387$ exemples ($194$ groupes)
- **Validation (dédiée à la calibration)** : $98$ exemples ($49$ groupes)
- **Test Tenu à l'Écart (Held-out)** : **$158$ exemples** ($81$ groupes)
- **Garantie d'étanchéité** :
  $$\text{Train} \cap \text{Test} = \emptyset \quad;\quad \text{Val} \cap \text{Test} = \emptyset \quad;\quad \text{Train} \cap \text{Val} = \emptyset$$

---

## 3. Architecture des Modèles et Protocole de Calibration

### Modèle A : Baseline Heuristique Stylométrique
- Score fondé sur des règles déterministes : variance de taille des phrases (*burstiness*), diversité lexicale (*TTR*) et connecteurs stéréotypés.
- Présenté honnêtement comme un *indice stylistique indicatif* et non une probabilité d'auteur.

### Modèle B : Machine Learning Stylométrique Isotonique
- Extraction d'un vecteur à **18 dimensions** (longueurs moyennes, variance des phrases et des mots, ponctuation, ratios hapax legomena/TTR, connecteurs FR & EN, entropie de Shannon).
- Classifieur Random Forest ($150$ arbres) calibré par **régression isotonique post-hoc sur la partition de validation** via `PredefinedSplit`.
- Vitesse d'inférence : **$2{,}44$ ms / texte sur CPU**.

### Modèle C : Transformer Contextuel Multilingue
- Extraction d'embeddings denses de dimension 384 via `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (**poids gelés**).
- Tête de classification linéaire pénalisée, également calibrée par régression isotonique sur la validation.
- Vitesse d'inférence : **$68{,}48$ ms / texte sur CPU**.

### Modèle d'Ensemble
- Moyenne pondérée des probabilités calibrées des modèles B et C ($0{,}50 \cdot P_{\text{ML}} + 0{,}50 \cdot P_{\text{Trans}}$), associée au seuil de décision optimal $\tau^* = 0{,}49$ calé sur la validation.

---

## 4. Résultats Expérimentaux Réels sur le Jeu de Test Tenu à l'Écart ($N=158$)

*Évaluation réalisée sur `datasets/ai_detection/test.jsonl` ($77$ humains, $81$ IA), sans aucun réglage sur le jeu de test.*

| Métrique | Modèle A (Heuristique) | Modèle B (ML Isotonique) | Modèle C (Transformer Isotonique) | Modèle d'Ensemble (B + C) |
|---|---|---|---|---|
| **Exactitude (Accuracy)** | 58.86% | **86.71%** | 75.32% | **89.87%** |
| *Intervalle de Confiance 95%* | [51.27% ; 66.46%] | [81.01% ; 91.77%] | [68.99% ; 82.28%] | **[84.81% ; 94.94%]** |
| **Précision** | 55.71% | 81.25% | 76.25% | **86.52%** |
| **Rappel** | 96.30% | 96.30% | 75.31% | **95.06%** |
| **F1-Score** | 0.7059 | **0.8814** | 0.7578 | **0.9059** |
| *Intervalle de Confiance 95%* | [0.6361 ; 0.7672] | [0.8231 ; 0.9267] | [0.6822 ; 0.8280] | **[0.8536 ; 0.9495]** |
| **ROC-AUC** | 0.6826 | **0.9441** | 0.8185 | **0.9506** |
| **PR-AUC** | 0.6368 | **0.9226** | 0.7649 | **0.9444** |
| **Taux de Faux Positifs (FPR)** | 80.52% (sur-alerte) | 23.38% (18 FP / 77) | 24.68% (19 FP / 77) | **15.58% (12 FP / 77)** |
| **Erreur de Calibration (ECE)** | 0.0513 | **0.0885** | 0.1488 | **0.1319** |
| **Score de Brier** | 0.2242 | **0.0967** | 0.1887 | **0.0979** |
| **Latence moyenne CPU** | 2.44 ms | 2.44 ms | 68.48 ms | 70.91 ms |

### Analyse Désagrégée par Langue :
- **Anglais ($N=146$)** : Ensemble Accuracy = **$89{,}73\%$**, F1 = **$0{,}9045$**, ROC-AUC = **$0{,}9497$**, FPR = $16{,}9\%$.
- **Français ($N=12$)** : Ensemble Accuracy = **$91{,}67\%$**, F1 = **$0{,}9231$**, ROC-AUC = **$0{,}9722$**, FPR = **$0{,}0\%$**.

---

## 5. Expérience « Held-Out Generator » (Leave-One-Generator-Out)

Pour vérifier si un détecteur peut reconnaître un modèle de langage qu'il n'a **jamais rencontré** à l'entraînement, deux expériences strictes ont été menées :

1. **Mistral exclu du Train ($N_{\text{test}} = 10$)** :
   - Entraîné sur ChatGPT, LLaMA, GPT-4 et Humains.
   - **Résultat** : ROC-AUC = **$0{,}8000$**, mais Rappel = **$0{,}0\%$** au seuil standard de $0{,}50$ (Accuracy = $40{,}0\%$).
   - *Explication* : Bien que les caractéristiques continuent de séparer les classes (ROC-AUC élevé), le seuil de décision optimisé pour ChatGPT n'est pas calibré pour le style plus neutre de Mistral.
2. **GPT-4 exclu du Train ($N_{\text{test}} = 4$)** :
   - Entraîné sur ChatGPT, LLaMA, Mistral et Humains.
   - **Résultat** : Accuracy = $25{,}0\%$, ROC-AUC = $0{,}5000$.

> **Conclusion Scientifique Majeure** : Ces résultats démontrent empiriquement le **fossé de généralisation hors-distribution**. Un détecteur entraîné principalement sur ChatGPT est incapable d'identifier avec certitude des textes issus d'autres familles de LLM sans réapprentissage ou adaptation de seuil.

---

## 6. Évaluation Élargie de la Robustesse et Analyse Éthique des Faux Positifs

Sur le benchmark à 14 scénarios contrôlés ([`ai_detection_robustness_report.json`](file:///c:/Users/AabirHachlafi/OneDrive%20-%20Ecole%20Marocaine%20des%20Sciences%20de%20l'Ing%C3%A9nieur/Bureau/ParaDetect%20AI/research/results/ai_detection_robustness_report.json)) :

- **Écrits académiques humains formels (HAL, CNRS, IEEE)** :
  - **Taux de faux positifs accusatoires : $0{,}0\%$**.
  - Les probabilités moyennes plafonnent à $0{,}60$ et sont catégorisées en *« Mixte / Non concluant »*, évitant de fausses accusations d'étudiants sérieux.
- **Résumés ultra-concis et Traductions aller-retour** :
  - La probabilité tombe à $0{,}40$ (*Évasion réussie*), démontrant que la suppression des marqueurs de transition désactive la sensibilité des modèles stylométriques.

---

## 7. Commandes de Reproduction

```powershell
# 1. Expansion du dataset (HC3 + Wikipédia Académique FR)
python research/experiments/expand_ai_detection_corpus.py

# 2. Entraînement et évaluation sur les 158 tests
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python research/experiments/train_and_evaluate_ai_detector.py

# 3. Expérience Leave-One-Generator-Out
python research/experiments/run_held_out_generator_experiment.py

# 4. Benchmark de robustesse
python research/experiments/run_ai_detection_robustness.py

# 5. Exécution de la suite de tests unitaires
pytest backend/tests/test_ai_detection.py backend/tests/test_ai_detector_ml.py -v
```
