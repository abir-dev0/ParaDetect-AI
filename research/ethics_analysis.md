# Analyse Éthique de l'Usage Disciplinaire de la Détection de Paraphrase et Plagiat

## 1. Contexte et Enjeu Académique
Dans le cadre de l'évaluation universitaire et académique, les outils de détection de plagiat et de reformulation sémantique (tels que **ParaDetect AI+**) sont souvent déployés pour garantir l'intégrité intellectuelle des travaux rendus. Cependant, l'automatisation de la surveillance textuelle soulève des questions éthiques et juridiques fondamentales quant aux droits des étudiants, à l'équité de traitement et aux risques d'erreurs d'attribution.

---

## 2. Risque de Faux Positifs sur les Textes Originaux Traitant du Même Sujet
L'un des résultats clés de notre évaluation expérimentale réside dans l'analyse de la classe **« Same topic but independently written »** :
- **Convergence thématique naturelle** : Deux étudiants travaillant de manière autonome sur un même sujet technique (ex. *l'apprentissage profond*, *la photosynthèse*, *le droit constitutionnel*) emploient inévitablement un vocabulaire technique identique, des formules consacrées et des structures conceptuelles similaires.
- **Dangers de l'utilisation d'un seuil binaire strict** : Un système basé uniquement sur la similarité lexicale ou dense risque de sur-alerter et d'accuser à tort un étudiant sérieux.
- **Garde-fous apportés par ParaDetect AI+** :
  1. Distinction taxonomique explicite entre *Same topic but independently written* et *Human paraphrase / Direct plagiarism*.
  2. Modélisation de la divergence sémantique / lexicale (LCS, n-grammes, divergence S-BERT vs Jaccard).
  3. Option de **sensibilité paramétrable** (*Tolérant*, *Standard*, *Strict*) pour s'adapter à la criticité de l'usage.

---

## 3. Fiabilité et Limites de la Détection de Texte Généré par IA
Le module de détection des marqueurs IA repose sur des heuristiques stylistiques (variance de longueur de phrase / burstiness, ratio type-token, connecteurs logiques récurrents) :
- **Probabiliste et non déterministe** : Ces marqueurs mesurent une tendance distributionnelle et **non une preuve matérielle d'utilisation d'un LLM**.
- **Risque d'asymétrie culturelle et linguistique** : Les locuteurs allophones ou non-natifs ont tendance à rédiger avec des phrases plus régulières et un vocabulaire plus conventionnel, ce qui peut accroître le taux de faux positifs à leur encontre.
- **Principe d'exclusion probatoire** : Les scores de détection IA ne doivent en aucun cas constituer une base suffisante pour prononcer une sanction disciplinaire.

---

## 4. Recommandations et Principes Directeurs pour les Conseils de Discipline

1. **Assistance à l'enquête, jamais jugement automatisé** :
   Le système est expressément conçu comme un instrument d'assistance à la lecture critique (*decision-support tool*). Toute conclusion doit faire l'objet d'une **vérification humaine contradictoire**.

2. **Présomption d'indépendance de rédaction** :
   En cas de doute raisonnable (verdict *Uncertain: human review recommended* ou marge de confiance < seuil), la présomption de bonne foi et d'indépendance de l'auteur doit primer.

3. **Transparence et Droit de Réponse de l'Étudiant** :
   Si un passage est suspecté, l'étudiant doit pouvoir consulter le rapport d'explicabilité (alignement des phrases, concepts partagés, expressions modifiées) et expliquer sa démarche intellectuelle, ses sources de recherche et ses brouillons successifs.

4. **Non-conservation abusive des données personnelles** :
   Les documents soumis doivent respecter le RGPD et le secret pédagogique, sans indexation sauvage ni réutilisation des travaux étudiants sans consentement explicite.

---

## 5. Synthèse
| Dimension | Risque identifié | Mesure d'atténuation dans ParaDetect AI+ |
|---|---|---|
| Faux positifs thématiques | Confusion entre vocabulaire technique partagé et paraphrase délibérée | Feature de divergence sémantique/lexicale et classe dédiée "Same topic" |
| Détection IA imprécise | Faux soupçons sur styles académiques rigides ou étudiants non-natifs | Avertissement formel dans l'interface et scores purement indicatifs |
| Arbitraire disciplinaire | Prise de sanction automatique sans contrôle enseignant | Décision explicable en français avec rapport détaillé de preuves |
