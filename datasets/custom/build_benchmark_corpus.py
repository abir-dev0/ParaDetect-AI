import os
import sys
import json
from typing import List, Dict, Any

# Ensure backend app is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.services.dataset_manager import DatasetManager, DatasetItem

TOPIC_DATA = [
    {
        "source_id": "topic_transformers_01",
        "domain": "Natural Language Processing",
        "original_en": "The Transformer architecture relies entirely on self-attention mechanisms to compute representations of its input and output without using sequence-aligned recurrent neural networks or convolutions. By dispensing with recurrence, the model enables significantly higher degrees of parallelization during training on large language corpora.",
        "same_topic_independent_en": "Modern language models have replaced recurrent architectures with multi-head attention blocks. Instead of stepping through words sequentially, the network computes direct pairwise affinity matrices across all tokens in parallel, which markedly accelerates GPU throughput and gradient descent.",
        "direct_plagiarism_en": "The Transformer model relies entirely on self-attention mechanisms to calculate representations of its input and output without using sequence-aligned recurrent networks or convolutions. By doing away with recurrence, the architecture enables much higher parallelization during training on text corpora.",
        "human_paraphrase_en": "Rather than employing sequential recurrence or convolutional layers, the Transformer model computes internal token representations strictly through self-attention. This removal of recurrence permits substantially faster parallelized training when processing large textual datasets.",
        "ai_paraphrase_en": "By eschewing traditional recurrent connections and convolutional filters, the Transformer paradigm utilizes self-attentive operations to derive contextual representations. Consequently, this architectural departure yields superior computational concurrency across extensive training corpora.",
        "cross_lingual_fr": "L'architecture Transformer repose intégralement sur des mécanismes d'auto-attention pour calculer les représentations de ses entrées et sorties, sans recourir à des réseaux récurrents ou des convolutions. En éliminant la récurrence, ce modèle permet une parallélisation nettement supérieure lors de l'entraînement sur de vastes corpus textuels.",
        "summary_en": "Transformers replace recurrent sequence processing with self-attention, allowing massive training parallelization on extensive text corpora."
    },
    {
        "source_id": "topic_backprop_02",
        "domain": "Deep Learning Fundamentals",
        "original_en": "The backpropagation algorithm calculates the gradient of the error function with respect to the network weights by recursively applying the chain rule of calculus from the output layer back to the input layer. These computed gradients are then used by optimization algorithms like stochastic gradient descent to iteratively adjust connection weights.",
        "same_topic_independent_en": "Training multilayer perceptrons requires evaluating how adjustments to internal parameters impact the overall loss. Through backward propagation of derivatives, sensitivity values for each weight are computed systematically, facilitating parameter updates via gradient-based optimizers.",
        "direct_plagiarism_en": "The backpropagation algorithm computes the gradient of the loss function with respect to the network weights by recursively applying the chain rule from the output layer back to the input. These gradients are subsequently used by stochastic gradient descent to iteratively adjust connection weights.",
        "human_paraphrase_en": "Connection weights in deep networks are optimized by calculating partial derivatives of the loss function through the backward application of the chain rule. The resulting gradient vectors guide iterative weight corrections during stochastic optimization.",
        "ai_paraphrase_en": "Utilizing the mathematical foundation of the calculus chain rule, backpropagation systematically propagates error signals in reverse through neural network layers. This derivative computation furnishes the quantitative adjustments necessary for iterative stochastic weight refinement.",
        "cross_lingual_fr": "L'algorithme de rétropropagation calcule le gradient de la fonction de perte par rapport aux poids du réseau en appliquant récursivement la règle de dérivation en chaîne depuis la couche de sortie jusqu'à l'entrée. Ces gradients permettent d'ajuster itérativement les paramètres à l'aide de la descente de gradient.",
        "summary_en": "Backpropagation computes weight gradients across layers via the chain rule to enable iterative gradient-based neural network optimization."
    },
    {
        "source_id": "topic_cnn_vision_03",
        "domain": "Computer Vision",
        "original_en": "Convolutional neural networks exploit spatial local correlation by enforcing a local connectivity pattern between neurons of adjacent layers. Receptive fields ensure that neurons develop specialized responses to local structural features such as edges, corners, and textures, which are subsequently combined into higher-level representations.",
        "same_topic_independent_en": "Image analysis with deep learning leverages spatial hierarchies of features. Early convolution kernels detect primitive visual boundaries and gradients, whereas deeper pooling and convolutional layers synthesize these low-level signals into complex object detectors invariant to minor translations.",
        "direct_plagiarism_en": "Convolutional networks exploit spatial local correlation by enforcing local connectivity patterns between units of adjacent layers. Receptive fields guarantee that units develop specialized responses to local features like edges, corners, and textures, which are then combined into high-level representations.",
        "human_paraphrase_en": "By restricting neural connections to localized receptive fields, convolutional networks take advantage of spatial proximity in images. Initial layers learn primitive patterns like edges and textures, which subsequent stages assemble into abstract conceptual features.",
        "ai_paraphrase_en": "Spatial inductive biases are embedded within convolutional neural networks via localized receptive fields and shared kernel weights. This architectural design enables the hierarchical abstraction of visual information, transitioning from low-level edge detection to sophisticated semantic pattern recognition.",
        "cross_lingual_fr": "Les réseaux de neurones convolutifs exploitent les corrélations spatiales locales en imposant un schéma de connectivité restreint entre neurones adjacents. Leurs champs récepteurs spécialisent la détection de caractéristiques élémentaires comme les contours et textures avant d'agréger ces motifs en représentations abstraites.",
        "summary_en": "CNNs utilize localized receptive fields to hierarchically extract spatial image features from edges to abstract object representations."
    },
    {
        "source_id": "topic_rlhf_alignment_04",
        "domain": "AI Safety & Alignment",
        "original_en": "Reinforcement Learning from Human Feedback aligns generative language models with user intent by training a reward model on pairwise human preference judgments. The policy model is then fine-tuned using proximal policy optimization to maximize this predicted human reward while penalizing divergence from the base model.",
        "same_topic_independent_en": "Aligning foundation models involves gathering human evaluations to score model outputs. A surrogate scoring network is trained on these comparisons, after which reinforcement learning algorithms nudge the generator towards higher-rated responses while maintaining linguistic fluency.",
        "direct_plagiarism_en": "Reinforcement Learning from Human Feedback aligns language models with user intentions by training a reward model on pairwise human preference rankings. The generative policy is then tuned using proximal policy optimization to maximize predicted reward while penalizing drift from the reference model.",
        "human_paraphrase_en": "To bring generative text models into concordance with human values, a neural reward predictor is trained on comparative preference rankings. Proximal policy optimization then steers the language model toward outputs with elevated reward scores while constraining drift from the initial model.",
        "ai_paraphrase_en": "The RLHF methodology harmonizes large language models with human evaluative standards through the sequential training of a preference-based reward model followed by PPO policy optimization. A Kullback-Leibler penalty is enforced to mitigate catastrophic divergence from the original pre-trained distribution.",
        "cross_lingual_fr": "L'apprentissage par renforcement à partir de rétroactions humaines aligne les modèles de langage génératifs sur les intentions des utilisateurs en entraînant un modèle de récompense sur des jugements de préférence humaine par paires. La politique est ensuite ajustée par optimisation de politique proximale.",
        "summary_en": "RLHF aligns generative models to human preferences using a trained reward model and proximal policy optimization."
    },
    {
        "source_id": "topic_cross_lingual_mt_05",
        "domain": "Cross-Lingual NLP",
        "original_en": "Multilingual sentence representations project diverse natural languages into a unified semantic embedding space where vector distances reflect conceptual similarity rather than surface lexical overlap. This geometric alignment allows zero-shot cross-lingual transfer across typologically distant language families.",
        "same_topic_independent_en": "Modern polyglot encoders are trained to represent parallel sentences from different idioms using virtually identical high-dimensional coordinates. Because meaning is decoupled from spelling, algorithms trained on English data can directly evaluate or categorize texts written in French, Arabic, or German.",
        "direct_plagiarism_en": "Multilingual sentence representations project different natural languages into a unified semantic embedding space where distances reflect conceptual similarity rather than surface lexical overlap. This alignment enables zero-shot cross-lingual transfer across distinct language families.",
        "human_paraphrase_en": "By mapping multiple languages into an identical high-dimensional semantic space, multilingual embedding models ensure that spatial closeness corresponds to equivalent meaning. This architecture empowers classifiers trained on one language to generalize to others without localized retraining.",
        "ai_paraphrase_en": "Universal multilingual encoders facilitate cross-lingual transfer by mapping heterogeneous linguistic inputs into a shared latent metric space. Consequently, semantic equivalence is preserved geometrically, allowing zero-shot downstream task execution irrespective of source vocabulary differences.",
        "cross_lingual_fr": "Les représentations de phrases multilingues projettent diverses langues naturelles dans un espace de plongement sémantique unifié où les distances vectorielles reflètent la proximité conceptuelle plutôt que le chevauchement lexical, permettant un transfert multilingue sans réentraînement préalable.",
        "summary_en": "Shared multilingual embedding spaces map sentences from multiple languages together based on meaning, enabling zero-shot cross-lingual transfer."
    },
    {
        "source_id": "topic_gnn_drug_06",
        "domain": "Computational Biology",
        "original_en": "Graph neural networks model molecular structures by representing atoms as nodes and chemical bonds as edges, updating node states through iterative message-passing phases. This topological formulation captures quantum chemical affinities and spatial geometries essential for predicting drug-target binding interactions.",
        "same_topic_independent_en": "Predicting bioactivity in pharmaceutical chemistry benefits from graph representations where atomic elements exchange local information with neighboring bonded atoms. Successive message aggregation layers compute permutation-invariant fingerprints that accurately predict therapeutic efficacy and toxicity profiles.",
        "direct_plagiarism_en": "Graph neural networks model molecular structures by treating atoms as nodes and chemical bonds as edges, updating node states through iterative message-passing. This formulation captures chemical affinities and spatial geometries necessary for predicting drug-target binding interactions.",
        "human_paraphrase_en": "By formalizing molecules as graph structures where nodes represent atoms and edges depict covalent bonds, graph neural networks aggregate structural information via message passing. This preserves crucial 3D spatial properties needed to forecast binding affinities with biological targets.",
        "ai_paraphrase_en": "The computational modeling of pharmacological compounds via graph neural networks formalizes chemical topologies as relational graphs. Through iterative neighborhood message-passing paradigms, the network preserves stereochemical and spatial properties critical for binding affinity estimation.",
        "cross_lingual_fr": "Les réseaux de neurones sur graphes modélisent les structures moléculaires en représentant les atomes sous forme de nœuds et les liaisons chimiques comme des arêtes, actualisant l'état des nœuds par passage de messages pour prédire les affinités de liaison médicament-cible.",
        "summary_en": "Graph neural networks use message passing over molecular graphs to predict chemical affinities and drug-target binding interactions."
    },
    {
        "source_id": "topic_federated_learning_07",
        "domain": "Distributed Systems & Privacy",
        "original_en": "Federated learning is a decentralized machine learning paradigm that trains an algorithm across multiple edge devices holding local data samples without exchanging them. Clients compute model updates locally and transmit only parameter gradients to a centralized server for aggregation via algorithms such as Federated Averaging.",
        "same_topic_independent_en": "To protect sensitive records in medical and mobile environments, collaborative model training can be conducted without pooling raw files. Participating nodes optimize models on their private hardware and upload summary weight vectors to an orchestrator that computes a consensus update.",
        "direct_plagiarism_en": "Federated learning is a decentralized learning paradigm that trains an algorithm across multiple edge devices holding local data samples without exchanging them. Clients compute updates locally and transmit only parameter gradients to a central server for aggregation using Federated Averaging.",
        "human_paraphrase_en": "Rather than centralizing sensitive user data, federated learning conducts model training across distributed client devices. Each local participant computes gradient updates on their own hardware, sending only parameter adjustments to a central coordinator for consensus averaging.",
        "ai_paraphrase_en": "Federated learning resolves data governance and privacy constraints by distributing model optimization directly to edge hardware. By restricting inter-node communication strictly to encrypted parameter differentials aggregated via FedAvg, raw proprietary data remains strictly local.",
        "cross_lingual_fr": "L'apprentissage fédéré est un paradigme d'apprentissage automatique décentralisé qui entraîne un algorithme sur de multiples terminaux détenant des données locales sans les échanger. Les clients calculent des mises à jour locales et transmettent uniquement les gradients à un serveur central pour agrégation.",
        "summary_en": "Federated learning trains models across decentralized edge devices by aggregating gradient updates on a central server without centralizing raw data."
    },
    {
        "source_id": "topic_contrastive_learning_08",
        "domain": "Self-Supervised Learning",
        "original_en": "Contrastive self-supervised learning trains representation encoders by pulling together augmented views of the same image in the embedding space while pushing apart representations of distinct images using the InfoNCE loss objective. This objective forces the latent representation to capture invariant semantic attributes.",
        "same_topic_independent_en": "Without requiring annotated labels, visual representations can be learned by establishing invariance to transformations. By maximizing mutual information between randomly cropped and recolored versions of identical pictures while penalizing similarity to negative samples, encoders learn robust visual concepts.",
        "direct_plagiarism_en": "Contrastive self-supervised learning trains encoders by pulling together augmented views of the same image in embedding space while pushing apart representations of different images using the InfoNCE loss function. This objective forces latent embeddings to capture invariant semantic attributes.",
        "human_paraphrase_en": "By maximizing cosine agreement between two perturbed versions of a single image and simultaneously penalizing alignment with negative samples, contrastive frameworks train vision encoders to discard superficial distortions and retain foundational semantic features.",
        "ai_paraphrase_en": "Through the mathematical formulation of the InfoNCE contrastive objective, self-supervised networks optimize representations by maximizing agreement between stochastically augmented views of congruent instances while systematically repelling disparate negative instances across the metric space.",
        "cross_lingual_fr": "L'apprentissage auto-supervisé contrastif entraîne des encodeurs de représentations en rapprochant les vues augmentées d'une même image dans l'espace latent tout en repoussant les représentations d'images distinctes au moyen de la fonction de perte InfoNCE.",
        "summary_en": "Contrastive learning optimizes encoders using InfoNCE loss to pull augmented views of the same instance together and push distinct instances apart."
    },
    {
        "source_id": "topic_quantum_shor_09",
        "domain": "Quantum Information",
        "original_en": "Shor's algorithm solves the integer factorization problem in polynomial time on a quantum computer by utilizing quantum phase estimation to determine the period of a modular exponentiation function. This exponential speedup over classical algorithms poses a direct threat to public-key cryptographic systems like RSA.",
        "same_topic_independent_en": "Asymmetric cryptography depends heavily on the computational intractability of decomposing large composite integers into prime factors. A quantum processor implementing the quantum Fourier transform can evaluate periodicities exponentially faster than the best known classical number field sieves.",
        "direct_plagiarism_en": "Shor's algorithm solves integer factorization in polynomial time on a quantum computer by using quantum phase estimation to find the period of a modular exponentiation function. This exponential speedup over classical algorithms represents a direct threat to public-key cryptography like RSA.",
        "human_paraphrase_en": "By exploiting the quantum Fourier transform to detect the periodicity of modular exponentiation, Shor's quantum algorithm can factor large composite numbers in polynomial time, fundamentally undermining the security guarantees of RSA encryption.",
        "ai_paraphrase_en": "Operating on principles of quantum superposition and phase estimation, Shor's algorithm reduces the integer factorization problem from exponential to polynomial time complexity. This quantum algorithmic capability jeopardizes the mathematical foundations of classical asymmetric cryptosystems.",
        "cross_lingual_fr": "L'algorithme de Shor résout le problème de la factorisation des entiers en temps polynomial sur un ordinateur quantique en utilisant l'estimation de phase quantique pour déterminer la période d'une fonction d'exponentiation modulaire, menaçant la cryptographie RSA.",
        "summary_en": "Shor's quantum algorithm factors integers in polynomial time via phase estimation, presenting an exponential speedup that challenges classical RSA security."
    },
    {
        "source_id": "topic_smart_grid_renewables_10",
        "domain": "Energy Engineering",
        "original_en": "Integrating intermittent renewable energy sources such as solar photovoltaics and wind turbines into national electrical grids requires automated demand-response algorithms and high-capacity battery energy storage systems to maintain frequency stability and balance generation with instantaneous consumption.",
        "same_topic_independent_en": "The transition to clean electricity introduces volatility due to fluctuating weather patterns. Utility providers deploy smart meters, fast-ramping gas reserves, and utility-scale lithium-ion facilities to prevent voltage sag and preserve grid synchronization when sunlight or breezes decline.",
        "direct_plagiarism_en": "Integrating intermittent renewable sources like solar photovoltaics and wind turbines into electrical grids requires automated demand-response systems and high-capacity battery storage to maintain frequency stability and balance generation with instantaneous consumption.",
        "human_paraphrase_en": "Because solar and wind generation vary with weather conditions, incorporating them into the electric grid demands dynamic demand-side management and industrial energy storage solutions to ensure continuous grid stabilization and frequency regulation.",
        "ai_paraphrase_en": "The operational assimilation of stochastic renewable generation profiles into electrical grids necessitates advanced demand-side orchestration coupled with electrochemical storage infrastructure. These mechanisms mitigate frequency perturbations and synchronize dynamic loads with volatile energy supplies.",
        "cross_lingual_fr": "L'intégration de sources d'énergie renouvelable intermittentes comme le solaire photovoltaïque et les éoliennes dans les réseaux électriques nécessite des algorithmes de réponse à la demande et des systèmes de stockage par batterie pour maintenir la stabilité de fréquence.",
        "summary_en": "Integrating fluctuating solar and wind power into electricity grids requires demand-response systems and energy storage to ensure grid frequency stability."
    },
    {
        "source_id": "topic_crispr_gene_11",
        "domain": "Biotechnology & Genetics",
        "original_en": "The CRISPR-Cas9 genome editing mechanism utilizes a single guide RNA molecule to direct the Cas9 endonuclease to a complementary target sequence adjacent to a protospacer adjacent motif, inducing a targeted double-strand break that is subsequently repaired by cellular repair pathways.",
        "same_topic_independent_en": "Precision genetic alterations can be engineered using molecular scissors derived from bacterial immune systems. An artificial RNA sequence locates the genomic locus of interest, enabling an enzyme to cleave the DNA strand, which triggers endogenous non-homologous end joining or homologous recombination.",
        "direct_plagiarism_en": "The CRISPR-Cas9 genome editing system uses a single guide RNA to direct the Cas9 endonuclease to a complementary target sequence adjacent to a protospacer adjacent motif, inducing a double-strand break that is repaired by cellular mechanisms.",
        "human_paraphrase_en": "In CRISPR-Cas9 editing, a custom guide RNA leads the Cas9 protein to a matching DNA sequence near a PAM site, creating a clean double-stranded cleavage that prompts the host cell to execute endogenous repair mechanisms.",
        "ai_paraphrase_en": "Targeted genomic modification via CRISPR-Cas9 hinges upon guide-RNA-mediated localization of the Cas9 endonuclease to specific nucleotide sequences bordered by a PAM motif. The resulting double-stranded lesion activates endogenous cellular DNA repair cascades.",
        "cross_lingual_fr": "Le mécanisme d'édition génomique CRISPR-Cas9 utilise un ARN guide pour diriger l'endonucléase Cas9 vers une séquence cible complémentaire adjacente à un motif PAM, induisant une cassure double brin ciblée réparée ensuite par la cellule.",
        "summary_en": "CRISPR-Cas9 uses a guide RNA to direct an endonuclease to induce targeted DNA double-strand breaks for precision genome modification."
    },
    {
        "source_id": "topic_differential_privacy_12",
        "domain": "Data Privacy & Cryptography",
        "original_en": "Differential privacy provides mathematically rigorous privacy guarantees by injecting calibrated statistical noise, typically drawn from a Laplace or Gaussian distribution, into computational query responses or parameter updates. This mechanism bounds the probability of an observer determining whether any specific individual participated in the dataset.",
        "same_topic_independent_en": "Statistical disclosure control protects personal databases by obscuring exact outputs. By introducing randomized perturbation proportional to the global sensitivity of a query, individual records cannot be reverse-engineered with certainty, even when attackers possess arbitrary background knowledge.",
        "direct_plagiarism_en": "Differential privacy offers rigorous mathematical privacy guarantees by injecting calibrated statistical noise, typically drawn from Laplace or Gaussian distributions, into query results or parameter updates. This bounds the likelihood of an observer determining if an individual's record exists in the database.",
        "human_paraphrase_en": "By adding calculated mathematical noise from Gaussian or Laplace distributions to database queries, differential privacy ensures that the inclusion or omission of any single record does not meaningfully alter the published analytical output.",
        "ai_paraphrase_en": "Formalizing information theoretic protection, differential privacy introduces bounded perturbations derived from probability distributions to mask individual contributions. This theoretical framework prevents statistical re-identification attacks regardless of external auxiliary datasets.",
        "cross_lingual_fr": "La confidentialité différentielle offre des garanties mathématiques rigoureuses en injectant un bruit statistique calibré, généralement issu d'une loi de Laplace ou gaussienne, dans les réponses aux requêtes afin de borner la probabilité d'identifier un individu spécifique.",
        "summary_en": "Differential privacy injects calibrated noise into query outputs to mathematically bound the probability of identifying individual dataset participants."
    }
]

def generate_full_dataset() -> List[DatasetItem]:
    items: List[DatasetItem] = []

    # 1. Intra-topic relationships (Labels 1, 2, 3, 4, 5, 6)
    for topic in TOPIC_DATA:
        src_id = topic["source_id"]
        orig_en = topic["original_en"]

        # Label 2: Direct plagiarism (Verbatim / near verbatim)
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["direct_plagiarism_en"],
            label=2,
            language_1="en",
            language_2="en",
            transformation_type="verbatim_copy",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "heuristic_direct"}
        ))

        # Label 3: Human paraphrase
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["human_paraphrase_en"],
            label=3,
            language_1="en",
            language_2="en",
            transformation_type="human_paraphrase",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "human_expert"}
        ))

        # Label 4: AI-generated paraphrase
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["ai_paraphrase_en"],
            label=4,
            language_1="en",
            language_2="en",
            transformation_type="ai_paraphrase",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "llm_syntactic_rewrite"}
        ))

        # Label 5: Cross-lingual paraphrase (EN -> FR and FR -> EN)
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["cross_lingual_fr"],
            label=5,
            language_1="en",
            language_2="fr",
            transformation_type="cross_lingual_translation",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "multilingual_academic_translator"}
        ))
        items.append(DatasetItem(
            text_1=topic["cross_lingual_fr"],
            text_2=topic["human_paraphrase_en"],
            label=5,
            language_1="fr",
            language_2="en",
            transformation_type="cross_lingual_translation",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "multilingual_academic_translator"}
        ))

        # Label 6: Summarized or structurally modified
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["summary_en"],
            label=6,
            language_1="en",
            language_2="en",
            transformation_type="abstractive_summarization",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "summary_extractor"}
        ))

        # Label 1: Same topic but independently written
        items.append(DatasetItem(
            text_1=orig_en,
            text_2=topic["same_topic_independent_en"],
            label=1,
            language_1="en",
            language_2="en",
            transformation_type="same_topic_independent",
            source_id=src_id,
            metadata={"domain": topic["domain"], "generator": "independent_scholar_author"}
        ))

    # 2. Inter-topic relationships: Label 0 (Completely Independent writing)
    # Pair each topic with an unrelated topic
    n_topics = len(TOPIC_DATA)
    for i in range(n_topics):
        t1 = TOPIC_DATA[i]
        for offset in [1, 2, 3]:
            j = (i + offset) % n_topics
            t2 = TOPIC_DATA[j]
            items.append(DatasetItem(
                text_1=t1["original_en"],
                text_2=t2["same_topic_independent_en"],
                label=0,
                language_1="en",
                language_2="en",
                transformation_type="independent_different_topics",
                source_id=f"{t1['source_id']}__vs__{t2['source_id']}",
                metadata={"topic_1": t1["domain"], "topic_2": t2["domain"], "generator": "disjoint_sampling"}
            ))

    return items

def main():
    manager = DatasetManager()
    raw_items = generate_full_dataset()
    print(f"[*] Generated raw candidate pairs: {len(raw_items)}")

    # Deduplicate
    unique_items = manager.deduplicate(raw_items)
    print(f"[*] Post-deduplication pairs: {len(unique_items)}")

    # Leakage-free Group Split
    train, val, test = manager.split_by_source_leakage_free(
        unique_items, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=42
    )
    print(f"[*] Train set: {len(train)} pairs")
    print(f"[*] Validation set: {len(val)} pairs")
    print(f"[*] Test set: {len(test)} pairs")

    all_split_items = train + val + test
    canonical_file = os.path.join(manager.custom_dir, "benchmark_dataset.jsonl")
    train_file = os.path.join(manager.custom_dir, "train.jsonl")
    val_file = os.path.join(manager.custom_dir, "val.jsonl")
    test_file = os.path.join(manager.custom_dir, "test.jsonl")

    manager.save_jsonl(all_split_items, canonical_file)
    manager.save_jsonl(train, train_file)
    manager.save_jsonl(val, val_file)
    manager.save_jsonl(test, test_file)

    summary = manager.compute_summary_statistics(all_split_items)
    print("\n[+] Dataset Ingestion & Validation Summary:")
    print(json.dumps(summary, indent=2))

    summary_file = os.path.join(manager.custom_dir, "dataset_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
