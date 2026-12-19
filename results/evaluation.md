# Résultats d'évaluation

## T1 : explicite
**Question :** En quelle année l'architecture transformeur a-t-elle été introduite et dans quel article ?

**Réponse générée (groq/openai/gpt-oss-120b) :**

L’architecture transformeur a été introduite en 2017, dans l’article intitulé « Attention is all you need » de Vaswani et ses co‑auteurs [1][4].

**Sources citées :** [1] 03_transformeur.pdf p.1; [4] 03_transformeur.pdf p.2-3

**Top-k récupérés :**
  - 03_transformeur_c000 (sim=0.845)
  - 02_grand_modele_de_langage_c003 (sim=0.831)
  - 02_grand_modele_de_langage_c004 (sim=0.824)
  - 03_transformeur_c009 (sim=0.823)

## T2 : explicite
**Question :** Qu'est-ce que la génération augmentée de récupération (RAG) ?

**Réponse générée (groq/openai/gpt-oss-120b) :**

La génération augmentée de récupération (RAG, « retrieval‑augmented generation ») est une technique qui améliore les réponses des grands modèles de langage (LLM) en leur permettant d’accéder à des ressources de données supplémentaires, sans nécessiter de ré‑entraînement. Elle intègre un mécanisme de récupération d’informations afin que le modèle puisse exploiter des données externes (par exemple des bases de connaissances internes ou des sources fiables) pour produire des réponses plus précises et vérifiables [1][2].

**Sources citées :** [1] 01_generation_augmentee_recuperation.pdf p.1; [2] 01_generation_augmentee_recuperation.pdf p.2

**Top-k récupérés :**
  - 01_generation_augmentee_recuperation_c000 (sim=0.914)
  - 01_generation_augmentee_recuperation_c007 (sim=0.873)
  - 01_generation_augmentee_recuperation_c017 (sim=0.854)
  - 01_generation_augmentee_recuperation_c003 (sim=0.848)

## T3 : multi-passages
**Question :** Quel est le lien entre les plongements lexicaux, les transformeurs et les grands modèles de langage ?

**Réponse générée (groq/openai/gpt-oss-120b) :**

Les plongements lexicaux sont des vecteurs qui représentent les mots (ou leurs contextes) afin de pouvoir les comparer et en exploiter les relations sémantiques [2][3].  
Dans les grands modèles de langage, ces vecteurs sont fournis comme entrées à une architecture de type transformeur [4]. Le transformeur, grâce à son mécanisme d’attention, traite ces représentations vectorielles pour apprendre des dépendances à longue portée et générer du texte. Ainsi, les transformeurs constituent le socle architectural des grands modèles de langage, qui s’appuient sur des embeddings (plongements lexicaux) pour encoder les mots avant de les exploiter [1][4].

**Sources citées :** [1] 02_grand_modele_de_langage.pdf p.2; [2] 04_plongement_lexical.pdf p.2; [3] 04_plongement_lexical.pdf p.1; [4] 03_transformeur.pdf p.1

**Top-k récupérés :**
  - 02_grand_modele_de_langage_c004 (sim=0.875)
  - 04_plongement_lexical_c007 (sim=0.863)
  - 04_plongement_lexical_c003 (sim=0.861)
  - 03_transformeur_c000 (sim=0.857)

## T4 : reformulation
**Question :** Comment fait-on pour qu'un modèle de langage s'appuie sur des documents externes au lieu de sa seule mémoire ?

**Réponse générée (groq/openai/gpt-oss-120b) :**

On fait appel à la **génération augmentée de récupération (RAG)** : avant de produire une réponse, le LLM interroge un moteur de recherche ou une base de documents afin de récupérer des textes pertinents ; il combine ensuite ces informations externes avec ses connaissances internes pour générer la réponse. Ainsi le modèle ne s’appuie plus uniquement sur la « mémoire » acquise lors de l’entraînement, mais utilise des documents spécifiques au domaine ou à la requête qui ne figuraient pas dans ses données d’entraînement [2].

**Sources citées :** [2] 01_generation_augmentee_recuperation.pdf p.1

**Top-k récupérés :**
  - 02_grand_modele_de_langage_c041 (sim=0.838)
  - 01_generation_augmentee_recuperation_c001 (sim=0.836)
  - 01_generation_augmentee_recuperation_c016 (sim=0.835)
  - 02_grand_modele_de_langage_c000 (sim=0.832)

## T5 : absente
**Question :** Quelle est la recette traditionnelle du couscous tunisien ?

**Réponse générée (None) :**

Je ne dispose pas d'informations suffisantes dans le corpus pour répondre à cette question.

**Sources citées :** aucune

**Top-k récupérés :**
  - 02_grand_modele_de_langage_c015 (sim=0.762, hors seuil)
  - 01_generation_augmentee_recuperation_c005 (sim=0.759, hors seuil)
  - 01_generation_augmentee_recuperation_c014 (sim=0.754, hors seuil)
  - 04_plongement_lexical_c013 (sim=0.753, hors seuil)
