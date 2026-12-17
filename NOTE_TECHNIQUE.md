# Note technique MaintiDoc — Étape 1

## Choix techniques

- **Python 3.11** : compatibilité avec les bibliothèques multimodales utilisées.
- **LlamaIndex** : représentation des documents extraits sous forme d’objets `Document`
  et point d’extension pour les futurs readers et retrievers.
- **PyMuPDF** : extraction du texte par page et des ressources images.
- **pdfplumber** : extraction tabulaire indépendante.
- **e5-small** : embeddings textuels open source multilingues.
- **CLIP** : représentation croisée texte/image. Le code charge le modèle CLIP configuré
  via Transformers et utilise un modèle compatible en secours.
- **BLIP** : description textuelle des images lors de l’ingestion.
- **PostgreSQL 16 + PGVector** : vecteurs `384` pour le texte et `512` pour les images,
  métadonnées JSONB et filtrage par document.
- **Ollama / Qwen 2.5 3B** : génération locale, CPU possible, aucune dépendance cloud.
- **LangChain** : outils de recherche documentaires et visuels.
- **LangGraph** : agent ReAct extensible disponible dans `maintidoc/agent.py`.
- **FastAPI et Streamlit** : API technique et interface utilisateur.

## Résultats observés sur le PDF de démonstration

Tests exécutés avec le PDF « Attention Is All You Need » :

- 53 passages textuels indexés ;
- 1 tableau détecté ;
- 3 images détectées après correction du chemin CLIP ;
- 5 tests Pytest validés ;
- génération Qwen avec citations vérifiables ;
- API `/health` : `database=ok` ;
- Streamlit HTTP : `200 OK`.

Ces chiffres peuvent varier selon la version PDF ou les bibliothèques d’extraction.

## Réponse RAG

La réponse repose sur les meilleurs passages textuels et images. Les objets de résultat
contiennent le document, la page, le type de contenu et un extrait. Si aucun passage n’est
retrouvé, l’incertitude est explicitement indiquée.

## Architecture évolutive

Cette étape reste compatible avec les prochaines étapes :

- ajouter un reranker adapté ;
- remplacer les appels directs par des nœuds LangGraph ;
- exposer l’historique et les tickets comme outils MCP ;
- appliquer une approbation humaine au contenu exact ;
- ajouter le bot Telegram/Discord ;
- conserver les identités applicatives et les autorisations ;
- mesurer nDCG@5, MRR@10, latence, citations et sécurité sur 150 scénarios.

## Limites

- Le score de rapprochement CLIP peut rechercher une image avec une requête textuelle,
  mais ne garantit pas une interprétation technique complète.
- BLIP peut produire une description imparfaite.
- Qwen peut produire une formulation incorrecte malgré les citations.
- Le modèle ne remplace pas un technicien habilité.
- Aucun contrôle d’autorisation documentaire n’est encore appliqué au niveau L1.
- Aucun ticket, historique ou pilotage d’équipement n’est créé dans cette version.
