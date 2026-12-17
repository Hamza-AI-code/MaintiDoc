# MaintiDoc

MaintiDoc est un MVP d’assistant documentaire technique multimodal pour la maintenance.
La version actuelle couvre l’étape 1 demandée : extraction, indexation, recherche et génération
RAG, avec les capacités multimodales prévues pour le PDF de démonstration.

## Fonctionnalités livrées

- Ingestion PDF avec LlamaIndex `Document`, PyMuPDF et pdfplumber.
- Extraction du texte par page, découpage avec chevauchement et métadonnées.
- Extraction des tableaux avec numéro de page.
- Extraction des images avec descriptions BLIP, embeddings textuels et embeddings CLIP.
- Embeddings textuels open source `intfloat/multilingual-e5-small`.
- Embeddings visuels `clip-ViT-B-32-multilingual-v1`.
- Stockage PostgreSQL 16 + PGVector.
- Recherche textuelle vectorielle et recherche visuelle CLIP.
- Génération locale Qwen 2.5 3B via Ollama.
- Outils LangChain pour recherche documentaire et recherche visuelle.
- LangGraph ReAct disponible comme moteur agentique.
- Interface Streamlit professionnelle.
- API FastAPI `/health`, `/ingest`, `/query` et `/documents`.
- Docker Compose pour PostgreSQL, API et interface.
- Tests Pytest.

## Architecture

```text
PDF
 -> LlamaIndex / PyMuPDF / pdfplumber
 -> textes, tableaux, images
 -> e5-small / CLIP / BLIP
 -> PostgreSQL 16 + PGVector

Streamlit -> LangChain / LangGraph -> Ollama / Qwen
                      |
                 Outils RAG
                      |
              Réponse + citations
```

## Prérequis Windows

- Windows 10/11
- Python 3.11
- Docker Desktop (recommandé)
- Ollama
- PowerShell
- 8 à 16 Go de RAM recommandés

## Installation locale

Depuis PowerShell :

```powershell
cd C:\Users\pc\Desktop\projet_ai

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

Copy-Item .env.example .env
```

Si l’exécution de scripts est bloquée :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## PostgreSQL et Ollama

Option 1 : PostgreSQL avec Docker, Ollama installé directement sous Windows.

```powershell
docker compose up -d postgres
ollama serve
ollama pull qwen2.5:3b
```

Le fichier `.env` doit utiliser `POSTGRES_HOST=localhost`.

Option 2 : lancer toute la solution avec Docker.

```powershell
docker compose up --build
```

Ollama doit être lancé sur Windows. Docker utilise
`http://host.docker.internal:11434`.

## Lance l’application

API :

```powershell
uvicorn maintidoc.api:app --reload --host 127.0.0.1 --port 8000
```

Interface :

```powershell
streamlit run app.py
```

- Interface : <http://localhost:8501>
- API : <http://localhost:8000>
- Documentation API : <http://localhost:8000/docs>

## Premier PDF de test

Le PDF joint est disponible dans `C:\Users\pc\Downloads\attention is all you need.pdf`.
Dans Streamlit, importer ce fichier avec **Ingestion**, puis poser une question.

Exemples :

- Quelle architecture le document propose-t-il ?
- Expliquez le mécanisme d’attention produit-par-clé-valeur.
- Quels sont les scores BLEU du modèle Transformer ?
- Combien de têtes d’attention utilisent le modèle de base ?
- Comparez l’auto-attention aux réseaux récurrents.

## API

Indexer un PDF :

```powershell
curl.exe -F "file=@C:\Users\pc\Downloads\attention is all you need.pdf" http://localhost:8000/ingest
```

Interroger :

```powershell
curl.exe -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{\"question\":\"Qu’est-ce que l’attention multi-têtes ?\",\"top_k\":5,\"modality\":\"all\"}'
```

## Tests

```powershell
python -m pytest -q
```

Les tests unitaires couvrent les schémas Pydantic et le découpage documentaire.
Les tests avec services doivent avoir PostgreSQL et Ollama démarrés.

## Structure

```text
app.py                 Interface Streamlit
maintidoc/
  api.py               API FastAPI
  agent.py             Agent LangChain/LangGraph
  config.py            Configuration
  db.py                PGVector/PostgreSQL
  embeddings.py        e5, CLIP
  ingestion.py         Extraction PDF et indexation
  rag.py               Outils RAG et génération
  retrieval.py         Recherche textuelle/visuelle
  models.py            Schémas Pydantic
docker/                Initialisation PostgreSQL
tests/                 Tests Pytest
```

## Évolutions prévues

Les étapes suivantes peuvent se greffer sur cette base :

- adaptation et comparaison d’un reranker ;
- LangGraph avec états et interruptions ;
- MCP pour l’historique et les tickets ;
- approbation humaine exacte et idempotence ;
- API d’identité et autorisations ;
- Telegram ou Discord ;
- fine-tuning ;
- Docker Compose complet.

## Limites

- Le document doit être autorisé et présent dans le corpus indexé.
- CLIP extrait les figures même si BLIP ne parvient pas à générer une légende.
- La génération locale dépend d’Ollama.
- Première exécution des modèles : téléchargement et charge mémoire initiaux.
- Le corpus doit être ré-indexé après modification du PDF.
- L’assistant ne pilote aucune machine et ne fournit aucun diagnostic garanti.
- Aucun ticket n’est créé dans cette version.

## Sécurité

- Ne stockez pas de clés dans le dépôt.
- Limitez les comptes PostgreSQL aux opérations nécessaires.
- Utilisez un corpus et des métadonnées d’autorisation en production.
- Journalisez les actions sans copier inutilement les documents ou données personnelles.

---

## Application Screenshots

### 1. PDF Document Ingestion

Importing and indexing PDF documents, extracting text, tables and images.

![MaintiDoc PDF Ingestion](docs/screenshots/ingestion.png)

### 2. Intelligent Assistant — Questions and Answers

Asking technical questions and receiving contextualized answers generated by Qwen through Ollama.

![MaintiDoc Questions and Answers](docs/screenshots/questions-reponses.png)

### 3. Document Corpus

Viewing indexed documents and their extracted content.

![MaintiDoc Document Corpus](docs/screenshots/corpus-documentaire.png)

### 4. Search Results and References

Displaying retrieved information with references to the original PDF pages and extracted content.

![MaintiDoc Results and References](docs/screenshots/resultats-references.png)
