# MaintiDoc — assistant documentaire multimodal pour la maintenance

Prototype pédagogique basé sur **LlamaIndex, PostgreSQL/pgvector, CLIP, BLIP, LangChain, Ollama/Qwen et Streamlit**.

MaintiDoc aide à retrouver des passages, tableaux et visuels issus de documents techniques. Il répond avec des références de pages et peut préparer un **brouillon local** de ticket, qui doit être relu et validé par un humain.

> **Sécurité :** cette application ne pilote aucun équipement, ne donne pas d'ordre à une machine et ne remplace pas un technicien habilité. Le brouillon de ticket n'est jamais envoyé à une GMAO.

## 1. Contenu du projet

```text
MaintiDoc/
├── app.py                         # Interface Streamlit
├── maintidoc/
│   ├── agent.py                    # Agent LangChain + outils de recherche
│   ├── config.py                   # Configuration .env
│   ├── database.py                 # PostgreSQL, pgvector et registre
│   ├── indexing.py                 # LlamaIndex + index textuel PGVector
│   ├── pdf_ingestion.py            # Extraction PDF, tableaux et images
│   ├── tickets.py                  # Brouillons locaux à valider
│   └── vision.py                   # CLIP, BLIP et recherche des visuels
├── data/
│   ├── examples/                   # PDF de démonstration fourni
│   ├── uploads/                    # PDF chargés depuis l'interface
│   ├── processed/                  # Images et pages rendues
│   └── tickets/                    # Brouillons JSON locaux
├── docker-compose.yml              # PostgreSQL avec pgvector
├── requirements.txt
├── .env.example
└── README.md
```

## 2. Pré-requis

- Windows 10/11, Linux ou macOS.
- Python **3.11** recommandé.
- Docker Desktop (ou Docker Engine) pour PostgreSQL avec pgvector.
- Ollama installé et démarré localement.
- Connexion Internet lors du premier lancement pour télécharger les modèles Hugging Face et le modèle Ollama.
- Environ 16 Go de RAM recommandés pour utiliser les modèles en local sur CPU. Les modèles plus grands peuvent demander davantage de mémoire.

Le modèle Ollama par défaut est `qwen2.5:3b` afin de commencer avec un modèle relativement léger. Il est configurable dans `.env`.

## 3. Installation sous Windows (PowerShell)

Ouvre PowerShell dans le dossier `MaintiDoc` puis exécute les commandes suivantes.

### Étape A — Environnement Python

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement, ouvre un terminal CMD et utilise :

```cmd
.venv\Scripts\activate.bat
```

### Étape B — Configuration

Crée le fichier `.env` à partir du modèle :

```powershell
Copy-Item .env.example .env
```

Les valeurs par défaut correspondent au `docker-compose.yml` fourni. Pour une première exécution, tu peux conserver ces valeurs.

### Étape C — Démarrer PostgreSQL + pgvector

```powershell
docker compose up -d
```

Vérifie le conteneur :

```powershell
docker compose ps
```

La base écoute sur le port `5433` de ton ordinateur. Le conteneur utilise le port `5432` à l'intérieur.

### Étape D — Démarrer Ollama et télécharger Qwen

Dans un terminal où Ollama est disponible :

```powershell
ollama pull qwen2.5:3b
```

Vérifie que le modèle est présent :

```powershell
ollama list
```

Ollama doit rester démarré pendant l'utilisation de MaintiDoc. Si tu utilises un autre modèle, modifie `OLLAMA_MODEL` dans `.env`.

### Étape E — Lancer l'application

```powershell
streamlit run app.py
```

Streamlit affiche l'adresse locale de l'application dans le terminal (généralement `http://localhost:8501`). Ouvre cette adresse dans ton navigateur.

## 4. Premier test avec le PDF fourni

1. Dans la barre latérale, clique sur **Indexer le PDF de démonstration**.
2. Attends la fin de l'extraction et de l'indexation.
3. Sélectionne le document dans la liste.
4. Pose une question, par exemple :
   - `Résume l'architecture Transformer présentée à la page 3.`
   - `Quels sont les composants du mécanisme Multi-Head Attention ?`
   - `Retrouve les pages qui contiennent des tableaux de résultats.`
5. Déplie **Outils utilisés par l'agent et résultats** pour voir les passages récupérés et les outils sélectionnés.

Le premier chargement peut être long : l'application télécharge les modèles d'embeddings et CLIP. BLIP est téléchargé uniquement si l'option de descriptions d'images est activée dans la barre latérale.

### Attention au document d'exemple

Le fichier `attention_is_all_you_need.pdf` est un article de recherche sur le Transformer, **pas un manuel de maintenance industrielle**. Il permet de vérifier que le pipeline sait extraire du texte, un tableau détecté automatiquement, des schémas (notamment aux pages 3 et 4) et retrouver des pages visuellement proches. Il ne permet pas de tester la signification réelle d'un voyant de machine.

Pour tester un vrai scénario de maintenance, charge un manuel constructeur ou une procédure technique dont tu disposes des droits d'utilisation.

## 5. Architecture technique

### Extraction PDF

- **PyMuPDF** : extrait le texte page par page, les images embarquées et rend chaque page en image. Le rendu de page permet aussi de conserver les schémas vectoriels qui ne sont pas toujours des images intégrées au PDF.
- **pdfplumber** : détecte les tableaux et convertit leurs cellules en texte interrogeable.
- Les métadonnées conservent le nom du fichier, le numéro de page et le type de contenu.

### Indexation textuelle

- **LlamaIndex** découpe les contenus en segments avec `SentenceSplitter`.
- **Hugging Face** fournit des embeddings multilingues avec `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
- **PostgreSQL + pgvector** stocke les vecteurs et les métadonnées. Un index textuel distinct est créé par document.

### Recherche visuelle

- **CLIP** transforme les visuels et les questions textuelles en vecteurs compatibles (512 dimensions). Le code utilise l’encodeur image `sentence-transformers/clip-ViT-B-32` et l’encodeur textuel multilingue `sentence-transformers/clip-ViT-B-32-multilingual-v1`, adapté notamment aux requêtes en français.
- Les vecteurs d'images sont stockés dans la table `maintidoc_visuals` de pgvector.
- **BLIP** peut générer une description textuelle approximative des images. Cette fonction est facultative pour limiter la consommation mémoire ; sans BLIP, l'application conserve une description de contexte (page et type de visuel) et la recherche CLIP reste opérationnelle.
- Une photo fournie par l'utilisateur peut être comparée aux pages et images du PDF. Une similarité visuelle n'est pas une identification certaine d'un composant ou d'un défaut.

### RAG et agent

- L'agent utilise **LangChain** et **ChatOllama**.
- Outils disponibles : recherche dans les textes/tableaux, recherche CLIP des visuels et préparation d'un brouillon de ticket.
- Le modèle peut sélectionner un ou plusieurs outils. Si le modèle local ne renvoie pas d'appel d'outil, un mécanisme de repli effectue une recherche documentaire directe avant de générer la réponse.
- Les passages récupérés incluent les pages sources pour permettre une vérification.

## 6. Ticket de maintenance

L'outil `prepare_maintenance_ticket_draft` sauvegarde un fichier JSON dans `data/tickets/` avec le statut `BROUILLON_A_VALIDER`.

L'application n'envoie pas de ticket à une plateforme externe. Après relecture, un utilisateur peut confirmer l'export local du fichier JSON depuis l'interface. L'intégration d'une GMAO et le mécanisme de validation métier restent à réaliser dans l'étape MCP.

## 7. Étapes du projet

| Étape | État dans ce ZIP | Contenu |
|---|---|---|
| 1 — RAG agentique multimodal | Prototype inclus | Extraction PDF, tableaux, pages-images, embeddings, PGVector, CLIP, BLIP facultatif, Streamlit, LangChain et Qwen/Ollama. |
| 2 — Fine-tuning | À développer | Préparer un jeu de données validé, choisir une méthode d'adaptation et évaluer les résultats. Le fine-tuning n'est pas lancé par ce prototype. |
| 3 — Orchestration agentique et MCP | Partiel / à développer | Les outils LangChain locaux sont présents. Connexion MCP à l'historique des interventions et validation réelle des tickets non intégrées. |
| 4 — Client Web, Telegram/Discord, sécurité et déploiement | À développer | Authentification, rôles, journalisation, déploiement, bot et contrôles de sécurité. |

## 8. Dépannage

**Erreur de connexion PostgreSQL**

```powershell
docker compose ps
docker compose logs postgres
```

Vérifie que Docker tourne et que le port `5433` n'est pas déjà utilisé. Vérifie aussi `DATABASE_URL` dans `.env`.

**Le modèle Ollama n'est pas trouvé**

```powershell
ollama list
ollama pull qwen2.5:3b
```

Vérifie également `OLLAMA_BASE_URL` et `OLLAMA_MODEL` dans `.env`.

**Le premier traitement est très lent**

C'est normal au premier lancement : les poids des modèles peuvent être téléchargés. Désactive l'option BLIP dans la barre latérale si la mémoire est limitée. CLIP reste utilisé pour indexer les visuels.

**Aucun texte n'est extrait**

Ce prototype ne comprend pas encore de moteur OCR complet pour les PDF entièrement scannés. Utilise un PDF contenant du texte sélectionnable ou ajoute une étape OCR dans une évolution du projet.

**Les réponses ne sont pas suffisamment précises**

Vérifie les pages citées, la qualité du manuel et les passages récupérés dans l'expander des outils. Ne traite pas une réponse du modèle comme une procédure approuvée.

## 9. Commandes utiles

Arrêter PostgreSQL :

```powershell
docker compose down
```

Arrêter PostgreSQL et supprimer aussi les données de la base (action destructive) :

```powershell
docker compose down -v
```

Cette dernière commande supprime les index et les métadonnées stockés dans le volume PostgreSQL. Les PDF et images locaux dans `data/` ne sont pas supprimés.
