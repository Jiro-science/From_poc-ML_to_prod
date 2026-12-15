# From POC to Prod — Prédiction de tags StackOverflow

Prédire les tags d'une question StackOverflow à partir de son titre (multi-label, 50 tags les plus fréquents).
Deux approches comparées sur le même protocole : **TF-IDF + régression logistique** et **fine-tuning d'un transformer**
(`sentence-transformers/all-mpnet-base-v2`), servies par une **API FastAPI**.

## Structure

```
data/stackoverflow_posts.csv                    données (1 ligne = 1 couple post/tag)
src/tagging.py                                  préparation des données, split, seuil, métriques (partagés)
src/predict_position_title_stackoverflow.ipynb  POC : EDA, deux approches, comparaison
src/models.py                                   les deux modèles : entraînement, sauvegarde (checkpoints), chargement
src/train.py                                    entraîne et sauvegarde les modèles dans models/
src/api.py                                      API FastAPI (question unique + fichier)
src/ui.py                                       interface web Streamlit (appelle l'API)
run.py                                          lance l'API + l'interface en une commande
scripts/upload_models.py                        publie models/ sur le Hub Hugging Face (déploiement)
Dockerfile                                      image de déploiement (Hugging Face Spaces)
tests/                                          tests de l'API et de l'interface (pytest)
models/                                         modèles entraînés (non versionnés, produits par train.py)
```

## Installation

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac : source .venv/bin/activate
pip install -r requirements-dev.txt                  # appli + pytest + jupyter
```

## 1. Entraîner et sauvegarder les modèles

```bash
python src/train.py --model tfidf          # quelques secondes
python src/train.py --model transformer    # ≈ 40 min sur CPU, ≈ 2 min sur GPU
```

Chaque modèle est un dossier `models/<nom>/` : les poids (`model.joblib` pour TF-IDF ;
`model.safetensors` + tokenizer pour le transformer) et `meta.json` (tags, seuil de décision, métriques).
Pour le transformer, le meilleur epoch (precision@1 de validation) est sauvegardé comme **checkpoint** à chaque amélioration.

## Tout lancer en une commande

```bash
python run.py        # API (:8000) + interface (:8501), ouvre le navigateur ; Ctrl+C arrête les deux
```

## 2. API

```bash
uvicorn api:app --app-dir src --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | — | modèles chargés, seuils, métriques |
| `POST /predict` | JSON `{"title": "..."}` | tags suggérés + `top_k` scores |
| `POST /predict/batch` | fichier `.csv` (colonne `title`) ou `.txt` (un titre par ligne) | une prédiction par titre |

Paramètres de requête communs : `model` (`transformer` par défaut s'il est entraîné, sinon `tfidf`) et `k` (nombre de tags scorés, 3 par défaut).

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How to merge two dictionaries in Python?"}'
curl -X POST "localhost:8000/predict/batch?k=2" -F "file=@questions.csv"
```

## 3. Interface web (Streamlit)

L'interface n'appelle que l'API (elle ne charge aucun modèle) : lancer d'abord l'API, puis

```bash
streamlit run src/ui.py          # http://localhost:8501
```

- onglet **Une question** : tags suggérés + scores des k meilleurs tags ;
- onglet **Un fichier de questions** : `.csv` (colonne `title`) ou `.txt`, tableau des résultats téléchargeable en CSV
  (exemple : `data/sample_questions.csv`).

Choix du modèle et de k dans la barre latérale. Adresse de l'API : variable d'environnement `API_URL` (défaut `http://127.0.0.1:8000`).

## 4. Déploiement (Hugging Face Spaces, Docker)

Le Space construit l'image du `Dockerfile` : l'API tourne dans le conteneur (port interne 8000),
l'interface Streamlit est publique (port 7860). Les poids (~450 Mo) ne sont pas dans l'image :
ils sont publiés une fois sur le Hub et téléchargés au premier démarrage.

1. Publier les modèles entraînés (token Hugging Face avec droit *write*) :
   ```bash
   hf auth login
   python scripts/upload_models.py <utilisateur>/stackoverflow-tagger
   ```
2. Créer un Space **Docker** (vide) sur huggingface.co, puis dans *Settings → Variables* :
   `MODEL_REPO = <utilisateur>/stackoverflow-tagger` (et le secret `HF_TOKEN` si ce dépôt est privé).
3. Pousser le code sur le Space (le README du Space doit commencer par l'en-tête YAML `sdk: docker`, `app_port: 7860`).

Tester l'image en local :
```bash
docker build -t stackoverflow-tagger .
docker run -p 7860:7860 -v "$(pwd)/models:/home/user/app/models" stackoverflow-tagger   # http://localhost:7860
```

## Tests

```bash
pytest -q
```

## Résultats (test, 578 titres)

| Modèle | precision@1 | micro-F1 | macro-F1 |
|---|---|---|---|
| Baseline (fréquence) | 0.131 | 0.155 | 0.009 |
| TF-IDF + LogReg | 0.651 | 0.575 | 0.517 |
| **Transformer (all-mpnet-base-v2)** | **0.711** | **0.616** | **0.553** |

Critère de succès (precision@1 ≥ 0,70) : atteint par le transformer.
