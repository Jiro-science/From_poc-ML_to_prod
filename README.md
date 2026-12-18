# From POC to Prod — Prédiction de tags StackOverflow

Prédire les tags d'une question StackOverflow à partir de son titre (multi-label, 50 tags les plus fréquents).
Deux approches comparées sur le même protocole : **TF-IDF + régression logistique** et **fine-tuning d'un transformer**
(`sentence-transformers/all-mpnet-base-v2`), **versionnées**, servies par une **API FastAPI** et une
**interface Streamlit**, déployées comme **deux micro-services Docker**.

## Workflow + stack

```mermaid
flowchart TD
    M["Models<br/>train.py, compress.py<br/>scikit-learn, PyTorch, ONNX"] -->|"nouvelle version v(N+1)"| T{"Tests automatiques<br/>inférence + précision"}
    T -->|échec| X["Rien n'est publié"]
    T -->|réussite| S["Saved models<br/>Hugging Face Hub"]
    S -->|"toutes les 5 min : téléchargée, testée, servie"| A["API<br/>FastAPI + Docker, sur Render"]
    A -->|"/v1 : modèles, versions, seuils, métriques, prédictions"| F["Frontend<br/>Streamlit + Docker, sur Render"]
    A -.-> R["Acceptance on Render<br/>GitHub Actions, chaque jour"]
    F -.-> R
```

| Règle | Comment elle est respectée |
|---|---|
| Peu de code sur Render | API : 3 fichiers, front : 1 fichier ; ni entraînement ni données |
| Aucune info du front hors API | `ui.py` lit tout dans `/v1` ; un test refuse tout nom de modèle ou score écrit en dur |
| Nouveau modèle sans modifier l'API ni Streamlit | synchronisation avec le Hub, voir *Déployer un nouveau modèle* |

## Structure

```
data/stackoverflow_posts.csv                    données (1 ligne = 1 couple post/tag)
src/tagging.py                                  préparation des données, split, seuil, métriques (partagés)
src/predict_position_title_stackoverflow.ipynb  POC : EDA, deux approches, comparaison
src/models.py                                   modèles servis (TF-IDF, transformer ONNX) + registre des versions
src/transformer.py                              transformer complet (PyTorch) : fine-tuning, checkpoints
src/train.py                                    entraîne : chaque exécution crée une nouvelle version
src/compress.py                                 compresse le transformer pour la production (nouvelle version ONNX)
src/checks.py, src/quality.py                   tests techniques d'une version : inférence, précision
src/tfidf.py                                    entraînement du TF-IDF
src/api.py                                      API FastAPI (question unique + fichier, choix de la version)
src/ui.py                                       interface web Streamlit (appelle l'API)
run.py                                          lance l'API + l'interface en local, sans Docker
scripts/import_model.py                         transforme un modèle de n'importe quel format en version servable
scripts/add_simple_models.py                    entraîne et versionne des modèles simples (scikit-learn)
scripts/upload_models.py                        teste les nouvelles versions puis les publie sur le Hub Hugging Face
docker/api.Dockerfile, docker/ui.Dockerfile     une image par service
docker-compose.yml                              les deux services en local, avec les limites de l'hébergement
render.yaml                                     déploiement sur Render (Blueprint)
requirements/api.txt, requirements/ui.txt       dépendances (versions figées) de chaque service
tests/                                          tests de l'API, de l'interface, des versions et du modèle déployé
models/                                         versions des modèles (non versionnées dans git, publiées sur le Hub)
```

## Installation (développement)

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt                      # les deux services + PyTorch, ONNX, pytest, jupyter
```

## 1. Entraîner, versionner, compresser

```bash
python src/train.py --model tfidf                          # nouvelle version models/tfidf/v<N> (quelques secondes)
python src/train.py --model tfidf --tfidf-features word    # variante plus légère (mots seuls)
python src/train.py --model transformer                    # fine-tuning : ≈ 40 min sur CPU, ≈ 2 min sur GPU
python src/compress.py                                     # nouvelle version models/transformer/v<N> (≈ 3 min)
```

### Versions des modèles

```
models/tfidf/v1/, v2/ …               une version = un dossier : poids + meta.json
models/transformer/v1/, v2/ …         (description, date, seuil, métriques de validation et de test)
models/checkpoints/transformer/       checkpoint PyTorch du fine-tuning (meilleur epoch), source de compress.py
```

- Chaque entraînement ou compression crée une **nouvelle version** : rien n'est écrasé.
- **Production** = la version la plus performante **sur la validation** (precision@1 ; à égalité, la plus récente).
  Une nouvelle version ne passe en production que si elle fait mieux ; le test sert seulement à mesurer.
- **Ajout dynamique** : l'API en ligne cherche les nouvelles versions sur le Hub toutes les 5 min (`SYNC_INTERVAL`)
  ou sur demande (`POST /v1/models/refresh`, bouton de l'interface). Chacune est téléchargée, **testée**, puis servie
  ou refusée, sans nouveau build ni redémarrage. Retirer une version du Hub la retire de l'API (rollback).
  Un nouveau modèle (`models/<nom>/v1/`, format TF-IDF/joblib ou ONNX) apparaît de la même façon.
- Les autres versions restent **utilisables pour comparer** : `?version=v1` dans l'API, menu *Version* dans l'interface.
  Elles sont chargées à la demande (une seule à la fois en plus de la production, pour tenir dans 512 Mo).

| Version | Description | val P@1 | test P@1 | micro-F1 | |
|---|---|---|---|---|---|
| tfidf v1 | TF-IDF mots + caractères | 0.646 | 0.651 | 0.575 | **production** |
| tfidf v2 | TF-IDF mots seuls (plus léger) | 0.605 | 0.604 | 0.518 | |
| transformer v1 | MPNet compressé, tout en int8 | 0.683 | 0.690 | 0.596 | |
| transformer v2 | MPNet compressé, int8 sauf 12 couches | 0.707 | 0.716 | 0.608 | **production** |

### Déployer un nouveau modèle, sans modifier l'API ni Streamlit

1. Importer le modèle : le script reconnaît le format, règle le seuil sur la validation, mesure les métriques et
   crée `models/<nom>/v<N>/`.
   ```bash
   python scripts/import_model.py chemin/du/modele --name mon-modele --label "Mon modèle"
   ```
2. Publier : `python scripts/upload_models.py <repo> --api <url>` (tests, publication, prise en compte par l'API).

| Format du modèle | Traitement |
|---|---|
| scikit-learn : `.joblib`, `.pkl`, `.pickle` | servi directement (`predict_proba` ou `decision_function`) |
| ONNX : `.onnx`, avec `tokenizer.json` s'il lit des tokens | servi directement |
| PyTorch / Hugging Face : dossier avec `config.json` | converti automatiquement en ONNX int8 |
| TensorFlow/Keras, XGBoost, LightGBM… | à exporter en ONNX avec leur outil (`tf2onnx`, `onnxmltools`), puis importer |
| tout autre format | dossier avec un adaptateur `model.py` : `load(dossier)` renvoie une fonction titres → scores |

Limites en ligne (512 Mo de RAM) : 400 Mo de poids par modèle, et seules les librairies de `requirements/api.txt` sont
disponibles, y compris pour un `model.py`. La publication refuse un modèle qui ne les respecte pas. Un `.pkl` ou un
`model.py` exécute du code dans l'API : ne publier que des modèles de confiance.

**Modèles simples** (scikit-learn, quelques secondes sur CPU), en deux commandes et sans toucher à l'API ni au front :

```bash
python scripts/add_simple_models.py                # Naive Bayes, SVM linéaire ; une ligne dans RECIPES par modèle de plus
python scripts/upload_models.py Jiro-science/stackoverflow-tagger --api https://stackoverflow-tagger-api-5v5y.onrender.com
```

Pour en retirer un : supprimer `models/<nom>/`, puis relancer la dernière commande.

L'API n'embarque que trois fichiers (`api.py`, `models.py`, `checks.py`) et le front un seul (`ui.py`), qui n'affiche
que des informations fournies par l'API.

### Compression pour la production

L'hébergement gratuit offre 512 Mo de RAM et 0,1 CPU, alors que le transformer PyTorch en demande ~860 Mo.
`compress.py` l'exporte en ONNX (exécuté par onnxruntime, sans PyTorch) et quantifie ses poids en int8, sauf les
12 couches les plus sensibles (2ᵉ couche du réseau feed-forward de chaque bloc) : tout quantifier (transformer v1)
fait passer la precision@1 sous le critère de succès de 70 %. Variantes comparées sur la validation, seuil recalé
sur la validation.

| Transformer | precision@1 (test) | fichier | RAM | temps / question (1 cœur) |
|---|---|---|---|---|
| PyTorch complet (checkpoint) | 0.711 | 418 Mo | ~860 Mo | 103 ms |
| ONNX tout int8 (v1) | 0.690 | 105 Mo | ~180 Mo | 31 ms |
| **ONNX int8 partiel (v2, production)** | **0.716** | 254 Mo | ~330 Mo | 39 ms |

## 2. API

```bash
uvicorn api:app --app-dir src --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | — | état du service, modèles servis, synchronisation, versions refusées |
| `POST /v1/predict` | JSON `{"title": "..."}` | tags suggérés + `top_k` scores, modèle, version et seuil utilisés |
| `POST /v1/predict/compare` | `title` + `candidates` facultatifs (modèle, version, seuil) | une prédiction par candidat (4 au maximum ; par défaut les meilleurs modèles) |
| `GET /v1/models`, `GET /v1/models/{name}` | — | modèles et versions disponibles ; fiche d'un modèle |
| `POST /v1/models/refresh` | — | cherche, teste et ajoute les nouvelles versions |
| `GET /v1/models/{name}/cutoffs` | — | précision et rappel pour chaque seuil (validation) |
| `GET /v1/monitoring` | — | prédictions servies, erreurs, temps de réponse, mémoire |
| `GET /v1/metrics` | — | métriques et avis reçus, par version |
| `GET /v1/tags`, `GET /v1/examples` | — | tags connus du modèle ; titres d'exemple |
| `POST /v1/feedback` | avis sur une prédiction | 201 (fichier `feedback.jsonl` + logs) |
| `POST /v1/predict/batch` | fichier `.csv` (colonne `title`) ou `.txt` (un titre par ligne) | une prédiction par titre |

Paramètres communs : `model` (par défaut le meilleur sur la validation), `version` (la production par défaut),
`threshold` (**cut-off** entre 0 et 1, par défaut celui réglé sur la validation) et `k` (nombre de tags scorés, 3 par
défaut). Le meilleur tag est toujours gardé. `/predict` et `/predict/batch` répondent encore (anciens clients).

```bash
curl -X POST localhost:8000/v1/predict -H "Content-Type: application/json" \
     -d '{"title": "How to merge two dictionaries in Python?"}'
curl -X POST "localhost:8000/v1/predict?model=transformer&version=v1&threshold=0.4" -H "Content-Type: application/json" \
     -d '{"title": "How to merge two dictionaries in Python?"}'
curl -X POST "localhost:8000/v1/predict/batch?model=tfidf&k=2" -F "file=@data/sample_questions.csv"
```

## 3. Interface web (Streamlit)

L'interface n'appelle que l'API (elle ne charge aucun modèle) : lancer d'abord l'API, puis

```bash
streamlit run src/ui.py          # http://localhost:8501
```

- barre latérale : modèle, **version** (la production par défaut), **seuil de décision**, nombre de tags,
  recherche de nouvelles versions ;
- onglet **Une question** : tags suggérés + scores des k meilleurs tags, comparaison des modèles, avis ;
- onglet **Un fichier de questions** : `.csv` (colonne `title`) ou `.txt`, résultats téléchargeables en CSV
  (exemple : `data/sample_questions.csv`) ;
- onglet **Les modèles** : scores des versions en production et historique de toutes les versions.

Adresse de l'API : variable d'environnement `API_URL` (défaut `http://127.0.0.1:8000`).

Les deux en une commande, sans Docker : `python run.py` (Ctrl+C arrête les deux).

## 4. Déploiement : deux micro-services Docker sur Render

| Service | Image | Contenu |
|---|---|---|
| API | `docker/api.Dockerfile` | FastAPI + toutes les versions servies, **sans PyTorch** (~330 Mo de RAM en production) |
| Interface | `docker/ui.Dockerfile` | Streamlit seul (~55 Mo de RAM), appelle l'API à l'adresse `API_URL` |

Les modèles ne sont pas dans git : ils sont publiés sur le Hub Hugging Face et l'image de l'API les télécharge
à la construction, puis pendant qu'elle tourne (`MODEL_REPO`, par défaut `Jiro-science/stackoverflow-tagger` ; seuls
les dossiers `<modèle>/v<N>` sont téléchargés, pas le checkpoint PyTorch).

1. Tester et publier les modèles (rien n'est publié si une nouvelle version échoue ; token Hugging Face avec droit *write*) :
   ```bash
   hf auth login
   python scripts/upload_models.py Jiro-science/stackoverflow-tagger --api https://stackoverflow-tagger-api-5v5y.onrender.com
   ```
2. Sur render.com : *New → Blueprint*, choisir ce dépôt GitHub. `render.yaml` crée les deux services (offre gratuite)
   et donne à l'interface l'adresse publique de l'API.

Tester les deux services en local, avec les limites de l'offre gratuite de Render (512 Mo, 0,1 CPU) :
```bash
docker compose up --build        # interface http://localhost:8501, API http://localhost:8000/docs
```

Mesuré dans ces conditions : API prête en ≈ 2 min ; ≈ 0,5 s par question avec le transformer ; une ancienne
version du transformer se charge en ≈ 15 s la première fois (mémoire max ≈ 430 Mo) ; fichier de 300 titres :
≈ 3 min avec le transformer, ≈ 1 s avec TF-IDF. Les services gratuits s'endorment après 15 min sans visite.

Pourquoi pas Hugging Face Spaces : les Spaces Docker demandent désormais un abonnement PRO.

### Déploiement automatique

Après un push sur `main`, une CI verte déploie l'API, attend que ce commit soit en ligne, déploie l'interface, puis lance
la recette. Il faut une fois, dans GitHub (*Settings → Secrets and variables → Actions*), les deux *Deploy Hooks* de
Render : `RENDER_DEPLOY_HOOK_API` et `RENDER_DEPLOY_HOOK_UI`. Sans eux, le déploiement reste manuel.

### Exploitation

| Sujet | Fonctionnement |
|---|---|
| Suivi | `GET /v1/monitoring` : volume, erreurs, temps de réponse, mémoire, dérive |
| Dérive | scores des 500 derniers titres comparés à la validation (PSI, alerte à partir de 0,25, dès 100 titres) |
| Avis | conservés dans un dataset Hugging Face privé (`FEEDBACK_REPO`, `HF_TOKEN`), car le disque de Render est effacé |
| Protection | 300 requêtes POST par minute et par adresse (`RATE_LIMIT`) ; clé `ADMIN_KEY` pour `/v1/models/refresh` |

Procédures pas à pas (plusieurs modèles, déploiement, secrets, mesures) : [docs/exploitation.md](docs/exploitation.md).

Analyse des erreurs : [docs/error_analysis.md](docs/error_analysis.md), générée par `scripts/analyze_errors.py`.

## Tests

```bash
pytest -q
```

| Étape | Tests automatiques | Quand |
|---|---|---|
| Modèles (précision) | `test_saved_models.py` : precision@1 recalculée et comparée à `meta.json`, critère ≥ 0,70 | CI, et avant publication |
| Inférence | `checks.smoke_test` : forme et validité des scores | à chaque chargement par l'API, CI |
| Fonctions (tests unitaires) | `test_unit.py` : seuil, métriques, split, lecture de fichiers, avis, téléchargement | CI |
| API et interface | `test_api.py`, `test_dynamic_models.py`, `test_many_models.py` (30 modèles), `test_ui.py` | CI |
| Image Docker | recette sur l'image réelle, limitée à 512 Mo | CI |
| Services en ligne | `test_acceptance.py` : `/health`, versions = celles du Hub, prédictions, seuil | chaque jour et à la demande |

```bash
API_URL=https://stackoverflow-tagger-api-5v5y.onrender.com pytest -m acceptance      # recette sur Render
```

API (routes, erreurs, fichiers, versions), registre (production = meilleure version sur la validation, nouvelles
versions sans écrasement, mémoire bornée), interface (Streamlit AppTest), absence de PyTorch dans l'API déployée,
et critère de succès du transformer en production (precision@1 ≥ 0,70).

## Résultats (test, 578 titres)

| Modèle | precision@1 | micro-F1 | macro-F1 |
|---|---|---|---|
| Baseline (fréquence) | 0.131 | 0.155 | 0.009 |
| TF-IDF + LogReg (tfidf v1) | 0.651 | 0.575 | 0.517 |
| Naive Bayes (naive-bayes v1) | 0.557 | 0.459 | 0.314 |
| SVM linéaire (linear-svm v1) | 0.606 | 0.548 | 0.497 |
| Transformer all-mpnet-base-v2 (PyTorch) | 0.711 | 0.616 | 0.553 |
| **Transformer compressé (transformer v2, en production)** | **0.716** | **0.608** | **0.549** |

Critère de succès (precision@1 ≥ 0,70) : atteint par le transformer, et par sa version compressée en production,
mais de justesse. Une autre exécution de la même recette (le notebook, sur GPU T4) donne 0,683 : sur 578 titres,
l'incertitude est d'environ ±0,04 à 95 %. Le transformer est donc au niveau du seuil plutôt que nettement au-dessus.
Sur 5 seeds fixées à l'avance ([docs/seed_study.json](docs/seed_study.json), version PyTorch), la precision@1 de test est de
**0,705 ± 0,005** (moyenne ± écart-type) et 4 runs sur 5 atteignent 0,70.
La conclusion du notebook détaille cette analyse et la proposition POC → production.
