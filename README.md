# P6 — Détection de fraude avec supervision avancée

![CI](https://github.com/houda-eljirari/P6-fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)

Projet de fin de module DevOps / MLOps : une chaîne **reproductible, versionnée, conteneurisée et automatisée** pour la détection de fraude sur des données tabulaires.

Le projet couvre l'ensemble du cycle de vie du modèle : préparation des données, entraînement, suivi des expériences, déploiement d'une API de scoring, supervision des métriques, détection du Data Drift et gestion des alertes automatiques.

## Contexte

Le projet ne vise pas uniquement la performance du modèle. L'objectif principal est de construire une chaîne MLOps complète, qu'une autre personne peut reproduire à partir du dépôt : données versionnées, entraînement reproductible, suivi des expériences, exécution dans des conteneurs, tests automatiques, puis supervision du modèle déployé.

Une attention particulière est accordée à la détection des dérives de données et à la disponibilité de l'API, afin d'identifier les anomalies susceptibles d'affecter le fonctionnement du système.

## Objectifs

- [x] Versionner les données et artefacts avec DVC.
- [x] Construire un pipeline reproductible (préparation, entraînement).
- [x] Suivre les expériences avec MLflow.
- [x] Exécuter la chaîne dans des conteneurs Docker.
- [x] Automatiser les contrôles avec une CI (tests unitaires, validation du modèle, lint).
- [x] Exposer le modèle via une API de scoring (FastAPI).
- [x] Mettre en place une supervision des métriques (Prometheus, Grafana).
- [x] Détecter les dérives de données (Data Drift) avec le PSI.
- [x] Mettre en place des alertes automatiques avec Prometheus et Alertmanager.

## Technologies

| Rôle | Outils |
|---|---|
| Langage et ML | Python, pandas, NumPy, scikit-learn |
| Versionnement du code | Git, GitHub |
| Versionnement des données | DVC (remote : Google Drive) |
| Suivi des expériences | MLflow |
| API de scoring | FastAPI, Uvicorn |
| Conteneurisation | Docker, Docker Compose |
| Supervision | Prometheus, Grafana |
| Gestion des alertes | Alertmanager |
| Détection de dérive | Population Stability Index (PSI) |
| Qualité et automatisation | pytest, Ruff, GitHub Actions |

## Architecture

L'architecture actuelle est organisée autour de deux chaînes complémentaires : le pipeline de Machine Learning et le système de scoring et de supervision.
```
                         GitHub
                    (Code, CI, DVC)
                           |
                           v
                     Données BAF
                           |
                           v
                     Pipeline DVC
                           |
                           v
                         Prepare
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          train.csv   validation.csv   test.csv
             |             |             |
             +-------------+-------------+
                           |
                           v
                          Train
                           |
                +----------+----------+
                |                     |
                v                     v
           model.joblib          metrics.json
                |                     |
                +----------+----------+
                           |
                           v
                         MLflow
                           |
                           v
                       API FastAPI
                       /          \
                      v            v
                  Scoring      Data Drift
                      |            |
                      +------+-----+
                             |
                             v
                         Prometheus
                        /          \
                       v            v
                   Grafana      Alertmanager
                                    |
                                    v
                           Gestion des alertes
```

Le pipeline prépare les données et entraîne le modèle. L'API FastAPI utilise le modèle généré pour effectuer les prédictions. Prometheus collecte les métriques exposées par l'API et évalue les règles d'alertes. Grafana permet de visualiser les indicateurs, tandis qu'Alertmanager reçoit et regroupe les alertes déclenchées.

## Structure du projet

```text
P6-fraud-detection-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI : tests, lint et contrôles
│
├── data/
│   ├── raw/
│   │   └── baf/
│   │       └── Base.csv.dvc       # Pointeur DVC
│   └──processed/
│      ├── train.csv
│      ├── validation.csv
│      └── test.csv
├── docker/
│   └── Dockerfile                  # Image Docker
│
├── metrics/
│   ├── metrics.json                # Métriques du dernier entraînement
│   └── drift_reference.json        # Distribution de référence du drift
│
├── models/
│   └── model.joblib                # Modèle entraîné
│
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml          # Configuration Prometheus
│   │   └── alert_rules.yml         # Règles d'alertes
│   │
│   └── alertmanager/
│       └── alertmanager.yml        # Configuration Alertmanager
│
├── scripts/
│   └── simulate_traffic.py         # Simulation du trafic API
│
├── src/
│   ├── api/
│   │   ├── main.py                 # API FastAPI
│   │   ├── metrics.py              # Métriques Prometheus
│   │   ├── schemas.py              # Schémas des requêtes
│   │   └── scoring.py              # Logique de scoring
│   │
│   ├── data/
│   │   └── prepare.py              # Préparation des données
│   │
│   ├── models/
│   │   └── train.py                # Entraînement du modèle
│   │
│   └── monitoring/
│       └── drift.py                # Calcul du Data Drift
│
├── tests/                          # Tests automatisés
│
├── dvc.yaml                        # Définition du pipeline
├── dvc.lock                        # Empreintes de la dernière exécution
├── params.yaml                     # Paramètres du pipeline
├── pytest.ini
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Données

| | |
|---|---|
| Jeu de données | Bank Account Fraud (BAF), fichier `Base.csv` |
| Nature | Synthétique, généré à partir d'un jeu réel anonymisé (fraude à l'ouverture de compte bancaire) |
| Taille | 1 000 000 de lignes, 32 colonnes, environ 1,1 % de fraudes |
| Cible | `fraud_bool` (1 = fraude, 0 = légitime) |
| Temps | Colonne `month` (0 à 7), utilisée pour la validation temporelle |
| Source | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 |
| Ressources des auteurs | https://github.com/feedzai/bank-account-fraud · https://arxiv.org/abs/2211.13358 |
| Licence | CC BY-NC-SA 4.0 — https://creativecommons.org/licenses/by-nc-sa/4.0/ |

**Modifications apportées aux données** : les valeurs `-1` de cinq colonnes (`prev_address_months_count`, `current_address_months_count`, `bank_months_count`, `session_length_in_minutes`, `device_distinct_emails_8w`) sont traitées comme des valeurs manquantes.

Les données sont réparties selon un découpage temporel afin de respecter l'ordre chronologique :
- **Entraînement** : mois 0 à 4.
- **Validation** : mois 5.
- **Test** : mois 6 et 7.

Cette stratégie permet d'évaluer le modèle sur des périodes postérieures à celles utilisées pour son entraînement.

Aucune donnée brute n'est stockée directement dans Git.

Les données sont versionnées avec DVC (`data/raw/baf/Base.csv.dvc`). Le projet est strictement non commercial.

### Citation

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022).

*Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.*

Advances in Neural Information Processing Systems.

## Pipeline

Défini dans `dvc.yaml` et configuré par `params.yaml`.

1. **`prepare`** (`src/data/prepare.py`) : remplace les valeurs `-1` par des valeurs manquantes dans les colonnes configurées, puis effectue un découpage temporel des données en trois ensembles : entraînement, validation et test, conformément aux périodes définies dans `params.yaml`.
   - `train.csv` : mois 0 à 4.
   - `validation.csv` : mois 5.
   - `test.csv` : mois 6 à 7.

2. **`train`** (`src/models/train.py`) : réalise le prétraitement des données (imputation par la médiane avec indicateur de valeurs manquantes, normalisation et encodage One-Hot), puis entraîne une régression logistique tenant compte du déséquilibre des classes. Les paramètres, métriques et artefacts du modèle sont suivis avec MLflow. Les principales sorties sont `models/model.joblib` et `metrics/metrics.json`.

Le split est **temporel** : le modèle est entraîné sur les données du passé, validé sur une période ultérieure et évalué sur des données plus récentes.

Les métriques utilisées tiennent compte du fort déséquilibre des classes : PR-AUC, ROC-AUC et rappel à 5 % de faux positifs. L'accuracy n'est pas retenue comme métrique principale, car elle peut être trompeuse avec une proportion de fraudes d'environ 1 %.

## Résultats actuels du modèle

Les performances sont évaluées sur les ensembles de validation et de test à l'aide de métriques adaptées au déséquilibre des classes.

| Métrique | Validation | Test |
|---|---:|---:|
| PR-AUC | 0,146340 | 0,150845 |
| ROC-AUC | 0,874583 | 0,874211 |
| Rappel à 5 % de faux positifs | 0,494685 | 0,484364 |

Le modèle repose sur une régression logistique avec prise en compte du déséquilibre des classes. Il constitue un modèle de référence destiné à démontrer la reproductibilité du pipeline et la supervision du cycle de vie d'un modèle de Machine Learning.

Les métriques détaillées sont enregistrées dans `metrics/metrics.json` et les expériences sont suivies avec MLflow.

## Lancement

### Prérequis

- Git
- Docker Desktop démarré
- Docker Compose
- Python compatible avec les dépendances du projet (pour les tests et la simulation en local)
- Accès aux données versionnées avec DVC, ou téléchargement du dataset depuis Kaggle

### 1. Récupérer le dépôt

```bash
git clone https://github.com/houda-eljirari/P6-fraud-detection-mlops.git
cd P6-fraud-detection-mlops
```

### 2. Récupérer les données (deux possibilités)

**A. Depuis le remote DVC** (nécessite l'accès au Google Drive du projet) :

```bash
dvc pull
```

**B. Depuis Kaggle** (sans accès au remote) : télécharger `Base.csv` depuis la page Kaggle ci-dessus et le placer dans `data/raw/baf/Base.csv`.

Vérifier ensuite son intégrité :

```bash
dvc status
```

Le fichier est accepté si son empreinte correspond à celle référencée dans `data/raw/baf/Base.csv.dvc`.

### 3. Lancer les services

```bash
docker compose up --build -d
```

Le service `pipeline` exécute `dvc repro --force` : préparation des données puis entraînement. L'API démarre après la réussite du pipeline. Prometheus, Grafana et Alertmanager sont ensuite démarrés.

Vérifier l'état des conteneurs :

```bash
docker compose ps
```

### 4. Accéder aux interfaces

| Service | Adresse |
|---|---|
| API FastAPI | http://localhost:8000 |
| Documentation Swagger | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Prometheus Targets | http://localhost:9090/targets |
| Prometheus Alerts | http://localhost:9090/alerts |
| Prometheus Rules | http://localhost:9090/rules |
| Grafana | http://localhost:3000 |
| Alertmanager | http://localhost:9093 |

Les identifiants Grafana configurés pour l'environnement de démonstration sont `admin/admin`, sauf modification de la configuration.

### 5. Lancer les tests et le linter

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install ruff
pytest
ruff check src tests
```

Les tests utilisent des données synthétiques générées à la volée et ne nécessitent pas le téléchargement de `Base.csv`.

Les résultats attendus doivent être vérifiés dans l'environnement d'exécution, notamment le nombre de tests réussis et les éventuels avertissements du linter.

### 6. Consulter les expériences MLflow

Pour consulter les expériences enregistrées, lancer l'interface MLflow avec l'URI de stockage correspondant à l'environnement :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow_docker.db
```

Pour une exécution locale :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrir :

http://localhost:5000

### Variables d'environnement

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `MLFLOW_TRACKING_URI` | Emplacement du suivi des expériences | `sqlite:///mlflow.db` en local, URI configurée dans Docker |
| `MODEL_PATH` | Chemin du modèle entraîné | `models/model.joblib` |
| `THRESHOLD` | Seuil de décision `is_fraud` | `0.5` |
| `DRIFT_BATCH_SIZE` | Nombre de transactions avant calcul du drift | `100` |
| `DRIFT_REFERENCE_PATH` | Chemin de la référence Data Drift | `metrics/drift_reference.json` |

Aucun secret ne doit être stocké dans le dépôt. Les identifiants OAuth du remote DVC sont conservés dans `.dvc/config.local`, ignoré par Git.

### Dépannage

- **`dvc pull` ou `dvc push` échoue avec `module 'lib' has no attribute ...`** : versions incompatibles de `pyOpenSSL` et `cryptography`. Vérifier les versions installées et envisager leur mise à jour.
- **`dvc push` échoue avec `WinError 10054`** : coupure réseau, vérifier la connexion puis relancer la commande.
- **Google affiche « Cette application est bloquée »** : l'identifiant OAuth par défaut de DVC peut être bloqué. Créer son propre identifiant OAuth dans Google Cloud Console et le renseigner avec `dvc remote modify --local`.
- **`Base.csv.dvc` apparaît modifié (`isexec: true`) après un passage dans Docker** : artefact possible du montage de volume sous Windows. Vérifier le diff avant de conserver ou de restaurer le fichier.

## API de scoring

L'API charge `models/model.joblib` au démarrage et expose les endpoints suivants :

| Endpoint | Rôle |
|---|---|
| `GET /health` | Liveness : le processus répond |
| `GET /ready` | Readiness : le modèle est chargé (503 sinon) |
| `POST /predict` | Probabilité de fraude et décision |
| `GET /metrics` | Exposition des métriques au format Prometheus |

Documentation interactive Swagger :

http://localhost:8000/docs

La route `/predict` reçoit les informations d'une transaction et retourne un score de fraude ainsi qu'une décision en fonction du seuil configuré.

Exemple d'appel sous PowerShell :

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/ready
```

Les valeurs `-1` ou `null` des cinq colonnes concernées sont traitées comme des valeurs manquantes, conformément au pipeline de préparation.

Le calcul du Data Drift est secondaire par rapport au scoring : une erreur dans le calcul du drift ne doit pas empêcher l'API de retourner une prédiction.

## Supervision : métriques Prometheus

L'API expose `GET /metrics` au format Prometheus.

Le service Prometheus (`http://localhost:9090`) collecte ces métriques toutes les 5 secondes.

| Métrique | Type | Rôle |
|---|---|---|
| `http_requests_total{method,path,status}` | Compteur | Requêtes reçues, par route et code de statut |
| `http_request_duration_seconds{path}` | Histogramme | Latence de traitement |
| `fraud_predictions_total{decision}` | Compteur | Prédictions `fraud` / `legit` |
| `fraud_score` | Histogramme | Distribution des probabilités de fraude |
| `model_loaded` | Jauge | 1 si le modèle est chargé |
| `data_drift_psi{feature}` | Jauge | Valeur PSI par variable |
| `data_drift_status{feature}` | Jauge | Niveau de Data Drift par variable |
| `data_drift_samples` | Jauge | Nombre de transactions analysées |
| `data_drift_last_check_timestamp` | Jauge | Horodatage du dernier calcul de Data Drift |

Les appels techniques `/health` et `/metrics` ne sont pas comptés dans les métriques de trafic métier.

### Voir les métriques

1. Démarrer les services avec `docker compose up --build -d`.
2. Générer du trafic avec le script de simulation.
3. Ouvrir http://localhost:9090.
4. Vérifier dans **Status > Targets** que la cible `fraud-api` est `UP`.
5. Consulter les métriques dans l'interface Prometheus ou le tableau de bord Grafana.

Exemples de requêtes PromQL :

```promql
sum(rate(http_requests_total{path="/predict"}[1m]))

histogram_quantile(
  0.95,
  sum(rate(http_request_duration_seconds_bucket{path="/predict"}[1m])) by (le)
)

sum(rate(fraud_predictions_total{decision="fraud"}[1m]))
/
sum(rate(fraud_predictions_total[1m]))
```

La dernière requête calcule la proportion de décisions classées comme frauduleuses parmi les prédictions.

## Supervision : Grafana

Grafana permet de visualiser les indicateurs collectés par Prometheus à travers un tableau de bord dédié au projet.

Les principaux panneaux comprennent :

- Le nombre total de prédictions.
- Le score moyen de fraude.
- La répartition des décisions fraude et légitime.
- Les valeurs PSI par variable.
- Le statut de Data Drift par variable.
- Le nombre de transactions analysées lors du dernier calcul.

### Simulation du trafic

Le script `scripts/simulate_traffic.py` permet d'envoyer des transactions à l'API afin d'alimenter les métriques et de tester la supervision.

Exemple :

```bash
python scripts/simulate_traffic.py --n 300 --rate 5 --seed 42
```

Résultat observé lors d'une simulation :

```text
300 requetes envoyees,
40 signalees comme fraude,
0 erreurs
```

Cette simulation a permis d'alimenter les panneaux Grafana et le mécanisme de Data Drift.

Le nombre de décisions classées comme fraude et le score moyen de fraude sont deux indicateurs différents. Ils ne représentent pas directement la précision du modèle.

## Détection du Data Drift

Le projet intègre un mécanisme de détection de dérive des données basé sur le **Population Stability Index (PSI)**.

Le PSI compare la distribution des transactions reçues par l'API à une distribution de référence construite à partir des données d'entraînement.

La référence est enregistrée dans :

```text
metrics/drift_reference.json
```

Le calcul est réalisé par lots de 100 transactions par défaut.

### Interprétation des seuils

| Valeur PSI | Statut | Interprétation |
|---|---|---|
| PSI inférieur à 0,10 | Low | Dérive faible |
| PSI entre 0,10 et 0,25 | Warning | Dérive modérée |
| PSI supérieur ou égal à 0,25 | High | Dérive importante |

Le calcul est effectué sur les variables utilisées pour le suivi de la distribution des données, sans inclure la cible `fraud_bool` ni la variable temporelle `month` dans la référence.

Une dérive importante indique que les données observées s'éloignent de la distribution de référence. Elle ne signifie pas automatiquement que les performances prédictives du modèle ont diminué.

## Alertes automatiques : Prometheus et Alertmanager

Le projet intègre un système d'alertes automatiques reposant sur Prometheus et Alertmanager.

Prometheus évalue les règles définies dans :

```text
monitoring/prometheus/alert_rules.yml
```

Les alertes déclenchées sont transmises à Alertmanager, dont la configuration se trouve dans :

```text
monitoring/alertmanager/alertmanager.yml
```

### Règles d'alertes configurées

| Alerte | Condition | Sévérité |
|---|---|---|
| `APIUnavailable` | API inaccessible (`up == 0`) pendant 30 secondes | Critical |
| `ModelNotLoaded` | Modèle non chargé (`model_loaded == 0`) pendant 30 secondes | Critical |
| `DataDriftHigh` | PSI supérieur ou égal à 0,25 pendant 15 secondes | Critical |
| `DataDriftWarning` | PSI compris entre 0,10 et 0,25 pendant 15 secondes | Warning |
| `DataDriftMonitoringStale` | Aucun nouveau calcul du Data Drift depuis plus de 10 minutes, pendant 30 secondes | Warning |

### Fonctionnement d'Alertmanager

Alertmanager reçoit les alertes de Prometheus et assure leur regroupement selon les paramètres définis dans sa configuration.

La configuration actuelle comprend :

- Un récepteur par défaut.
- Le regroupement par nom d'alerte et niveau de sévérité.
- Un délai initial de regroupement.
- Un intervalle entre les groupes.
- Un délai de répétition des alertes.

Les alertes sont consultables sur :

http://localhost:9093

**Remarque :** la configuration actuelle permet la réception et le regroupement des alertes dans Alertmanager. Les notifications externes, notamment par email, ne sont pas encore configurées.

### Tests réalisés

Plusieurs scénarios ont été exécutés afin de vérifier le fonctionnement du mécanisme de supervision et de gestion des alertes.

**1. Détection d'un Data Drift élevé**

Une simulation de transactions a permis de détecter plusieurs variables présentant un PSI supérieur ou égal à 0,25. Les alertes `DataDriftHigh` ont été déclenchées dans Prometheus.

**2. Détection d'un Data Drift modéré**

Les alertes `DataDriftWarning` ont été déclenchées pour les variables dont le PSI était compris entre 0,10 et 0,25.

**3. Indisponibilité de l'API**

Le service FastAPI a été temporairement arrêté afin de tester la règle `APIUnavailable`. Prometheus a détecté l'indisponibilité et déclenché l'alerte correspondante. Après le redémarrage de l'API, l'alerte a été résolue.

**4. Ancienneté du calcul Data Drift**

L'alerte `DataDriftMonitoringStale` a été déclenchée lorsqu'aucun nouveau calcul du Data Drift n'a été effectué pendant plus de dix minutes. Une nouvelle simulation de transactions a permis d'actualiser le calcul et de résoudre l'alerte.

**5. Vérification de la transmission à Alertmanager**

Les alertes déclenchées par Prometheus ont été retrouvées dans l'interface Alertmanager. Lors du dernier test, les résultats observés étaient :
- 8 alertes `DataDriftHigh` (sévérité Critical).
- 4 alertes `DataDriftWarning` (sévérité Warning).

Ces résultats confirment le fonctionnement de la chaîne de détection, d'évaluation et de transmission des alertes.

Les notifications externes, notamment par e-mail, ne sont pas configurées.

## Reproductibilité

Tout ce qui définit le résultat du pipeline est versionné :

- Le code source, les paramètres (`params.yaml`) et la définition du pipeline (`dvc.yaml`) dans Git.
- Les données dans DVC.
- Les expériences et métriques dans MLflow.
- L'environnement d'exécution dans Docker.

Cette organisation permet de reproduire les étapes de préparation et d'entraînement à partir du dépôt, sous réserve de disposer des données et de la configuration nécessaires.

## État du projet

| Jalon | Contenu | État |
|---|---|---|
| J2 | Dépôt, structure, README, DVC initialisé | Terminé |
| J3 | Pipeline de bout en bout, conteneurisé | Terminé |
| J4 | Données versionnées, expériences tracées, tests et CI | Implémenté |
| J5 | API, supervision, détection de dérive et alertes | Implémenté et testé sur les scénarios décrits |
| J6 | Documentation et préparation de la démonstration | Documentation actualisée |

## Limites connues

- Le modèle est volontairement simple (régression logistique) : il sert de référence pour la chaîne MLOps.
- `dvc pull` nécessite l'accès au Google Drive du projet ; sur une autre machine, le dataset peut être récupéré depuis Kaggle.
- Dans Docker, le tag `git_commit` des runs MLflow peut valoir `unknown` si Git n'est pas disponible dans l'image.
- Le Data Drift est calculé par lots et non transaction par transaction.
- Le PSI mesure les changements de distribution des données, mais ne mesure pas directement la dégradation des performances du modèle.
- Une évaluation réelle de la dégradation des performances nécessite de disposer des labels de vérité terrain après les prédictions.
- Les alertes sont consultables dans Prometheus et Alertmanager, mais les notifications externes par email ne sont pas configurées.
- L'environnement actuel est destiné à une démonstration académique et ne constitue pas un déploiement de production hautement disponible.

## Améliorations possibles

- Configurer l'envoi des alertes par email.
- Ajouter le suivi de la précision, du rappel et des autres métriques métier à partir des labels réels.
- Mettre en place un mécanisme de réentraînement lorsque les dérives sont confirmées.
- Renforcer la sécurité et la disponibilité de l'infrastructure pour un déploiement en production.

## Conclusion

Ce projet met en œuvre une chaîne MLOps complète pour la détection de fraude bancaire, depuis la préparation des données et l'entraînement du modèle jusqu'à son exposition par API et sa supervision.

L'intégration de FastAPI, Prometheus, Grafana et Alertmanager permet de suivre les indicateurs du système, de détecter les dérives de données et de déclencher automatiquement des alertes en cas d'anomalie.

L'ensemble constitue une base reproductible, supervisée et extensible pour un système de détection de fraude.

---

**Projet académique — Master Systèmes Distribués et Intelligence Artificielle (SDIA)**
