# TP2 — Régression Linéaire & Régression Logistique

Travaux pratiques de Machine Learning couvrant deux algorithmes de régression supervisée avec **scikit-learn**.

## Contenu

```
├── TP2_Regression_Lineaire_Logistique.ipynb   # Notebook principal
└── datasets/
    ├── auto-mpg.csv                            # Dataset Auto MPG (régression linéaire)
    └── binary.csv                              # Dataset Admission UCLA (régression logistique)
```

## Partie 1 — Régression Linéaire

Prédiction de la consommation de carburant (MPG) à partir du dataset **Auto MPG** :

- Chargement et exploration des données
- Détection et suppression des valeurs manquantes
- Visualisation (pairplot, distribution, heatmap de corrélation)
- Split train/test (70% / 30%)
- Entraînement d'un `LinearRegression`
- Évaluation : R², MSE, RMSE

## Partie 2 — Régression Logistique

Prédiction d'admission universitaire à partir du dataset **Binary (UCLA)** :

- Variables : `gre`, `gpa`, `prestige` → `admit`
- Encodage one-hot de la variable catégorielle `prestige`
- Split train/test (70% / 30%)
- Entraînement d'un `LogisticRegression`
- Évaluation : Accuracy, Matrice de confusion, Rapport de classification

## Résultats

| Modèle | Dataset | Métrique | Score |
|--------|---------|----------|-------|
| Régression Linéaire | Auto MPG | R² | ~0.84 |
| Régression Logistique | Binary Admission | Accuracy | ~0.74 |

## Prérequis

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## Lancer le notebook

```bash
jupyter notebook TP2_Regression_Lineaire_Logistique.ipynb
```

## Technologies

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange)
![Pandas](https://img.shields.io/badge/Pandas-latest-green)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
