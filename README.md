# ProjetJulia

Arbres de décision (CART) et forêts aléatoires appliqués à la santé, implémentés **à la main** en Julia, sans `DecisionTree.jl` ni `RandomForest.jl`.

Jeu de données : [Breast Cancer Coimbra](https://archive.ics.uci.edu/dataset/451/breast+cancer+coimbra) (UCI), 116 patientes, 9 marqueurs sanguins et cliniques.

Deux tâches sont traitées :

| Tâche | Cible | Fichier |
|---|---|---|
| Classification | `Classification` (sain / cancer) | `data/coimbra_clean.csv` |
| Régression | `logLeptin` (log du taux de leptine) | `data/coimbra_reg.csv` |

Ce dépôt est la partie **Julia** du projet. La partie **R** (même algorithme, mêmes données, mêmes plis) est dans [ProjetJuliaR](https://github.com/tahakaddis/ProjetJuliaR).

## Contenu du dépôt

| Dossier | Rôle |
|---|---|
| `src/` | Code du package : `arbre_decision.jl` (CART) et `random_forest.jl` (forêt aléatoire) |
| `exemple/` | Scripts de validation croisée et de comparaison avec `DecisionTree.jl` |
| `rapport/` | Rapport Quarto de la partie Julia (`RapportJulia.qmd`) |
| `data/` | Données brutes et fichiers partagés avec la partie R (`coimbra_clean.csv`, `coimbra_reg.csv`, `folds.csv`) |
| `test/` | Tests du package |

## Installation

Julia 1.10 ou plus récent est nécessaire.

```julia
using Pkg
Pkg.add(url = "https://github.com/tahakaddis/ProjetJulia.jl")
```

Pour travailler sur le dépôt cloné :

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Exemple

```julia
using ProjetJulia, CSV, DataFrames

df = CSV.read("data/coimbra_clean.csv", DataFrame)

# Arbre de classification : la cible est une colonne du tableau
arbre = arbre_decision(df, :Classification)
arbre

# Prédictions (la matrice contient seulement les 9 variables explicatives)
X = Matrix{Float64}(select(df, Not(:Classification)))
predict(arbre, X[1:5, :])
predict_proba(arbre, X[1:5, :])

# Forêt aléatoire
foret = foret_aleatoire(df, :Classification; n_arbres = 200, seed = 123)
foret
```

Fonctions principales : `arbre_decision()`, `foret_aleatoire()`, `predict()`, `predict_proba()`, `compter_feuilles()`, `profondeur_arbre()`.

Le type de tâche est déduit de la cible : texte ou catégories pour la classification, nombres pour la régression.

## Scripts d'exemple

Ils s'exécutent depuis la racine du dépôt :

```bash
julia exemple/validation_croisee.jl   # validation croisée de ProjetJulia
julia exemple/vc_DecisionTree.jl      # validation croisée de DecisionTree.jl (référence)
julia exemple/comparaison.jl          # comparaison des deux
```

`DecisionTree.jl` n'est utilisé que dans ces scripts de comparaison, pas dans le package.

## Rapport

Le rapport `rapport/RapportJulia.qmd` se génère avec Quarto et un noyau Julia (`IJulia`) :

```bash
quarto render rapport/RapportJulia.qmd
```

## Comparaison R / Julia

Pour que les résultats soient comparables, les deux dépôts utilisent les mêmes fichiers (`coimbra_clean.csv`, `coimbra_reg.csv`, `folds.csv`), les mêmes 5 plis de validation croisée et les mêmes métriques :

- classification : accuracy, sensibilité, spécificité, AUC (classe positive : cancer) ;
- régression : RMSE, MAE, R².

## Équipe

Manal Amhal, Aminata Doumbia et Mohamed Taha Kaddis.

## Licence

Voir `LICENSE`.
