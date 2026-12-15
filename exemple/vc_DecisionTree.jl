using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(path = normpath(joinpath(@__DIR__, "..")))
Pkg.instantiate()

using CSV
using DataFrames
using DecisionTree
using Statistics
using Random

df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "coimbra_clean.csv")), DataFrame)
folds_df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "folds.csv")), DataFrame)

X = Matrix{Float64}(df[:, 1:9])
y = string.(df[:, :Classification])
folds = folds_df.fold

# Listes pour l'arbre 
pred_accuracy_arbre = Float64[]
all_y_test_arbre = String[]
all_y_pred_arbre = String[]

# Listes pour la forêt aléatoire 
pred_accuracy_foret = Float64[]
all_y_test_foret = String[]
all_y_pred_foret = String[]

for k in 1:5
    lignes_train = findall(folds .!= k)
    lignes_test  = findall(folds .== k)

    X_train, y_train = X[lignes_train, :], y[lignes_train]
    X_test, y_test   = X[lignes_test, :], y[lignes_test]

    # 1. Arbre de décision (DecisionTree)
    arbre = build_tree(y_train, X_train, 0, 3)
    y_pred_a = apply_tree(arbre, X_test)
    acc_a = mean(y_pred_a .== y_test)
    push!(pred_accuracy_arbre, acc_a)
    append!(all_y_test_arbre, y_test)
    append!(all_y_pred_arbre, y_pred_a)

    # 2. Forêt aléatoire (DecisionTree)
    # build_forest(labels, features, n_subfeatures, n_trees, partial_sampling, max_depth; rng=...)
    rng = MersenneTwister(100 + k)
    foret = build_forest(y_train, X_train, 3, 100, 0.7, 10; rng=rng)
    y_pred_f = apply_forest(foret, X_test)
    acc_f = mean(y_pred_f .== y_test)
    push!(pred_accuracy_foret, acc_f)
    append!(all_y_test_foret, y_test)
    append!(all_y_pred_foret, y_pred_f)

    println("Pli $k | Arbre : ", round(acc_a * 100, digits=2), "% | Forêt : ", round(acc_f * 100, digits=2), "%")
end

println("\n--- Résumé validation croisée (5 plis) ---")
println("Arbre seul      : ", round(mean(pred_accuracy_arbre) * 100, digits=2),
        "% (± ", round(std(pred_accuracy_arbre) * 100, digits=2), "%)")
println("Forêt aléatoire : ", round(mean(pred_accuracy_foret) * 100, digits=2),
        "% (± ", round(std(pred_accuracy_foret) * 100, digits=2), "%)")

println("\nMatrice de confusion - Arbre :")
display(DecisionTree.confusion_matrix(all_y_test_arbre, all_y_pred_arbre))

println("\nMatrice de confusion - Forêt aléatoire :")
display(DecisionTree.confusion_matrix(all_y_test_foret, all_y_pred_foret))