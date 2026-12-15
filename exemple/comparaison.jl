using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(path = normpath(joinpath(@__DIR__, "..")))
Pkg.instantiate()

using ProjetJulia
using DecisionTree
using CSV
using DataFrames
using Statistics
using Random

df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "coimbra_clean.csv")), DataFrame)
folds_df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "folds.csv")), DataFrame)

X = Matrix{Float64}(df[:, 1:9])
y = string.(df[:, :Classification])
folds = folds_df.fold

acc_arbre_maison = Float64[]
acc_arbre_ref    = Float64[]
acc_foret_maison = Float64[]
acc_foret_ref    = Float64[]

all_y_test = String[]
all_pred_arbre_maison = String[]
all_pred_arbre_ref    = String[]
all_pred_foret_maison = String[]
all_pred_foret_ref    = String[]

for k in 1:5
    lignes_train = findall(folds .!= k)
    lignes_test  = findall(folds .== k)

    X_train, y_train = X[lignes_train, :], y[lignes_train]
    X_test, y_test   = X[lignes_test, :], y[lignes_test]

    # Arbre de décision : ProjetJulia vs Package DecisionTree
    arbre_m = arbre_decision(X_train, y_train; profondeur_max=3)
    pred_am = ProjetJulia.predict(arbre_m, X_test)
    push!(acc_arbre_maison, mean(pred_am .== y_test))

    arbre_r = build_tree(y_train, X_train, 0, 3)
    pred_ar = string.(apply_tree(arbre_r, X_test))
    push!(acc_arbre_ref, mean(pred_ar .== y_test))

    # Forêt aléatoire : ProjetJulia vs DecisionTree
    foret_m = foret_aleatoire(X_train, y_train; n_arbres=100, profondeur_max=10, mtry=3, seed=100 + k)
    pred_fm = ProjetJulia.predict(foret_m, X_test)
    push!(acc_foret_maison, mean(pred_fm .== y_test))

    foret_r = build_forest(y_train, X_train, 3, 100, 0.7, 10; rng=MersenneTwister(100 + k))
    pred_fr = string.(apply_forest(foret_r, X_test))
    push!(acc_foret_ref, mean(pred_fr .== y_test))

    append!(all_y_test, y_test)
    append!(all_pred_arbre_maison, pred_am)
    append!(all_pred_arbre_ref, pred_ar)
    append!(all_pred_foret_maison, pred_fm)
    append!(all_pred_foret_ref, pred_fr)

    println("Pli $k | Notre arbre : ", round(acc_arbre_maison[end]*100, digits=2),
            "% (Arbre de référence :", round(acc_arbre_ref[end]*100, digits=2),
            "%) | Notre forêt : ", round(acc_foret_maison[end]*100, digits=2),
            "% (Forêt de référence : ", round(acc_foret_ref[end]*100, digits=2), "%)")
end

resume(v) = string(round(mean(v)*100, digits=2), "% ± ", round(std(v)*100, digits=2), "%")

tableau = DataFrame(
    Modele = [
        "Arbre (ProjetJulia)",
        "Arbre (DecisionTree)",
        "Forêt (ProjetJulia)",
        "Forêt (DecisionTree)"
    ],
    Accuracy_CV = [
        resume(acc_arbre_maison),
        resume(acc_arbre_ref),
        resume(acc_foret_maison),
        resume(acc_foret_ref)
    ]
)

println("\n=== Comparaison validation croisée (5 plis) ===")
println(tableau)

println("\nMatrice de confusion - Forêt (ProjetJulia) :")
display(DecisionTree.confusion_matrix(all_y_test, all_pred_foret_maison))

println("\nMatrice de confusion - Forêt (DecisionTree) :")
display(DecisionTree.confusion_matrix(all_y_test, all_pred_foret_ref))