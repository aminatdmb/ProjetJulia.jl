using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(path = normpath(joinpath(@__DIR__, "..")))
Pkg.instantiate()

using ProjetJulia
using CSV
using DataFrames
using Statistics

df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "coimbra_clean.csv")), DataFrame)
folds_df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "folds.csv")), DataFrame)

X = Matrix{Float64}(df[:, 1:9])
y = string.(df[!, :Classification])
folds = folds_df.fold

acc_arbre = Float64[]
acc_foret = Float64[]

for k in 1:5
    idx_train = findall(folds .!= k)
    idx_test  = findall(folds .== k)

    X_train, y_train = X[idx_train, :], y[idx_train]
    X_test, y_test   = X[idx_test, :], y[idx_test]

    arbre = arbre_decision(X_train, y_train; profondeur_max=3)
    pred_a = ProjetJulia.predict(arbre, X_test)
    push!(acc_arbre, mean(pred_a .== y_test))

    foret = foret_aleatoire(X_train, y_train; n_arbres=100, profondeur_max=10, seed=100 + k)
    pred_f = ProjetJulia.predict(foret, X_test)
    push!(acc_foret, mean(pred_f .== y_test))
end

println("Arbre seul    - Accuracy moyenne : ", round(mean(acc_arbre) * 100, digits=2),
        "% (± ", round(std(acc_arbre) * 100, digits=2), "%)")
println("Forêt aléatoire - Accuracy moyenne : ", round(mean(acc_foret) * 100, digits=2),
        "% (± ", round(std(acc_foret) * 100, digits=2), "%)")


