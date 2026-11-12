using Random
using DataFrames
using CSV
using Statistics  


df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "coimbra_clean.csv")), DataFrame)
folds_df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "folds.csv")), DataFrame)

abstract type ModeleArbre end

# --------------------------------------------------------------------------
# Structures
# --------------------------------------------------------------------------
struct Parametres
    profondeur_max::Int
    min_noeud::Int
    min_feuille::Int
    cp::Float64
    mtry::Int
end

mutable struct Noeud
    feuille::Bool
    n::Int
    prediction::Real            # classification : indice de la classe ; régression : moyenne
    proba::Vector{Float64}      # classification uniquement (vide en régression)
    variable::Int               # indice de la colonne coupée (0 pour une feuille)
    seuil::Float64
    gain::Float64
    gauche::Union{Nothing,Noeud}
    droite::Union{Nothing,Noeud}
end

struct ArbreDecision <: ModeleArbre
    racine::Noeud
    type::Symbol                # :classification ou :regression
    niveaux::Vector             # modalités de la cible (vide en régression)
    variables::Vector{String}
    parametres::Parametres
    importance::Vector{Float64}
    n::Int
end

mutable struct Contexte
    type::Symbol
    K::Int
    p::Parametres
    seuil_gain::Float64
    importance::Vector{Float64}
end

# --------------------------------------------------------------------------
# Fonction principale (dispatch sur le type des arguments)
# --------------------------------------------------------------------------
function arbre_decision(x::AbstractMatrix{<:Real}, y::AbstractVector;
                        profondeur_max::Int = 30,
                        min_noeud::Int = 20,
                        min_feuille::Int = round(Int, min_noeud / 3),
                        cp::Real = 0.01,
                        mtry::Union{Nothing,Int} = nothing,
                        noms = nothing)
    n, p = size(x)
    length(y) == n || throw(ArgumentError("`x` et `y` doivent avoir le même nombre d'observations."))
    any(isnan, x) && throw(ArgumentError("Les variables explicatives contiennent des valeurs manquantes."))
    x = Matrix{Float64}(x)

    if y isa AbstractVector{<:Real}
        type = :regression
        niveaux = Any[]
        yi = Float64.(y)
        K = 0
    else
        type = :classification
        niveaux = sort(unique(y))
        idx = Dict(v => i for (i, v) in enumerate(niveaux))
        yi = [idx[v] for v in y]
        K = length(niveaux)
    end

    mtry_eff = min(something(mtry, p), p)
    par = Parametres(profondeur_max, min_noeud, min_feuille, Float64(cp), mtry_eff)
    ctx = Contexte(type, K, par, 0.0, zeros(p))
    ctx.seuil_gain = par.cp * impurete(yi, type, K)

    racine = construire_noeud(x, yi, 0, ctx)
    nomsv = noms === nothing ? ["X$j" for j in 1:p] : collect(String.(noms))
    ArbreDecision(racine, type, collect(niveaux), nomsv, par, ctx.importance, n)
end

function arbre_decision(df::DataFrame, cible::Symbol; kwargs...)
    predicteurs = select(df, Not(cible))
    any(c -> !(eltype(c) <: Real), eachcol(predicteurs)) &&
        throw(ArgumentError("Toutes les variables explicatives doivent être numériques."))
    x = Matrix{Float64}(predicteurs)
    arbre_decision(x, df[!, cible]; noms = names(predicteurs), kwargs...)
end

# --------------------------------------------------------------------------
# Impureté et feuilles
# --------------------------------------------------------------------------
function impurete(y, type::Symbol, K::Int)
    n = length(y)
    if type == :classification
        effectifs = [count(==(k), y) for k in 1:K]
        return n - sum(abs2, effectifs) / n
    else
        return sum(abs2, y .- mean(y))
    end
end

function creer_feuille(y, type::Symbol, K::Int)
    n = length(y)
    if type == :classification
        effectifs = [count(==(k), y) for k in 1:K]
        return Noeud(true, n, argmax(effectifs), effectifs ./ n, 0, 0.0, 0.0, nothing, nothing)
    else
        return Noeud(true, n, mean(y), Float64[], 0, 0.0, 0.0, nothing, nothing)
    end
end

# --------------------------------------------------------------------------
# Construction récursive
# --------------------------------------------------------------------------
function construire_noeud(x, y, profondeur::Int, ctx::Contexte)
    noeud = creer_feuille(y, ctx.type, ctx.K)
    n = length(y)
    pur = ctx.type == :classification ? maximum(noeud.proba) == 1 : all(==(y[1]), y)

    if profondeur >= ctx.p.profondeur_max || n < ctx.p.min_noeud || pur
        return noeud
    end

    p = size(x, 2)
    variables = ctx.p.mtry < p ? randperm(p)[1:ctx.p.mtry] : collect(1:p)
    coupure = meilleure_coupure(x, y, variables, ctx)
    if coupure === nothing || coupure.gain <= 0 || coupure.gain < ctx.seuil_gain
        return noeud
    end

    j = coupure.variable
    ctx.importance[j] += coupure.gain
    a_gauche = x[:, j] .< coupure.seuil

    noeud.feuille = false
    noeud.variable = j
    noeud.seuil = coupure.seuil
    noeud.gain = coupure.gain
    noeud.gauche = construire_noeud(x[a_gauche, :], y[a_gauche], profondeur + 1, ctx)
    noeud.droite = construire_noeud(x[.!a_gauche, :], y[.!a_gauche], profondeur + 1, ctx)
    noeud
end

function meilleure_coupure(x, y, variables, ctx::Contexte)
    n = length(y)
    parent = impurete(y, ctx.type, ctx.K)
    ng = Float64.(1:n-1)            # effectif à gauche pour chaque seuil possible
    nd = n .- ng                    # effectif à droite
    meilleure = nothing

    for j in variables
        ordre = sortperm(x[:, j])
        xs = x[ordre, j]
        ys = y[ordre]
        xs[1] == xs[n] && continue    # variable constante dans ce nœud

        if ctx.type == :classification
            cum = zeros(Float64, n, ctx.K)
            for i in 1:n
                cum[i, ys[i]] += 1
            end
            cum = cumsum(cum, dims = 1)
            gauche = cum[1:n-1, :]
            droite = reshape(cum[n, :], 1, ctx.K) .- gauche
            imp_g = ng .- vec(sum(abs2, gauche, dims = 2)) ./ ng
            imp_d = nd .- vec(sum(abs2, droite, dims = 2)) ./ nd
        else
            s = cumsum(ys)
            s2 = cumsum(ys .^ 2)
            s_g = s[1:n-1]
            s2_g = s2[1:n-1]
            imp_g = s2_g .- s_g .^ 2 ./ ng
            imp_d = (s2[n] .- s2_g) .- (s[n] .- s_g) .^ 2 ./ nd
        end

        enfants = imp_g .+ imp_d
        valide = (xs[1:n-1] .< xs[2:n]) .& (ng .>= ctx.p.min_feuille) .& (nd .>= ctx.p.min_feuille)
        any(valide) || continue
        enfants[.!valide] .= Inf
        i = argmin(enfants)
        gain = parent - enfants[i]

        if meilleure === nothing || gain > meilleure.gain
            meilleure = (variable = j, seuil = (xs[i] + xs[i+1]) / 2, gain = gain)
        end
    end
    meilleure
end

# --------------------------------------------------------------------------
# Utilitaires d'arbre
# --------------------------------------------------------------------------
compter_feuilles(noeud::Noeud) =
    noeud.feuille ? 1 : compter_feuilles(noeud.gauche::Noeud) + compter_feuilles(noeud.droite::Noeud)

profondeur_arbre(noeud::Noeud) =
    noeud.feuille ? 0 : 1 + max(profondeur_arbre(noeud.gauche::Noeud), profondeur_arbre(noeud.droite::Noeud))

# --------------------------------------------------------------------------
# Prédiction
# --------------------------------------------------------------------------
function predire_noeud(noeud::Noeud, ligne::AbstractVector)
    while !noeud.feuille
        noeud = ligne[noeud.variable] < noeud.seuil ? noeud.gauche::Noeud : noeud.droite::Noeud
    end
    noeud
end

function predict(m::ArbreDecision, x::AbstractMatrix{<:Real})
    feuilles = [predire_noeud(m.racine, view(x, i, :)) for i in 1:size(x, 1)]
    if m.type == :classification
        return [m.niveaux[f.prediction] for f in feuilles]
    else
        return [f.prediction for f in feuilles]
    end
end

function predict_proba(m::ArbreDecision, x::AbstractMatrix{<:Real})
    m.type == :classification || throw(ArgumentError("Probabilités disponibles en classification seulement."))
    feuilles = [predire_noeud(m.racine, view(x, i, :)) for i in 1:size(x, 1)]
    permutedims(reduce(hcat, [f.proba for f in feuilles]))
end

# --------------------------------------------------------------------------
# Affichage
# --------------------------------------------------------------------------
function Base.show(io::IO, m::ArbreDecision)
    println(io, "Arbre de décision (CART), tâche : ", m.type)
    println(io, "   Observations : ", m.n)
    println(io, "   Variables    : ", join(m.variables, ", "))
    print(io, "   Feuilles     : ", compter_feuilles(m.racine),
          " | profondeur : ", profondeur_arbre(m.racine))
end


# ==========================================================================
# EXÉCUTION DE LA VALIDATION CROISÉE (Ajouté pour faire tourner le tout)
# ==========================================================================

df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "coimbra_clean.csv")), DataFrame)
folds_df = CSV.read(normpath(joinpath(@__DIR__, "..", "data", "folds.csv")), DataFrame)

describe(df)
size(df)
names(df)

X = Matrix(df[:, 1:9])
y = Vector(df[:, :Classification])
folds = folds_df.fold 

pred_accuracy = Float64[]
all_y_test = []
all_y_pred = []

for k in 1:5 
    lignes_train = findall(folds .!= k)
    lignes_test  = findall(folds .== k)

    X_train, y_train = X[lignes_train, :], y[lignes_train]
    X_test, y_test   = X[lignes_test, :], y[lignes_test]

    # Utilisation de ton arbre fait maison (profondeur max = 3)
    arbre = arbre_decision(X_train, y_train, profondeur_max = 3)  

    println("RÈGLES DE DÉCISION DE LA RACINE DU PLI $k :")
    display(arbre)
    println()

    y_pred = predict(arbre, X_test)

    acc_k = mean(y_pred .== y_test)
    push!(pred_accuracy, acc_k)
    println("Le taux d'exactitude du pli $k est de ", round(acc_k * 100, digits=2), " %")

    append!(all_y_test, y_test)
    append!(all_y_pred, y_pred)
end

println("\nLe taux d'exactitude moyen est de ", round(mean(pred_accuracy) * 100, digits=2), " % 
(± ", round(std(pred_accuracy) * 100, digits=2), " %)")