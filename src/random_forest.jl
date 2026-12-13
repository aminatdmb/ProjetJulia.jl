struct ForetAleatoire <: ModeleArbre
    arbres::Vector{ArbreDecision}
    type::Symbol
    niveaux::Vector
    variables::Vector{String}
    n_arbres::Int
    parametres::Parametres
    erreur_oob::Float64
    importance::Vector{Float64}
    n::Int
end

function foret_aleatoire(x::AbstractMatrix{<:Real}, y::AbstractVector;
                         n_arbres::Int = 500,
                         profondeur_max::Int = typemax(Int),
                         min_noeud::Union{Nothing,Int} = nothing,
                         min_feuille::Union{Nothing,Int} = nothing,
                         cp::Real = 0.0,
                         mtry::Union{Nothing,Int} = nothing,
                         noms = nothing,
                         seed::Union{Nothing,Int} = nothing)
    n, p = size(x)
    length(y) == n || throw(ArgumentError("`x` et `y` doivent avoir le même nombre d'observations."))
    any(isnan, x) && throw(ArgumentError("Les variables explicatives contiennent des valeurs manquantes."))

    xf = Matrix{Float64}(x)
    est_reg = y isa AbstractVector{<:Real} && !(y isa AbstractVector{Bool})
    type = est_reg ? :regression : :classification

    niveaux = Any[]
    yi_class = Int[]
    yf_reg = Float64[]
    K = 0

    if type == :classification
        niveaux = sort(unique(y))
        carte = Dict(v => i for (i, v) in enumerate(niveaux))
        yi_class = [carte[v] for v in y]
        K = length(niveaux)
    else
        yf_reg = Float64.(y)
    end

    mtry_defaut = mtry !== nothing ? mtry : (type == :classification ? floor(Int, sqrt(p)) : max(div(p, 3), 1))
    mtry_eff = clamp(mtry_defaut, 1, p)

    feuille_eff = min_feuille !== nothing ? min_feuille : (type == :classification ? 1 : 5)
    noeud_eff = min_noeud !== nothing ? min_noeud : 2 * feuille_eff
    cp_eff = Float64(cp)

    par = Parametres(profondeur_max, noeud_eff, feuille_eff, cp_eff, mtry_eff)
    nomsv = noms === nothing ? ["X$j" for j in 1:p] : collect(String.(noms))

    rng = seed === nothing ? Random.default_rng() : MersenneTwister(seed)
    arbres = Vector{ArbreDecision}(undef, n_arbres)
    imp_totale = zeros(p)

    votes_oob = zeros(Int, n, max(K, 1))
    somme_oob = zeros(Float64, n)
    nb_oob = zeros(Int, n)

    for b in 1:n_arbres
        idx_boot = rand(rng, 1:n, n)
        xb = xf[idx_boot, :]
        yb = y[idx_boot]

        arbre_b = arbre_decision(xb, yb;
                                 profondeur_max = profondeur_max,
                                 min_noeud = noeud_eff,
                                 min_feuille = feuille_eff,
                                 cp = cp_eff,
                                 mtry = mtry_eff,
                                 noms = nomsv)
        arbres[b] = arbre_b
        imp_totale .+= arbre_b.importance

        # Observations Out-Of-Bag (non tirées dans l'échantillon bootstrap)
        est_tire = falses(n)
        est_tire[idx_boot] .= true
        oob = findall(.!est_tire)
        isempty(oob) && continue

        nb_oob[oob] .+= 1
        preds_oob = predict(arbre_b, xf[oob, :])
        if type == :classification
            carte_inv = Dict(v => i for (i, v) in enumerate(niveaux))
            for (idx_local, obs) in enumerate(oob)
                c = carte_inv[preds_oob[idx_local]]
                votes_oob[obs, c] += 1
            end
        else
            somme_oob[oob] .+= preds_oob
        end
    end

    vus = nb_oob .> 0
    erreur_oob = if any(vus)
        if type == :classification
            pred_oob = [argmax(view(votes_oob, i, :)) for i in 1:n]
            mean(pred_oob[vus] .!= yi_class[vus])
        else
            mean((somme_oob[vus] ./ nb_oob[vus] .- yf_reg[vus]) .^ 2)
        end
    else
        NaN
    end

    imp_totale ./= n_arbres
    return ForetAleatoire(arbres, type, collect(niveaux), nomsv, n_arbres, par, erreur_oob, imp_totale, n)
end

function foret_aleatoire(df::DataFrame, cible::Symbol; kwargs...)
    predicteurs = select(df, Not(cible))
    any(c -> !(eltype(c) <: Real), eachcol(predicteurs)) &&
        throw(ArgumentError("Toutes les variables explicatives doivent être numériques."))
    x = Matrix{Float64}(predicteurs)
    return foret_aleatoire(x, df[!, cible]; noms = names(predicteurs), kwargs...)
end

function predict_proba(m::ForetAleatoire, x::AbstractMatrix{<:Real})
    m.type == :classification || throw(ArgumentError("Probabilités disponibles en classification seulement."))
    somme_proba = zeros(Float64, size(x, 1), length(m.niveaux))
    for arbre in m.arbres
        somme_proba .+= predict_proba(arbre, x)
    end
    return somme_proba ./ m.n_arbres
end

function predict(m::ForetAleatoire, x::AbstractMatrix{<:Real})
    preds_arbres = [predict(arbre, x) for arbre in m.arbres]
    n_obs = size(x, 1)
    if m.type == :classification
        carte = Dict(v => i for (i, v) in enumerate(m.niveaux))
        out = Vector{eltype(m.niveaux)}(undef, n_obs)
        for i in 1:n_obs
            votes = zeros(Int, length(m.niveaux))
            for b in 1:m.n_arbres
                votes[carte[preds_arbres[b][i]]] += 1
            end
            out[i] = m.niveaux[argmax(votes)]
        end
        return out
    else
        return [mean(preds_arbres[b][i] for b in 1:m.n_arbres) for i in 1:n_obs]
    end
end

function Base.show(io::IO, m::ForetAleatoire)
    println(io, "Forêt aléatoire, tâche : ", m.type)
    println(io, "   Observations : ", m.n, " | Arbres : ", m.n_arbres, " | mtry : ", m.parametres.mtry)
    println(io, "   Erreur OOB   : ", round(m.erreur_oob, digits = 4))
    print(io, "   Variables    : ", join(m.variables, ", "))
end