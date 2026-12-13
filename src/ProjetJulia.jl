module ProjetJulia

using Random
using DataFrames
using Statistics

export ModeleArbre, Parametres, Noeud, ArbreDecision, ForetAleatoire
export arbre_decision, foret_aleatoire, predict, predict_proba
export compter_feuilles, profondeur_arbre

include("arbre_decision.jl")
include("random_forest.jl")


end

