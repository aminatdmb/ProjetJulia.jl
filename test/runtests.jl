using ProjetJulia
using DataFrames
using Random
using Test

@testset "ProjetJulia.jl" begin

    @testset "Arbre de décision - Classification" begin
        # Jeu séparable sur la 1re variable (seuil attendu : 5.0)
        x = hcat(vcat(fill(2.0, 20), fill(8.0, 20)), repeat([1.0, 2.0], 20))
        y = vcat(fill("sain", 20), fill("cancer", 20))

        arbre = arbre_decision(x, y)
        @test arbre isa ArbreDecision
        @test arbre isa ModeleArbre
        @test arbre.type == :classification
        @test arbre.racine.variable == 1
        @test isapprox(arbre.racine.seuil, 5.0; atol = 0.5)
        @test compter_feuilles(arbre.racine) == 2
        @test profondeur_arbre(arbre.racine) == 1

        preds = predict(arbre, x)
        @test preds == y

        probs = predict_proba(arbre, x)
        @test size(probs) == (40, 2)
        @test all(isapprox.(sum(probs, dims = 2), 1.0))
    end

    @testset "Arbre de décision - Régression" begin
        x_reg = reshape(collect(1.0:40.0), 40, 1)
        y_reg = [xi < 20.5 ? 10.0 : 50.0 for xi in vec(x_reg)]

        arbre_r = arbre_decision(x_reg, y_reg)
        @test arbre_r.type == :regression

        preds_r = predict(arbre_r, x_reg)
        @test maximum(abs.(preds_r .- y_reg)) < 1e-10
        @test_throws ArgumentError predict_proba(arbre_r, x_reg)
    end

    @testset "Méthode DataFrame et validation des entrées" begin
        df = DataFrame(
            a = collect(1.0:30.0),
            b = fill(2.0, 30),
            cible = [i <= 15 ? "A" : "B" for i in 1:30]
        )
        arbre_df = arbre_decision(df, :cible)
        @test arbre_df.variables == ["a", "b"]
        @test length(predict(arbre_df, Matrix{Float64}(df[:, [:a, :b]]))) == 30

        # Longueurs différentes entre x et y
        @test_throws ArgumentError arbre_decision(ones(10, 2), ones(9))

        # Valeur manquante (NaN)
        x_nan = ones(25, 2)
        x_nan[1, 1] = NaN
        @test_throws ArgumentError arbre_decision(x_nan, ones(25))

        # Variable explicative non numérique dans un DataFrame
        df_invalide = DataFrame(a = ["x", "y"], b = [1.0, 2.0], cible = ["A", "B"])
        @test_throws ArgumentError arbre_decision(df_invalide, :cible)
    end

    @testset "Forêt aléatoire" begin
        x = hcat(vcat(fill(2.0, 20), fill(8.0, 20)), repeat([1.0, 2.0], 20))
        y = vcat(fill("sain", 20), fill("cancer", 20))

        rf = foret_aleatoire(x, y; n_arbres = 20, mtry = 2, seed = 42)
        @test rf isa ForetAleatoire
        @test rf isa ModeleArbre
        @test rf.n_arbres == 20
        @test 0.0 <= rf.erreur_oob <= 0.2
        @test length(rf.importance) == 2
        @test rf.importance[1] > rf.importance[2]
        @test predict(rf, x) == y

        probs_rf = predict_proba(rf, x)
        @test size(probs_rf) == (40, 2)
        @test all(isapprox.(sum(probs_rf, dims = 2), 1.0))

        # Forêt en régression
        x_reg = reshape(collect(1.0:40.0), 40, 1)
        y_reg = [xi < 20.5 ? 10.0 : 50.0 for xi in vec(x_reg)]
        rf_r = foret_aleatoire(x_reg, y_reg; n_arbres = 20, mtry = 1, seed = 42)
        @test rf_r.type == :regression
        @test length(predict(rf_r, x_reg)) == 40
        @test_throws ArgumentError predict_proba(rf_r, x_reg)
    end

end