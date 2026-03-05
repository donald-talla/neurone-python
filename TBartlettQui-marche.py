import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def read_groups():
    groups = []
    k = int(input("Entrer le nombre de groupes à comparer : "))
    for i in range(k):
        print(f"Entrez les valeurs du groupe {i+1} séparées par des espaces :")
        values = list(map(float, input().strip().replace(',', '.').split()))
        groups.append(values)
    return groups

def test_bartlett():
    print("\n====== TEST DE BARTLETT POUR L'ÉGALITÉ DES VARIANCES ======")
    
    # Lecture des groupes
    groups = read_groups()
    alpha = float(input("Niveau de signification α (ex : 0.05) : ").replace(',', '.'))

    # Étape 1 : Formulation des hypothèses
    print("\n--- ÉTAPE 1 : FORMULATION DES HYPOTHÈSES ---")
    print("H0 : Les variances des groupes sont égales.")
    print("H1 : Au moins une variance est différente.")

    # Étape 2 : Loi de probabilité
    print("\n--- ÉTAPE 2 : LOI DE PROBABILITÉ ---")
    print("Sous H0, la statistique suit une loi du χ² (chi-deux) à (k - 1) degrés de liberté.")

    # Étape 3 : Valeur du test
    stat, p_value = stats.bartlett(*groups)
    ddl = len(groups) - 1
    print("\n--- ÉTAPE 3 : CALCUL DE LA STATISTIQUE ---")
    print(f"Statistique de Bartlett = {stat:.4f}")
    print(f"ddl = {ddl}")
    print(f"p-value = {p_value:.4f}")

    # Étape 4 : Point critique et zone de non rejet
    chi2_crit = stats.chi2.ppf(1 - alpha, ddl)
    print("\n--- ÉTAPE 4 : POINT CRITIQUE ET ZONE DE NON REJET ---")
    print(f"Valeur critique χ²({ddl}, {1 - alpha:.2f}) = {chi2_crit:.4f}")
    print(f"Zone de non rejet : [0 ; {chi2_crit:.4f}]")

    # Étape 5 : Conclusion
    print("\n--- ÉTAPE 5 : CONCLUSION ET PRISE DE DÉCISION ---")
    if stat <= chi2_crit:
        print(f"{stat:.4f} ∈ [0 ; {chi2_crit:.4f}] → On ne rejette pas H0.")
        print(" Les variances sont homogènes au seuil α.")
    else:
        print(f"{stat:.4f} ∉ [0 ; {chi2_crit:.4f}] → On rejette H0.")
        print(" Au moins une variance est significativement différente.")

    # Boîte à moustaches
    print("\n--- VISUALISATION : BOXPLOT ---")
    max_len = max(len(g) for g in groups)
    padded_groups = [g + [np.nan] * (max_len - len(g)) for g in groups]
    df = pd.DataFrame(padded_groups).T
    df.columns = [f"Groupe {i+1}" for i in range(len(groups))]

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, palette="Set2")
    plt.title("Boîte à moustaches des groupes")
    plt.xlabel("Groupes")
    plt.ylabel("Valeurs")
    plt.grid(True)
    plt.show()

# === Lancer le test ===
if __name__ == "__main__":
    test_bartlett()
