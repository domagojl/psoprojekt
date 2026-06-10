

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import experiments as E
import visualizations as V
from benchmarks import Sphere, Ackley, Rastrigin, Rosenbrock, Griewank

OVDJE = os.path.dirname(os.path.abspath(__file__))
DIR_TAB = os.path.normpath(os.path.join(OVDJE, "..", "rezultati", "tablice"))
DIR_GRAF = os.path.normpath(os.path.join(OVDJE, "..", "rezultati", "grafovi"))
os.makedirs(DIR_TAB, exist_ok=True)
os.makedirs(DIR_GRAF, exist_ok=True)


def spremi_tablicu(df, ime):
    putanja = os.path.join(DIR_TAB, ime)
    df.to_csv(putanja, index=False, float_format="%.6e")
    print(f"  -> tablica: {ime}  ({len(df)} redaka)")


def main():
    print("=" * 64)
    print("PSO PROJEKT — pokretanje svih eksperimenata")
    print(f"  ponavljanja po konfiguraciji : {E.N_PONAVLJANJA}")
    print(f"  dimenzija (zadana)           : {E.DIM}")
    print(f"  iteracija                    : {E.MAX_ITER}")
    print("=" * 64)

    # ---- Skaliranje po dimenzijama --------------------------------------
    print("\n[0/7] Skaliranje po dimenzijama (2, 10, 30)...")
    df_dim = E.eksperiment_dimenzije()
    spremi_tablicu(df_dim, "00_dimenzije.csv")

    # ---- E1: velicina roja ----------------------------------------------
    print("\n[1/7] E1 — utjecaj velicine roja...")
    velicine = (10, 20, 30, 50, 100)
    df_roj, kriv_roj = E.eksperiment_velicina_roja(velicine)
    spremi_tablicu(df_roj, "01_velicina_roja.csv")
    V.krivulje_konvergencije(
        kriv_roj, list(velicine), "utjecaj velicine roja",
        oznaka_legende=lambda n: f"n = {n}",
        putanja=os.path.join(DIR_GRAF, "01_konvergencija_velicina_roja.png"))
    print("  -> graf: 01_konvergencija_velicina_roja.png")

    # ---- E2: inercija ----------------------------------------------------
    print("\n[2/7] E2 — utjecaj inercijskog faktora w...")
    w_vr = (0.4, 0.6, 0.729, 0.9)
    df_w, kriv_w = E.eksperiment_inercija(w_vr)
    spremi_tablicu(df_w, "02_inercija.csv")
    V.krivulje_konvergencije(
        kriv_w, list(w_vr), "utjecaj inercijskog faktora w",
        oznaka_legende=lambda w: f"w = {w}",
        putanja=os.path.join(DIR_GRAF, "02_konvergencija_inercija.png"))
    print("  -> graf: 02_konvergencija_inercija.png")

    # ---- E3: koeficijenti c1, c2 ----------------------------------------
    print("\n[3/7] E3 — utjecaj koeficijenata c1 i c2...")
    df_c = E.eksperiment_koeficijenti()
    spremi_tablicu(df_c, "03_koeficijenti.csv")

    # ---- E4: varijante + statisticki test -------------------------------
    print("\n[4/7] E4 — usporedba varijanti PSO-a...")
    varijante = ("vanilla", "inertia_decay", "constriction")
    df_var, kriv_var, najbolje_konfig = E.eksperiment_varijante(varijante)
    spremi_tablicu(df_var, "04_varijante.csv")
    V.krivulje_konvergencije(
        kriv_var, list(varijante), "usporedba varijanti",
        oznaka_legende=lambda v: v,
        putanja=os.path.join(DIR_GRAF, "04_konvergencija_varijante.png"))
    print("  -> graf: 04_konvergencija_varijante.png")
    V.box_plot_varijanti(najbolje_konfig, list(varijante),
                         os.path.join(DIR_GRAF, "05_boxplot_varijante.png"))
    print("  -> graf: 05_boxplot_varijante.png")

    # Wilcoxon test: inertia_decay vs vanilla (uparena pokretanja po sjemenu)
    print("\n  Wilcoxon test (inertia_decay vs vanilla):")
    redci_test = []
    for f in E.FUNKCIJE:
        a = najbolje_konfig[(f.naziv, "inertia_decay")]
        b = najbolje_konfig[(f.naziv, "vanilla")]
        try:
            stat, p = wilcoxon(a, b)
        except ValueError:
            stat, p = np.nan, np.nan       # ako su sve razlike nula
        bolji = "inertia_decay" if np.median(a) < np.median(b) else "vanilla"
        redci_test.append(dict(funkcija=f.naziv, statistika=stat, p_vrijednost=p,
                               znacajno=("da" if (p == p and p < 0.05) else "ne"),
                               bolji_medijan=bolji))
        print(f"    {f.naziv:12s} p = {p:.4g}  (bolji medijan: {bolji})")
    df_test = pd.DataFrame(redci_test)
    spremi_tablicu(df_test, "06_wilcoxon_test.csv")

    # ---- E5: usporedba PSO vs RND (baseline) + metrike --------------------
    print("\n[5/7] E5 — usporedba PSO vs RND (baseline) + metrike...")
    df_usp, df_met, kriv_rnd = E.eksperiment_pso_vs_rnd()
    spremi_tablicu(df_usp, "10_pso_vs_rnd.csv")
    spremi_tablicu(df_met, "11_metrike_seminar.csv")
    V.krivulje_konvergencije(
        kriv_rnd, ["PSO", "RND"], "PSO vs nasumicno pretrazivanje (RND)",
        oznaka_legende=lambda m: m,
        putanja=os.path.join(DIR_GRAF, "11_konvergencija_pso_vs_rnd.png"))
    print("  -> graf: 11_konvergencija_pso_vs_rnd.png")

    # ---- E6: 3D krajolici funkcija ---------------------------------------
    print("\n[6/7] 3D krajolici testnih funkcija...")
    raspon_prikaza = {"Ackley": (-10, 10), "Griewank": (-50, 50)}
    V.krajolik_3d([Sphere(), Rosenbrock(), Rastrigin(), Ackley(), Griewank()],
                  os.path.join(DIR_GRAF, "12_krajolici_3d.png"),
                  raspon_prikaza=raspon_prikaza)
    print("  -> graf: 12_krajolici_3d.png")

    # ---- E7: vizualizacije za prezentaciju -------------------------------
    print("\n[7/7] Dodatne vizualizacije (kretanje roja, heatmapa)...")
    V.kontura_s_cesticama(Ackley(),
                          os.path.join(DIR_GRAF, "07_roj_ackley_2d.png"))
    print("  -> graf: 07_roj_ackley_2d.png")
    V.kontura_s_cesticama(Rastrigin(),
                          os.path.join(DIR_GRAF, "08_roj_rastrigin_2d.png"))
    print("  -> graf: 08_roj_rastrigin_2d.png")
    V.heatmapa_parametara(Rastrigin(),
                          os.path.join(DIR_GRAF, "09_heatmapa_rastrigin.png"))
    print("  -> graf: 09_heatmapa_rastrigin.png")

    print("\n" + "=" * 64)
    print("GOTOVO. Svi rezultati u rezultati/tablice i rezultati/grafovi.")
    print("=" * 64)


if __name__ == "__main__":
    main()
