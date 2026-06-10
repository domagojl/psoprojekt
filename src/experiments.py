import numpy as np
import pandas as pd

from benchmarks import Sphere, Rosenbrock, Rastrigin, Ackley, Griewank
from pso import pso
from baselines import random_search
import metrics



N_PONAVLJANJA = 30           # broj neovisnih pokretanja po konfiguraciji
DIM = 10                     # zadani broj dimenzija
MAX_ITER = 300               # broj iteracija po pokretanju
FUNKCIJE = [Sphere(), Rosenbrock(), Rastrigin(), Ackley(), Griewank()]

# default parametri kad se ne variraju
BAZNI = dict(n_cestica=30, w=0.729, c1=1.49445, c2=1.49445, varijanta="vanilla")


def _serija_pokretanja(funkcija, dim=DIM, max_iter=MAX_ITER,
                       n_ponavljanja=N_PONAVLJANJA, **pso_kwargs):

    najbolje = np.empty(n_ponavljanja)
    povijesti = np.empty((n_ponavljanja, max_iter + 1))
    for i in range(n_ponavljanja):
        rez = pso(funkcija, dim=dim, max_iter=max_iter, seed=1000 + i, **pso_kwargs)
        najbolje[i] = rez.najbolja_vrijednost
        povijesti[i] = rez.povijest_najboljih
    return najbolje, povijesti


def _statistika(najbolje):
    return dict(
        srednja=float(np.mean(najbolje)),
        std=float(np.std(najbolje)),
        najbolji=float(np.min(najbolje)),
        najgori=float(np.max(najbolje)),
        medijan=float(np.median(najbolje)),
    )



# E1 — utjecaj velicine roja

def eksperiment_velicina_roja(velicine=(10, 20, 30, 50, 100)):
    redci = []
    krivulje = {}      # (funkcija, velicina) -> usrednjena povijest
    for f in FUNKCIJE:
        for n in velicine:
            params = dict(BAZNI)
            params["n_cestica"] = n
            najbolje, povijesti = _serija_pokretanja(f, **params)
            stat = _statistika(najbolje)
            redci.append(dict(funkcija=f.naziv, velicina_roja=n, **stat))
            krivulje[(f.naziv, n)] = povijesti.mean(axis=0)
    return pd.DataFrame(redci), krivulje



# E2 — utjecaj inercijskog faktora w

def eksperiment_inercija(w_vrijednosti=(0.4, 0.6, 0.729, 0.9)):
    redci = []
    krivulje = {}
    for f in FUNKCIJE:
        for w in w_vrijednosti:
            params = dict(BAZNI)
            params["w"] = w
            najbolje, povijesti = _serija_pokretanja(f, **params)
            stat = _statistika(najbolje)
            redci.append(dict(funkcija=f.naziv, w=w, **stat))
            krivulje[(f.naziv, w)] = povijesti.mean(axis=0)
    return pd.DataFrame(redci), krivulje



# E3 — utjecaj koeficijenata c1 i c2

def eksperiment_koeficijenti(kombinacije=((2.0, 2.0), (2.5, 0.5),
                                          (0.5, 2.5), (1.49445, 1.49445))):
    redci = []
    for f in FUNKCIJE:
        for c1, c2 in kombinacije:
            params = dict(BAZNI)
            params["c1"] = c1
            params["c2"] = c2
            najbolje, _ = _serija_pokretanja(f, **params)
            stat = _statistika(najbolje)
            redci.append(dict(funkcija=f.naziv, c1=c1, c2=c2, **stat))
    return pd.DataFrame(redci)


# E4 — usporedba varijanti PSO-a
def eksperiment_varijante(varijante=("vanilla", "inertia_decay", "constriction")):
    redci = []
    krivulje = {}
    najbolje_po_konfig = {}      # za statisticki test
    for f in FUNKCIJE:
        for v in varijante:
            params = dict(BAZNI)
            params["varijanta"] = v
            najbolje, povijesti = _serija_pokretanja(f, **params)
            stat = _statistika(najbolje)
            redci.append(dict(funkcija=f.naziv, varijanta=v, **stat))
            krivulje[(f.naziv, v)] = povijesti.mean(axis=0)
            najbolje_po_konfig[(f.naziv, v)] = najbolje
    return pd.DataFrame(redci), krivulje, najbolje_po_konfig



# Skaliranje po dimenzijama (dodatni eksperiment za dublju analizu)

def eksperiment_dimenzije(dimenzije=(2, 10, 30)):
    redci = []
    for f in FUNKCIJE:
        for d in dimenzije:
            najbolje, _ = _serija_pokretanja(f, dim=d, **BAZNI)
            stat = _statistika(najbolje)
            redci.append(dict(funkcija=f.naziv, dim=d, **stat))
    return pd.DataFrame(redci)



# E5 — usporedba PSO vs RND (baseline) + metrike u stilu predavanja

def _optimum_polozaj(funkcija, dim):
    """Poznati polozaj optimuma (Rosenbrock u (1,...,1), ostali u (0,...,0))."""
    if funkcija.naziv == "Rosenbrock":
        return np.ones(dim)
    return np.zeros(dim)


def eksperiment_pso_vs_rnd(dim=DIM, max_iter=MAX_ITER, n_ponavljanja=N_PONAVLJANJA,
                           eps=1e-3):

    redci_usp = []
    redci_met = []
    krivulje = {}
    n_cestica = BAZNI["n_cestica"]

    for f in FUNKCIJE:
        opt_poz = _optimum_polozaj(f, dim)
        donja, gornja = f.granice(dim)
        raspon = gornja - donja

        pso_najbolje = np.empty(n_ponavljanja)
        pso_povijesti = np.empty((n_ponavljanja, max_iter + 1))
        pso_polozaji = np.empty((n_ponavljanja, dim))
        rnd_najbolje = np.empty(n_ponavljanja)
        rnd_povijesti = np.empty((n_ponavljanja, max_iter + 1))

        for i in range(n_ponavljanja):
            r_pso = pso(f, dim=dim, max_iter=max_iter, seed=1000 + i, **BAZNI)
            r_rnd = random_search(f, dim=dim, n_tocaka=n_cestica,
                                  max_iter=max_iter, seed=1000 + i)
            pso_najbolje[i] = r_pso.najbolja_vrijednost
            pso_povijesti[i] = r_pso.povijest_najboljih
            pso_polozaji[i] = r_pso.najbolji_polozaj
            rnd_najbolje[i] = r_rnd.najbolja_vrijednost
            rnd_povijesti[i] = r_rnd.povijest_najboljih

        krivulje[(f.naziv, "PSO")] = pso_povijesti.mean(axis=0)
        krivulje[(f.naziv, "RND")] = rnd_povijesti.mean(axis=0)

        # Usporedna tablica
        redci_usp.append(dict(
            funkcija=f.naziv, metoda="PSO",
            srednja=float(np.mean(pso_najbolje)), std=float(np.std(pso_najbolje)),
            najbolji=float(np.min(pso_najbolje)),
            success_rate=metrics.success_rate(pso_najbolje, eps)))
        redci_usp.append(dict(
            funkcija=f.naziv, metoda="RND",
            srednja=float(np.mean(rnd_najbolje)), std=float(np.std(rnd_najbolje)),
            najbolji=float(np.min(rnd_najbolje)),
            success_rate=metrics.success_rate(rnd_najbolje, eps)))

        # Metrike u stilu seminara (za PSO)
        rel = metrics.relativna_udaljenost_prostor(pso_polozaji, opt_poz, raspon)
        ev_prosjek, ev_udio = metrics.evaluacije_do_praga(
            pso_povijesti, n_cestica, eps)
        vjer = metrics.vjerojatnost_kvalitete(pso_najbolje, eps, (1, 5))
        sazetak = metrics.sazetak_metrika(pso_najbolje, eps=eps)
        redci_met.append(dict(
            funkcija=f.naziv,
            medijan_pogreske=sazetak["medijan_pogreske"],
            Q1_pogreske=sazetak["Q1_pogreske"],
            rel_udalj_prostor_medijan_pct=float(np.median(rel)),
            success_rate=sazetak["success_rate"],
            evaluacije_do_praga=ev_prosjek,
            P_kvalitete_1=vjer[1],
            P_kvalitete_5=vjer[5]))

    return (pd.DataFrame(redci_usp), pd.DataFrame(redci_met), krivulje)


if __name__ == "__main__":
    # Brzi smoke test
    df = eksperiment_dimenzije(dimenzije=(2, 10))
    print(df.to_string(index=False))
