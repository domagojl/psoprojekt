import numpy as np


class RezultatPSO:
    """Spremnik rezultata jednog pokretanja PSO-a."""

    def __init__(self, najbolji_polozaj, najbolja_vrijednost,
                 povijest_najboljih, broj_evaluacija):
        self.najbolji_polozaj = najbolji_polozaj         # gbest polozaj
        self.najbolja_vrijednost = najbolja_vrijednost   # gbest fitness
        self.povijest_najboljih = povijest_najboljih     # gbest po iteraciji (krivulja konvergencije)
        self.broj_evaluacija = broj_evaluacija           # ukupan broj poziva ciljne funkcije


def pso(funkcija, dim, n_cestica=30, max_iter=200,
        w=0.729, c1=1.49445, c2=1.49445,
        varijanta="vanilla", w_max=0.9, w_min=0.4,
        v_max_udio=0.2, seed=None):

    rng = np.random.default_rng(seed)

    donja, gornja = funkcija.granice(dim)
    raspon = gornja - donja
    v_max = v_max_udio * raspon          # ogranicenje brzine po dimenziji

    # Constriction faktor (Clerc & Kennedy): phi = c1 + c2 > 4
    if varijanta == "constriction":
        phi = c1 + c2
        if phi <= 4:
            # standardna preporuka c1=c2=2.05 -> phi=4.1
            c1 = c2 = 2.05
            phi = c1 + c2
        kappa = 2.0 / abs(2.0 - phi - np.sqrt(phi * phi - 4.0 * phi))
    else:
        kappa = 1.0

    # Inicijalizacija roja: polozaji uniformno u granicama, brzine male
    X = rng.uniform(donja, gornja, size=(n_cestica, dim))
    V = rng.uniform(-raspon, raspon, size=(n_cestica, dim)) * 0.1

    fitness = funkcija(X)
    broj_evaluacija = n_cestica

    # pbest = najbolji polozaj svake cestice do sada
    pbest = X.copy()
    pbest_fitness = fitness.copy()

    # gbest = globalno najbolji polozaj cijelog roja
    idx_best = np.argmin(pbest_fitness)
    gbest = pbest[idx_best].copy()
    gbest_fitness = pbest_fitness[idx_best]

    povijest = [gbest_fitness]

    for t in range(max_iter):
        # Odredi trenutni inercijski faktor
        if varijanta == "inertia_decay":
            w_t = w_max - (w_max - w_min) * (t / max_iter)
        else:
            w_t = w

        # Slucajni faktori (zasebno po komponenti -> bolja raznolikost)
        r1 = rng.random((n_cestica, dim))
        r2 = rng.random((n_cestica, dim))

        kognitivno = c1 * r1 * (pbest - X)
        socijalno = c2 * r2 * (gbest - X)

        if varijanta == "constriction":
            V = kappa * (V + kognitivno + socijalno)
        else:
            V = w_t * V + kognitivno + socijalno

        # Ogranicenje brzine (velocity clamping)
        V = np.clip(V, -v_max, v_max)

        # Pomak cestica
        X = X + V

        # Drzanje cestica unutar granica (reflektiranje na rubovima)
        izvan_donje = X < donja
        izvan_gornje = X > gornja
        X = np.where(izvan_donje, donja, X)
        X = np.where(izvan_gornje, gornja, X)
        # ponisti brzinu u smjeru u kojem je cestica izasla iz prostora
        V = np.where(izvan_donje | izvan_gornje, 0.0, V)

        # Evaluacija i azuriranje pbest / gbest
        fitness = funkcija(X)
        broj_evaluacija += n_cestica

        bolje = fitness < pbest_fitness
        pbest[bolje] = X[bolje]
        pbest_fitness[bolje] = fitness[bolje]

        idx_best = np.argmin(pbest_fitness)
        if pbest_fitness[idx_best] < gbest_fitness:
            gbest = pbest[idx_best].copy()
            gbest_fitness = pbest_fitness[idx_best]

        povijest.append(gbest_fitness)

    return RezultatPSO(gbest, gbest_fitness, np.array(povijest), broj_evaluacija)


if __name__ == "__main__":
   
    from benchmarks import Sphere, Rastrigin

    for f in [Sphere(), Rastrigin()]:
        rez = pso(f, dim=10, n_cestica=30, max_iter=300, seed=42)
        print(f"{f.naziv:12s} najbolja vrijednost = {rez.najbolja_vrijednost:.6e} "
              f"(optimum {f.globalni_optimum}, evaluacija {rez.broj_evaluacija})")
