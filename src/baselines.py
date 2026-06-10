import numpy as np

from pso import RezultatPSO


def random_search(funkcija, dim, n_tocaka=30, max_iter=300, seed=None):
    
    rng = np.random.default_rng(seed)
    donja, gornja = funkcija.granice(dim)

    najbolja_vrijednost = np.inf
    najbolji_polozaj = None
    povijest = []

    n_generacija = max_iter + 1
    broj_evaluacija = 0

    for _ in range(n_generacija):
        tocke = rng.uniform(donja, gornja, size=(n_tocaka, dim))
        vrijednosti = funkcija(tocke)
        broj_evaluacija += n_tocaka

        idx = np.argmin(vrijednosti)
        if vrijednosti[idx] < najbolja_vrijednost:
            najbolja_vrijednost = float(vrijednosti[idx])
            najbolji_polozaj = tocke[idx].copy()

        povijest.append(najbolja_vrijednost)

    return RezultatPSO(najbolji_polozaj, najbolja_vrijednost,
                       np.array(povijest), broj_evaluacija)


if __name__ == "__main__":
    from benchmarks import Sphere, Rastrigin
    from pso import pso

    for f in [Sphere(), Rastrigin()]:
        r_pso = pso(f, dim=10, max_iter=300, seed=42)
        r_rnd = random_search(f, dim=10, max_iter=300, seed=42)
        print(f"{f.naziv:12s}  PSO = {r_pso.najbolja_vrijednost:.4e}   "
              f"RND = {r_rnd.najbolja_vrijednost:.4e}   "
              f"(evaluacija: PSO {r_pso.broj_evaluacija}, RND {r_rnd.broj_evaluacija})")
