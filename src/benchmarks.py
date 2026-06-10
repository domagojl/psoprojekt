

import numpy as np


class BenchmarkFunkcija:

    def __init__(self, naziv, donja_granica, gornja_granica,
                 globalni_optimum, karakteristika):
        self.naziv = naziv
        self.donja_granica = donja_granica          # skalar, isti za sve dimenzije
        self.gornja_granica = gornja_granica
        self.globalni_optimum = globalni_optimum     # poznata minimalna vrijednost 
        self.karakteristika = karakteristika         # "unimodalna" / "multimodalna"

    def __call__(self, x):
        """x je 1D numpy polje (jedna cestica) ili 2D (cijeli roj, red = cestica)."""
        raise NotImplementedError

    def granice(self, dim):
        """Vraca (donja, gornja) kao polja duljine dim."""
        donja = np.full(dim, self.donja_granica, dtype=float)
        gornja = np.full(dim, self.gornja_granica, dtype=float)
        return donja, gornja


class Sphere(BenchmarkFunkcija):
    """f(x) = sum(x_i^2). Unimodalna, glatka, najjednostavnija. Optimum 0 u (0,...,0)."""

    def __init__(self):
        super().__init__("Sphere", -5.12, 5.12, 0.0, "unimodalna")

    def __call__(self, x):
        x = np.atleast_2d(x)
        return np.sum(x ** 2, axis=1)


class Rosenbrock(BenchmarkFunkcija):
    

    def __init__(self):
        super().__init__("Rosenbrock", -2.048, 2.048, 0.0, "unimodalna")

    def __call__(self, x):
        x = np.atleast_2d(x)
        return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2
                      + (1 - x[:, :-1]) ** 2, axis=1)


class Rastrigin(BenchmarkFunkcija):
    

    def __init__(self):
        super().__init__("Rastrigin", -5.12, 5.12, 0.0, "multimodalna")

    def __call__(self, x):
        x = np.atleast_2d(x)
        D = x.shape[1]
        return 10.0 * D + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


class Ackley(BenchmarkFunkcija):
   
    def __init__(self):
        super().__init__("Ackley", -32.768, 32.768, 0.0, "multimodalna")

    def __call__(self, x):
        x = np.atleast_2d(x)
        D = x.shape[1]
        clan1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=1) / D))
        clan2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x), axis=1) / D)
        return clan1 + clan2 + 20.0 + np.e


class Griewank(BenchmarkFunkcija):

    def __init__(self):
        super().__init__("Griewank", -600.0, 600.0, 0.0, "multimodalna")

    def __call__(self, x):
        x = np.atleast_2d(x)
        D = x.shape[1]
        i = np.arange(1, D + 1)
        suma = np.sum(x ** 2, axis=1) / 4000.0
        umnozak = np.prod(np.cos(x / np.sqrt(i)), axis=1)
        return 1.0 + suma - umnozak



SVE_FUNKCIJE = [Sphere, Rosenbrock, Rastrigin, Ackley, Griewank]


def dohvati_funkciju(naziv):
    for klasa in SVE_FUNKCIJE:
        inst = klasa()
        if inst.naziv.lower() == naziv.lower():
            return inst
    raise ValueError(f"Nepoznata funkcija: {naziv}")


if __name__ == "__main__":
    # Brza provjera: vrijednost u globalnom optimumu mora biti ~ poznati optimum
    print("Provjera funkcija u globalnom optimumu (D=10):")
    for klasa in SVE_FUNKCIJE:
        f = klasa()
        if f.naziv == "Rosenbrock":
            x_opt = np.ones(10)      # optimum u (1,...,1)
        else:
            x_opt = np.zeros(10)     # optimum u (0,...,0)
        vrijednost = f(x_opt)[0]
        print(f"  {f.naziv:12s} f(x*) = {vrijednost:.6e} "
              f"(ocekivano {f.globalni_optimum})  [{f.karakteristika}]")
