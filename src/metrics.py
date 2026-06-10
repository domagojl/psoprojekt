import numpy as np


def apsolutna_pogreska(najbolje_vrijednosti, optimum=0.0):
    """Vektor |f - f*| za niz konacnih vrijednosti."""
    return np.abs(np.asarray(najbolje_vrijednosti) - optimum)


def relativna_udaljenost_prostor(polozaji, optimum_polozaj, raspon):

    polozaji = np.atleast_2d(polozaji)
    dijagonala = np.linalg.norm(raspon)        # maksimalna moguca udaljenost
    udaljenosti = np.linalg.norm(polozaji - optimum_polozaj, axis=1)
    return 100.0 * udaljenosti / dijagonala


def success_rate(najbolje_vrijednosti, eps=1e-3, optimum=0.0):
    """Udio (%) pokretanja kojima je apsolutna pogreska <= eps."""
    pogreske = apsolutna_pogreska(najbolje_vrijednosti, optimum)
    return 100.0 * np.mean(pogreske <= eps)


def evaluacije_do_praga(povijesti, n_po_iteraciji, eps=1e-3, optimum=0.0):

    povijesti = np.atleast_2d(povijesti)
    evaluacije = []
    for red in povijesti:
        pogreska = np.abs(red - optimum)
        ispod = np.where(pogreska <= eps)[0]
        if len(ispod) > 0:
            prva_iter = ispod[0]
            evaluacije.append(prva_iter * n_po_iteraciji)
    if len(evaluacije) == 0:
        return np.nan, 0.0
    udio = len(evaluacije) / len(povijesti)
    return float(np.mean(evaluacije)), 100.0 * udio


def vjerojatnost_kvalitete(najbolje_vrijednosti, prag, n_pokusaja_lista=(1, 5),
                           optimum=0.0):

    pogreske = apsolutna_pogreska(najbolje_vrijednosti, optimum)
    p = np.mean(pogreske <= prag)              # ocjena vjerojatnosti za 1 pokusaj
    rezultat = {}
    for N in n_pokusaja_lista:
        rezultat[N] = 100.0 * (1.0 - (1.0 - p) ** N)
    return rezultat


def sazetak_metrika(najbolje_vrijednosti, optimum=0.0, eps=1e-3):
    pogreske = apsolutna_pogreska(najbolje_vrijednosti, optimum)
    return dict(
        najbolja_pogreska=float(np.min(pogreske)),
        medijan_pogreske=float(np.median(pogreske)),
        Q1_pogreske=float(np.percentile(pogreske, 25)),
        srednja_pogreska=float(np.mean(pogreske)),
        success_rate=success_rate(najbolje_vrijednosti, eps, optimum),
    )


if __name__ == "__main__":
    # Demo
    np.random.seed(0)
    uzorak = np.abs(np.random.normal(0, 0.01, 30))   # simulirane pogreske
    print("Sazetak:", sazetak_metrika(uzorak, eps=1e-2))
    print("Vjerojatnost (prag 1e-2):", vjerojatnost_kvalitete(uzorak, 1e-2))
