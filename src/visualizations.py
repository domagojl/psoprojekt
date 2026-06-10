

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from pso import pso

# ---- Profesionalni stil (colorblind-friendly) ---------------------------
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
})
PALETA = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
STILOVI = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


def _log_safe(y):
    
    y = np.asarray(y, dtype=float)
    return np.maximum(y, 1e-16)


def krivulje_konvergencije(krivulje, kljucevi_po_funkciji, naziv_serije,
                           oznaka_legende, putanja):
  
    funkcije = sorted({k[0] for k in krivulje})
    n = len(funkcije)
    n_col = 3
    n_row = (n + n_col - 1) // n_col

    fig, axes = plt.subplots(n_row, n_col, figsize=(5 * n_col, 4 * n_row))
    axes = np.atleast_1d(axes).flatten()

    for i, fnaziv in enumerate(funkcije):
        ax = axes[i]
        for j, kljuc in enumerate(kljucevi_po_funkciji):
            povijest = krivulje[(fnaziv, kljuc)]
            ax.plot(_log_safe(povijest), label=oznaka_legende(kljuc),
                    color=PALETA[j % len(PALETA)],
                    linestyle=STILOVI[j % len(STILOVI)], linewidth=1.8)
        ax.set_yscale("log")
        ax.set_title(fnaziv)
        ax.set_xlabel("Iteracija")
        ax.set_ylabel("Najbolja vrijednost (gbest)")
        ax.legend(frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Krivulje konvergencije — {naziv_serije}",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(putanja, dpi=150, bbox_inches="tight")
    plt.close(fig)


def box_plot_varijanti(najbolje_po_konfig, varijante, putanja):

    funkcije = sorted({k[0] for k in najbolje_po_konfig})
    n = len(funkcije)
    n_col = 3
    n_row = (n + n_col - 1) // n_col

    fig, axes = plt.subplots(n_row, n_col, figsize=(5 * n_col, 4 * n_row))
    axes = np.atleast_1d(axes).flatten()

    for i, fnaziv in enumerate(funkcije):
        ax = axes[i]
        podaci = [_log_safe(najbolje_po_konfig[(fnaziv, v)]) for v in varijante]
        bp = ax.boxplot(podaci, labels=varijante, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5))
        for patch, c in zip(bp["boxes"], PALETA):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        ax.set_yscale("log")
        ax.set_title(fnaziv)
        ax.set_ylabel("Najbolja vrijednost (log)")
        ax.tick_params(axis="x", rotation=15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Distribucija rezultata po varijanti PSO-a (30 pokretanja)",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(putanja, dpi=150, bbox_inches="tight")
    plt.close(fig)


def kontura_s_cesticama(funkcija, putanja, n_cestica=30, max_iter=60, seed=7):

    rng = np.random.default_rng(seed)
    dim = 2
    donja, gornja = funkcija.granice(dim)
    raspon = gornja - donja
    v_max = 0.2 * raspon

    X = rng.uniform(donja, gornja, size=(n_cestica, dim))
    V = rng.uniform(-raspon, raspon, size=(n_cestica, dim)) * 0.1
    fitness = funkcija(X)
    pbest = X.copy(); pbest_fit = fitness.copy()
    gbest = X[np.argmin(fitness)].copy(); gbest_fit = fitness.min()

    snimi_u = [0, 5, 15, max_iter - 1]
    snimke = {}

    for t in range(max_iter):
        if t in snimi_u:
            snimke[t] = X.copy()
        w = 0.9 - (0.9 - 0.4) * (t / max_iter)
        r1 = rng.random((n_cestica, dim)); r2 = rng.random((n_cestica, dim))
        V = w * V + 1.49445 * r1 * (pbest - X) + 1.49445 * r2 * (gbest - X)
        V = np.clip(V, -v_max, v_max)
        X = np.clip(X + V, donja, gornja)
        fitness = funkcija(X)
        bolje = fitness < pbest_fit
        pbest[bolje] = X[bolje]; pbest_fit[bolje] = fitness[bolje]
        if pbest_fit.min() < gbest_fit:
            gbest = pbest[np.argmin(pbest_fit)].copy(); gbest_fit = pbest_fit.min()

    # Konturna podloga
    g = np.linspace(donja[0], gornja[0], 300)
    XX, YY = np.meshgrid(g, g)
    tocke = np.column_stack([XX.ravel(), YY.ravel()])
    ZZ = funkcija(tocke).reshape(XX.shape)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    axes = axes.flatten()
    for ax, t in zip(axes, snimi_u):
        ax.contourf(XX, YY, _log_safe(ZZ), levels=30, cmap="viridis", alpha=0.85)
        pol = snimke[t]
        ax.scatter(pol[:, 0], pol[:, 1], c="white", edgecolors="black",
                   s=35, linewidths=0.6, zorder=3)
        ax.scatter([gbest[0]], [gbest[1]], marker="*", c="red", s=260,
                   edgecolors="black", linewidths=0.8, zorder=4, label="gbest")
        ax.set_title(f"Iteracija {t}")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
        leg = ax.legend(loc="upper right", framealpha=1.0)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor("black")

    fig.suptitle(f"Kretanje roja na funkciji {funkcija.naziv} (2D)",
                 fontsize=15, fontweight="bold", y=1.00)
    plt.tight_layout()
    fig.savefig(putanja, dpi=150, bbox_inches="tight")
    plt.close(fig)


def heatmapa_parametara(funkcija, putanja, n_vrijednosti=(10, 20, 30, 50, 100),
                        w_vrijednosti=(0.4, 0.5, 0.6, 0.729, 0.9),
                        n_ponavljanja=15, max_iter=200):
 
    M = np.zeros((len(n_vrijednosti), len(w_vrijednosti)))
    for i, n in enumerate(n_vrijednosti):
        for j, w in enumerate(w_vrijednosti):
            vrijednosti = []
            for s in range(n_ponavljanja):
                rez = pso(funkcija, dim=10, n_cestica=n, w=w,
                          max_iter=max_iter, seed=2000 + s)
                vrijednosti.append(rez.najbolja_vrijednost)
            M[i, j] = np.log10(max(np.mean(vrijednosti), 1e-16))

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(M, cmap="YlOrRd", aspect="auto", origin="lower")
    ax.set_xticks(range(len(w_vrijednosti)))
    ax.set_xticklabels([str(w) for w in w_vrijednosti])
    ax.set_yticks(range(len(n_vrijednosti)))
    ax.set_yticklabels([str(n) for n in n_vrijednosti])
    ax.set_xlabel("Inercijski faktor w")
    ax.set_ylabel("Velicina roja")
    ax.set_title(f"log10(srednja vrijednost) — {funkcija.naziv} (D=10)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                    color="black", fontsize=9)
    fig.colorbar(im, ax=ax, label="log10(srednja vrijednost)")
    plt.tight_layout()
    fig.savefig(putanja, dpi=150, bbox_inches="tight")
    plt.close(fig)


def krajolik_3d(funkcije, putanja, raspon_prikaza=None):

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registracija 3d projekcije)

    n = len(funkcije)
    n_col = 3
    n_row = (n + n_col - 1) // n_col
    fig = plt.figure(figsize=(5.2 * n_col, 4.2 * n_row))

    for i, f in enumerate(funkcije):
        donja, gornja = f.granice(2)
        # za bolju vizualizaciju ogranicimo raspon kod funkcija sirokog domena
        lo, hi = donja[0], gornja[0]
        if raspon_prikaza and f.naziv in raspon_prikaza:
            lo, hi = raspon_prikaza[f.naziv]
        g = np.linspace(lo, hi, 120)
        XX, YY = np.meshgrid(g, g)
        tocke = np.column_stack([XX.ravel(), YY.ravel()])
        ZZ = f(tocke).reshape(XX.shape)

        ax = fig.add_subplot(n_row, n_col, i + 1, projection="3d")
        ax.plot_surface(XX, YY, ZZ, cmap="viridis", linewidth=0,
                        antialiased=True, alpha=0.95)
        ax.set_title(f"{f.naziv}\n({f.karakteristika})", fontweight="bold")
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("f(x)")
        ax.view_init(elev=45, azim=-60)

    fig.suptitle("Krajolici testnih funkcija (2D)",
                 fontsize=15, fontweight="bold", y=1.00)
    plt.tight_layout()
    fig.savefig(putanja, dpi=150, bbox_inches="tight")
    plt.close(fig)
