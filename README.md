# PSO — Optimizacija rojem čestica za kontinuirane probleme

Seminarski projekt iz kolegija **Računalna inteligencija**.

## Sadržaj

Implementacija algoritma optimizacije rojem čestica (PSO) u tri varijante,
primijenjena na pet standardnih benchmark funkcija, uz sustavnu analizu
utjecaja parametara.

## Pokretanje

```bash
pip install -r requirements.txt
cd src
python3 main.py
```

Skripta pokreće sve eksperimente i sprema rezultate u `rezultati/`
(tablice u CSV-u, grafovi u PNG-u). Cijeli postupak traje ~1 minutu.

## Pojedinačni moduli

```bash
python3 src/benchmarks.py     # provjera testnih funkcija u optimumu
python3 src/pso.py            # brzi test PSO jezgre
python3 src/experiments.py    # smoke test eksperimenata
```

## Struktura

| Datoteka | Sadržaj |
|---|---|
| `src/benchmarks.py` | Testne funkcije (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank) |
| `src/pso.py` | Jezgra PSO-a: vanilla, inertia_decay, constriction |
| `src/baselines.py` | RND (nasumično pretraživanje) — baseline za usporedbu |
| `src/metrics.py` | Metrike: success rate, brzina konvergencije, vjerojatnost kvalitete |
| `src/experiments.py` | Serije eksperimenata, statistika preko 30 pokretanja |
| `src/visualizations.py` | Krivulje konvergencije, box plotovi, 2D roj, 3D krajolici, heatmapa |
| `src/main.py` | Orkestracija — pokreće sve i sprema rezultate |
| `DOKUMENTACIJA.md` | Dokumentacija projekta (opis, postav, rezultati, analiza) |

## Glavni rezultati

Detalji u `DOKUMENTACIJA.md`. Ukratko: inercijski faktor je najosjetljiviji
parametar; $w = 0{,}729$ je robustan izbor; linearni pad inercije pomaže kod
glatkih funkcija ali ne kod Rosenbrocka; izbor varijante ovisi o problemu.
