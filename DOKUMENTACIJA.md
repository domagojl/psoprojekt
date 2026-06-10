# Rješavanje kontinuiranih problema optimizacijom rojem čestica (PSO)

**Kolegij:** Računalna inteligencija
**Tema:** Rješavanje kontinuiranih problema metodom računalne inteligencije (PSO)

---

## 1. Opis implementacije

### 1.1. Algoritam

Implementiran je algoritam optimizacije rojem čestica (eng. *Particle Swarm
Optimization*, PSO) za minimizaciju kontinuiranih funkcija. Roj se sastoji od
$N$ čestica, gdje svaka čestica $i$ ima položaj $\mathbf{x}_i$ i brzinu
$\mathbf{v}_i$ u $D$-dimenzionalnom prostoru pretraživanja. Svaka čestica pamti
svoj dosad najbolji položaj (`pbest`), a cijeli roj dijeli globalno najbolji
položaj (`gbest`, *gbest* topologija).

U svakoj iteraciji brzina i položaj ažuriraju se prema:

$$
\mathbf{v}_i^{(t+1)} = w\,\mathbf{v}_i^{(t)}
  + c_1 r_1 (\mathbf{p}_i - \mathbf{x}_i^{(t)})
  + c_2 r_2 (\mathbf{g} - \mathbf{x}_i^{(t)})
$$

$$
\mathbf{x}_i^{(t+1)} = \mathbf{x}_i^{(t)} + \mathbf{v}_i^{(t+1)}
$$

gdje su $w$ inercijski faktor, $c_1$ kognitivni i $c_2$ socijalni koeficijent,
a $r_1, r_2 \sim U(0,1)$ generirani neovisno **za svaku komponentu** svake
čestice (komponentni pristup daje veću raznolikost od skalarnog).

### 1.2. Varijante

Implementirane su tri varijante kontrole brzine:

1. **vanilla** — konstantni inercijski faktor $w$ kroz sve iteracije.
2. **inertia_decay** — linearni pad inercije $w(t) = w_{max} - (w_{max} - w_{min})\cdot t/T$,
   tipično od $0{,}9$ do $0{,}4$. Cilj: jaka eksploracija na početku, fina
   eksploatacija pri kraju.
3. **constriction** — *constriction* faktor (Clerc i Kennedy, 2002):
   $\chi = \dfrac{2}{|2 - \varphi - \sqrt{\varphi^2 - 4\varphi}|}$, gdje je
   $\varphi = c_1 + c_2 > 4$. Brzina se množi s $\chi$ umjesto inercijskog člana,
   što teorijski jamči konvergenciju bez eksplicitnog ograničavanja brzine.

### 1.3. Dodatni mehanizmi

- **Ograničavanje brzine (*velocity clamping*):** $|v| \le v_{max} = 0{,}2 \cdot$ raspon
  pretraživanja, sprječava "eksploziju" roja.
- **Rubni uvjeti:** čestice koje izađu iz prostora vraćaju se na granicu, a
  brzina u tom smjeru se poništava.
- **Vektorizacija:** cijeli roj ažurira se odjednom NumPy matričnim operacijama
  (matrica $N \times D$), što daje znatno ubrzanje u odnosu na petlju po česticama.

### 1.4. Struktura programskog koda

```
pso_projekt/
├── src/
│   ├── benchmarks.py       # testne funkcije + poznati optimumi
│   ├── pso.py              # jezgra algoritma (3 varijante)
│   ├── baselines.py        # RND (nasumično pretraživanje) za usporedbu
│   ├── metrics.py          # metrike: success rate, brzina, vjerojatnost kvalitete
│   ├── experiments.py      # serije eksperimenata, statistika
│   ├── visualizations.py   # grafovi (uklj. 3D krajolike)
│   └── main.py             # orkestracija: pokreće sve, sprema rezultate
├── rezultati/
│   ├── tablice/            # CSV rezultati
│   └── grafovi/            # PNG grafovi
└── requirements.txt
```

Jezik: **Python 3** (NumPy, pandas, matplotlib, SciPy). Pokretanje: `python3 src/main.py`.

---

## 2. Eksperimentalni postav

### 2.1. Testne funkcije

Korišteno je pet standardnih benchmark funkcija s poznatim globalnim optimumom
$f(\mathbf{x}^*) = 0$:

| Funkcija | Granice | Karakteristika | Optimum u |
|---|---|---|---|
| Sphere | $[-5{,}12;\ 5{,}12]$ | unimodalna, glatka | $(0,\dots,0)$ |
| Rosenbrock | $[-2{,}048;\ 2{,}048]$ | unimodalna, uska zakrivljena dolina | $(1,\dots,1)$ |
| Rastrigin | $[-5{,}12;\ 5{,}12]$ | multimodalna, mnogo lokalnih minimuma | $(0,\dots,0)$ |
| Ackley | $[-32{,}768;\ 32{,}768]$ | multimodalna, oštar globalni minimum | $(0,\dots,0)$ |
| Griewank | $[-600;\ 600]$ | multimodalna | $(0,\dots,0)$ |

### 2.2. Metodologija

- Svaka konfiguracija pokrenuta je **30 neovisnih puta** s različitim sjemenom
  generatora slučajnih brojeva (reproducibilno: `seed = 1000 + i`).
- Izvještavaju se **srednja vrijednost ± standardna devijacija**, najbolji,
  najgori i medijan preko 30 pokretanja.
- Krivulje konvergencije dobivene su **usrednjavanjem** vrijednosti `gbest` po
  iteraciji preko svih 30 pokretanja.
- Zadani parametri (kad se ne variraju): $N = 30$, $w = 0{,}729$,
  $c_1 = c_2 = 1{,}49445$ (standardne vrijednosti iz literature), $T = 300$
  iteracija, $D = 10$ dimenzija.

### 2.3. Eksperimenti

| Oznaka | Eksperiment | Variranje |
|---|---|---|
| E0 | Skaliranje po dimenzijama | $D \in \{2, 10, 30\}$ |
| E1 | Utjecaj veličine roja | $N \in \{10, 20, 30, 50, 100\}$ |
| E2 | Utjecaj inercijskog faktora | $w \in \{0{,}4;\ 0{,}6;\ 0{,}729;\ 0{,}9\}$ |
| E3 | Utjecaj koeficijenata | $(c_1, c_2) \in \{(2;2), (2{,}5;0{,}5), (0{,}5;2{,}5), (1{,}49;1{,}49)\}$ |
| E4 | Usporedba varijanti + Wilcoxonov test | vanilla / inertia_decay / constriction |
| E5 | Usporedba s baselineom (PSO vs RND) | nasumično pretraživanje, jednak broj evaluacija |
| E6 | Metrike u stilu analize s predavanja | success rate, brzina, vjerojatnost kvalitete |
| E7 | 3D prikaz krajolika funkcija | vizualizacija težine problema |

---

## 3. Rezultati

> Sve tablice nalaze se u `rezultati/tablice/` (CSV), a grafovi u
> `rezultati/grafovi/` (PNG). Ispod su prikazani ključni nalazi.

### 3.1. Skaliranje po dimenzijama (E0)

Kvaliteta rješenja očekivano pada s porastom dimenzije. Sphere ostaje praktički
riješen i u 30D (srednja $\approx 4{,}7\cdot10^{-4}$), dok multimodalne funkcije
postaju znatno teže:

| Funkcija | $D=2$ | $D=10$ | $D=30$ |
|---|---|---|---|
| Sphere | $3{,}2\cdot10^{-29}$ | $7{,}1\cdot10^{-15}$ | $4{,}7\cdot10^{-4}$ |
| Rosenbrock | $1{,}5\cdot10^{-11}$ | $4{,}01$ | $27{,}0$ |
| Rastrigin | $0{,}03$ | $7{,}43$ | $62{,}6$ |
| Ackley | $4{,}9\cdot10^{-14}$ | $0{,}055$ | $2{,}15$ |
| Griewank | $3{,}2\cdot10^{-3}$ | $0{,}081$ | $0{,}17$ |

*(srednje vrijednosti preko 30 pokretanja)*

### 3.2. Utjecaj veličine roja (E1)

Graf: `01_konvergencija_velicina_roja.png`. Veći roj daje stabilnije i bolje
rezultate, ali uz proporcionalno više evaluacija ciljne funkcije. Tipično
zasićenje nastupa oko $N = 30$–$50$; daljnje povećanje na $N = 100$ donosi malu
dobit po cijenu dvostrukog troška. Za multimodalne funkcije veći roj pomaže
izbjeći zaglavljivanje u lokalnim minimumima.

### 3.3. Utjecaj inercijskog faktora $w$ (E2)

Graf: `02_konvergencija_inercija.png`. Inercija ima **najjači utjecaj** od svih
parametara:

| Funkcija | $w=0{,}4$ | $w=0{,}6$ | $w=0{,}729$ | $w=0{,}9$ |
|---|---|---|---|---|
| Sphere | $2{,}9\cdot10^{-4}$ | $\mathbf{1{,}3\cdot10^{-26}}$ | $7{,}1\cdot10^{-15}$ | $0{,}097$ |
| Rosenbrock | $9{,}08$ | $5{,}20$ | $\mathbf{4{,}01}$ | $9{,}52$ |
| Rastrigin | $14{,}4$ | $12{,}5$ | $\mathbf{7{,}43}$ | $28{,}2$ |
| Ackley | $1{,}69$ | $0{,}32$ | $\mathbf{0{,}055}$ | $4{,}27$ |
| Griewank | $0{,}118$ | $0{,}108$ | $\mathbf{0{,}081}$ | $1{,}31$ |

Ključni nalaz: $w = 0{,}9$ je **dosljedno najgori** — previsoka inercija drži
čestice u stalnom kretanju i one ne uspijevaju "sletjeti" u optimum. Vrijednost
$w = 0{,}729$ (teorijski izvedena u literaturi) najbolja je za četiri od pet
funkcija, dok mali $w = 0{,}6$ daje izvanredan rezultat na glatkoj Sphere
funkciji ($\approx 10^{-26}$).

### 3.4. Utjecaj koeficijenata $c_1$ i $c_2$ (E3)

Tablica: `03_koeficijenti.csv`. Simetrične vrijednosti $c_1 = c_2$ daju
najuravnoteženije rezultate. Asimetrija $c_1 \gg c_2$ (čestica više "sluša"
samu sebe) usporava konvergenciju jer se gubi dijeljenje informacija kroz roj,
dok $c_2 \gg c_1$ (jako privlačenje prema `gbest`) ubrzava konvergenciju ali
povećava rizik preuranjene konvergencije u lokalni minimum kod multimodalnih
funkcija.

### 3.5. Usporedba varijanti (E4)

Grafovi: `04_konvergencija_varijante.png`, `05_boxplot_varijante.png`.

| Funkcija | vanilla | inertia_decay | constriction |
|---|---|---|---|
| Sphere | $7{,}1\cdot10^{-15}$ | $\mathbf{3{,}7\cdot10^{-17}}$ | $1{,}3\cdot10^{-14}$ |
| Rosenbrock | $\mathbf{4{,}01}$ | $5{,}12$ | $4{,}05$ |
| Rastrigin | $7{,}43$ | $7{,}53$ | $\mathbf{7{,}15}$ |
| Ackley | $0{,}055$ | $\mathbf{0{,}039}$ | $\mathbf{0{,}039}$ |
| Griewank | $\mathbf{0{,}081}$ | $0{,}098$ | $0{,}093$ |

**Wilcoxonov test predznaka i ranga** (`inertia_decay` vs `vanilla`, uparena
pokretanja, $\alpha = 0{,}05$):

| Funkcija | $p$-vrijednost | Značajno? | Bolji medijan |
|---|---|---|---|
| Sphere | $1{,}9\cdot10^{-9}$ | da | inertia_decay |
| Rosenbrock | $1{,}2\cdot10^{-4}$ | da | vanilla |
| Rastrigin | $0{,}871$ | ne | — |
| Ackley | $3{,}8\cdot10^{-6}$ | da | inertia_decay |
| Griewank | $0{,}124$ | ne | — |

### 3.6. Usporedba s baselineom: PSO vs nasumično pretraživanje (E5)

Grafovi: `11_konvergencija_pso_vs_rnd.png`. Da bi se utvrdilo **uči li PSO
uopće**, uspoređen je s nasumičnim pretraživanjem (RND) uz **jednak broj
evaluacija** ciljne funkcije. RND u svakoj generaciji uzorkuje nove nasumične
točke i pamti najbolju, ali ne koristi nikakvu informaciju iz prošlosti.

| Funkcija | PSO (srednja) | RND (srednja) | PSO success | RND success |
|---|---|---|---|---|
| Sphere | $\approx 10^{-14}$ | $\approx 14{,}4$ | 100 % | 0 % |
| Rosenbrock | $\approx 3{,}6$ | $\approx 227$ | 0 % | 0 % |
| Rastrigin | $\approx 6{,}6$ | $\approx 72{,}5$ | 0 % | 0 % |
| Ackley | $\approx 0{,}16$ | $\approx 17{,}4$ | 90 % | 0 % |
| Griewank | $\approx 0{,}085$ | $\approx 50{,}6$ | 0 % | 0 % |

*(success rate = udio pokretanja s apsolutnom pogreškom $\le 10^{-3}$; vrijednosti
iz ilustrativnog pokretanja, konačne u CSV-u `10_pso_vs_rnd.csv`)*

PSO **uvjerljivo nadmašuje RND na svim funkcijama**, tipično za nekoliko redova
veličine. Na krivuljama je to očito: PSO naglo ponire, dok RND ostaje gotovo
ravan. Ovo potvrđuje da je prednost PSO-a posljedica učenja (`pbest`/`gbest`
mehanizma), a ne pukog broja evaluacija.

### 3.7. Metrike u stilu analize s predavanja (E6)

Tablica: `11_metrike_seminar.csv`. Uz srednju vrijednost izračunate su i
praktične metrike:

- **medijan i Q1 pogreške** — robusniji od aritmetičke sredine na koju jako
  utječu *outlieri* (kao što je istaknuto i na predavanju).
- **success rate** — udio pokretanja unutar praga $\varepsilon = 10^{-3}$.
- **broj evaluacija do praga** — mjeri *brzinu* konvergencije, ne samo kvalitetu.
- **vjerojatnost postizanja kvalitete u $N$ pokušaja** prema binomnoj formuli
  $P = 1 - (1-p)^N$, gdje je $p$ udio uspješnih pojedinačnih pokretanja. Npr. za
  Sphere $P(1) = 100\%$; za Ackley $P(1) \approx 90\%$, $P(5) \approx 100\%$ —
  pokretanje algoritma više puta i uzimanje najboljeg rezultata dramatično
  povećava pouzdanost.

### 3.8. Krajolici testnih funkcija (E7)

Graf: `12_krajolici_3d.png`. 3D prikaz površina objašnjava *zašto* se rezultati
razlikuju: Sphere je glatka zdjela (lako), Rosenbrock zakrivljena dolina,
Rastrigin "jajasti karton" s mnoštvom lokalnih minimuma (teško), Ackley lijevak
s valovima, Griewank valovita površina.

### 3.9. Vizualizacije za intuitivno objašnjenje

- `07_roj_ackley_2d.png`, `08_roj_rastrigin_2d.png` — konturni prikaz funkcije
  s pozicijama čestica u iteracijama 0, 5, 15 i 59. Jasno se vidi kako roj
  iz nasumičnog raspršenog stanja konvergira prema globalnom optimumu.
- `09_heatmapa_rastrigin.png` — heatmapa interakcije veličine roja i inercije
  na Rastrigin funkciji.

---

## 4. Analiza i diskusija

Eksperimenti pokazuju nekoliko jasnih zaključaka:

1. **Inercija je najosjetljiviji parametar.** Prevelik $w$ (0,9) sustavno
   pogoršava sve funkcije jer onemogućuje finu eksploataciju. Preporučena
   vrijednost iz literature ($w \approx 0{,}729$) potvrđuje se kao robustan
   izbor.

2. **Linearni pad inercije (`inertia_decay`) pomaže kod glatkih i
   "blago" multimodalnih funkcija** (Sphere, Ackley) gdje je korisno rano
   istraživati pa potom precizno eksploatirati. Wilcoxonov test potvrđuje
   statistički značajnu prednost ($p < 0{,}05$). Međutim, kod Rosenbrocka
   **vanilla pobjeđuje** — uska zakrivljena dolina zahtijeva trajno održavanje
   inercije, a njeno smanjivanje pri kraju "zaustavi" čestice prerano. Time se
   pokazuje da ne postoji univerzalno najbolja varijanta (u skladu s *No Free
   Lunch* teoremom).

3. **Constriction varijanta** daje rezultate vrlo bliske vanilla varijanti, što
   je očekivano jer su matematički povezane; prednost joj je što ne zahtijeva
   ručno biranje $w$.

4. **Dimenzionalnost** dramatično povećava težinu multimodalnih problema
   (Rastrigin: od $0{,}03$ u 2D do $62{,}6$ u 30D), dok unimodalne glatke
   funkcije ostaju rješive.

5. **Veličina roja** ima opadajući prinos — nakon $N \approx 30$–$50$ dodatne
   čestice rijetko opravdavaju trošak.

6. **Prednost nad nasumičnim pretraživanjem.** Uz jednak broj evaluacija PSO
   nadmašuje RND za nekoliko redova veličine na svim funkcijama, čime je
   potvrđeno da algoritam stvarno *uči* iz prethodnih pokušaja, a ne da samo
   ima sreće. Ovo je ključna provjera bez koje apsolutne vrijednosti nemaju
   referentnu mjeru.

### Smjernice za izbor parametara

Na temelju rezultata, kao robustan zadani izbor preporučuje se: $w = 0{,}729$
(ili `inertia_decay` 0,9 → 0,4 za glatke funkcije), $c_1 = c_2 \approx 1{,}5$–$2{,}0$,
$N = 30$–$50$.

---

## 5. Zaključak

Implementiran je vektorizirani PSO s tri varijante i sustavno testiran na pet
standardnih benchmark funkcija uz strogu metodologiju (30 pokretanja po
konfiguraciji, statistička analiza). Pokazano je da PSO pouzdano rješava
unimodalne probleme, da je inercijski faktor presudan za uspjeh, te da izbor
najbolje varijante ovisi o krajoliku funkcije. Statistički test (Wilcoxon)
potvrdio je značajnost uočenih razlika.

---

*Reprodukcija rezultata: `python3 src/main.py`. Svi grafovi i tablice generiraju
se automatski u `rezultati/`.*
