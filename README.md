# Riconoscere 5 caratteri scritti a mano (EMNIST)

Progetto di gruppo per *Sistemi di Elaborazione 2* (a.a. 2026/2027).

Il programma riceve l'immagine di un carattere scritto a mano e risponde
**APPARTIENE** se è uno dei 5 caratteri scelti dal gruppo, **NON APPARTIENE**
altrimenti. La decisione la prende una rete neurale convoluzionale scritta in
PyTorch e addestrata sul dataset [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset).

**Caratteri scelti** (si cambiano in [`config.py`](config.py)): **A B C D E**

```text
$ python predici.py esempi/
Caratteri scelti: A B C D E   (strategia completo, soglia 0,50)

font-3.png     ->  NON APPARTIENE  (sembra: 3)              P(appartiene) = 0,00
font-A.png     ->  APPARTIENE      (riconosciuto: A)        P(appartiene) = 1,00
font-D.png     ->  NON APPARTIENE  (sembra: P)              P(appartiene) = 0,45
foto-B.jpg     ->  APPARTIENE      (riconosciuto: B)        P(appartiene) = 1,00
...
```

Sulle 12 immagini di prova in `esempi/` sbaglia solo la D scritta con il font Marker
Felt, stretta e appuntita, che prende per una P (con probabilità 0,45, appena sotto
la soglia): la D è anche il carattere più difficile nel test set.

## Risultati

Sul test set (18.800 immagini mai viste in addestramento, 2.000 delle quali sono dei
caratteri scelti), con soglia 0,5:

| Strategia | Accuratezza | Sensibilità | Specificità | Precisione | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| **completo** | **99,21%** | **95,90%** | 99,61% | 96,67% | **96,29%** | **0,9979** |
| binario | 99,06% | 94,25% | **99,63%** | **96,82%** | 95,52% | 0,9974 |

In pratica, con la strategia *completo*, dei 2.000 caratteri scelti ne riconosce
1.918, e dei 16.800 altri caratteri ne scambia 66 per caratteri scelti. Il carattere
scelto più difficile è la **D** (89%): quando sbaglia la prende quasi sempre per uno
**0** o una **O**. Tra gli altri caratteri i più ingannevoli sono 0, P, a e d (circa
2% di risposte sbagliate ciascuno).

Sugli altri caratteri le due strategie sbagliano più o meno allo stesso modo, ma la
*completo* riconosce più spesso quelli scelti. Sulle immagini in cui le due risposte
differiscono ha ragione la *completo* 68 volte e la *binario* 39 (test di McNemar
esatto, p = 0,007); sui soli caratteri scelti 51 contro 18 (p < 0,001). Una
spiegazione plausibile: imparando tutti i 47 caratteri la rete è costretta a
distinguere esplicitamente coppie come B e 8 o D e 0, mentre con il solo "sì / no"
riceve un'informazione più povera. La rete *completo* riconosce il carattere esatto
tra i 47 nell'88,4% dei casi: il compito "appartiene sì / no" è più facile, perché
uno scambio tra due caratteri scelti (o tra due non scelti) non cambia la risposta.

![Quante volte il sistema risponde "appartiene", carattere per carattere](risultati/completo_per_carattere.png)

![Risposte su immagini a caso del test set](risultati/completo_esempi.png)

Tutto il resto è in [`risultati/`](risultati/): metriche complete
([completo](risultati/completo_metriche.md), [binario](risultati/binario_metriche.md),
[confronto](risultati/confronto.md)), curve ROC e compromesso sulla soglia
([confronto_roc.png](risultati/confronto_roc.png)), una selezione di errori
([completo_errori.png](risultati/completo_errori.png)) e l'andamento dell'addestramento
([completo_addestramento.png](risultati/completo_addestramento.png)).

### Un problema trovato strada facendo: neuroni spenti

Nella prima versione l'ultimo strato nascosto usava la ReLU, che vale 0 per ogni
input negativo. Con la strategia *binario* la rete sembrava funzionare (98,8% di
risposte giuste sul test set), ma a quasi due terzi dei caratteri scelti dava
**esattamente la stessa** probabilità, 0,88, e mai di più.

Per quelle immagini tutti i 128 neuroni dell'ultimo strato nascosto erano a 0, quindi
la risposta era soltanto il *bias* dell'ultimo strato (2,02, e sigmoide(2,02) = 0,88).
Un neurone ReLU a 0 ha gradiente 0: da lì la rete non poteva più imparare a
riconoscere i caratteri scelti "in positivo". La spiegazione più probabile è lo
sbilanciamento: i caratteri scelti sono solo il 10,6% delle immagini, così la rete
ha dedicato i neuroni a dire "questo non è uno dei 5". Lo suggerisce anche il fatto
che pesare di più i caratteri scelti nella loss fa sparire il problema.

Tre varianti a confronto, 6 epoche, sulla validazione
([`esperimenti/neuroni_spenti.py`](esperimenti/neuroni_spenti.py)):

| Variante | Risposte giuste | AUC | P massima a un carattere scelto | Caratteri scelti con esattamente quella P |
|---|---:|---:|---:|---:|
| ReLU (prima versione) | 98,48% | 0,9950 | 0,76 | 58% |
| **LeakyReLU** (adottata) | **98,77%** | **0,9963** | 1,00 | 0,1% |
| ReLU con i caratteri scelti pesati di più (`pos_weight`) | 97,50% | 0,9960 | 1,00 | 0,1% |

La LeakyReLU lascia passare un piccolo gradiente anche quando il neurone è "spento"
e risolve il problema senza cambiare la loss. Pesare di più i caratteri scelti lo
risolve ugualmente, ma sposta le probabilità verso "appartiene" e con la soglia 0,5
aumentano i falsi positivi. Per un confronto alla pari la LeakyReLU è usata in
entrambe le strategie.

## Come funziona

1. **Dati.** Lo split *balanced* di EMNIST ha 47 classi (10 cifre, 26 maiuscole,
   11 minuscole) con 2.400 immagini di training e 400 di test ciascuna, in scala di
   grigi a 28×28 pixel. Il 10% del training è tenuto da parte come **validazione**
   per scegliere l'epoca migliore; il **test set** (18.800 immagini) si usa solo alla
   fine, per misurare la qualità. Le scelte (epoche, parametri) si fanno guardando
   la validazione, mai il test.
2. **Rete.** Due blocchi *convoluzione → batch normalization → ReLU → max pooling*
   estraggono tratti, curve e incroci; due strati lineari (con LeakyReLU e dropout)
   danno i punteggi finali (circa 430.000 parametri, [`modello.py`](modello.py)). Durante
   l'addestramento le immagini vengono leggermente ruotate, spostate e ridimensionate
   a caso (*aumento dei dati*), così la rete non dipende dalla posizione esatta del
   carattere.
3. **Due strategie** per arrivare alla risposta sì/no:
   - **completo**: la rete impara a riconoscere tutti i 47 caratteri; la probabilità
     di appartenere è la **somma delle probabilità dei 5 caratteri scelti**. Se
     cambiate i caratteri scelti non serve riaddestrare.
   - **binario**: la rete impara direttamente "appartiene sì / no" (un'uscita con
     funzione sigmoide, come il perceptrone dell'esercitazione 7). Se cambiate i
     caratteri bisogna riaddestrarla.
4. **Decisione.** Se P(appartiene) supera la soglia (0,5 in `config.py`) la risposta
   è APPARTIENE. Alzando la soglia il sistema sbaglia meno sugli altri caratteri ma
   riconosce meno spesso quelli scelti: è un compromesso, mostrato nei grafici ROC.
5. **Valutazione.** I caratteri scelti sono solo il 10,6% del test set: un programma
   che risponde sempre "non appartiene" avrebbe già l'89,4% di accuratezza. Per
   questo oltre all'accuratezza misuriamo **sensibilità** (quanti dei caratteri scelti
   riconosce), **specificità**, **precisione**, **F1** e **AUC**.

## Struttura del progetto

| File | Cosa contiene |
|---|---|
| [`config.py`](config.py) | caratteri scelti e parametri: l'unico file da toccare per gli esperimenti |
| [`dati.py`](dati.py) | download di EMNIST, trasformazioni delle immagini, preparazione delle vostre foto |
| [`modello.py`](modello.py) | la rete (CNN) e il `Riconoscitore`, cioè il sistema finito |
| [`addestra.py`](addestra.py) | addestramento con validazione a ogni epoca |
| [`valuta.py`](valuta.py) | metriche e grafici sul test set, confronto tra strategie |
| [`predici.py`](predici.py) | il programma che risponde APPARTIENE / NON APPARTIENE |
| [`grafici.py`](grafici.py) | i grafici per la relazione (`python grafici.py` rifà quelli dell'addestramento) |
| [`esperimenti/`](esperimenti/) | esperimenti a parte, come quello sui neuroni spenti |
| [`esempi/`](esempi/) | immagini di prova |
| [`modelli/`](modelli/) | le reti addestrate (`completo.pt`, `binario.pt`) |
| [`risultati/`](risultati/) | metriche (`.md`) e grafici (`.png`) prodotti da `valuta.py` |
| [`COLLABORARE.md`](COLLABORARE.md) | come lavoriamo insieme su GitHub |

## Installazione

Serve Python 3.10 o più recente. Una volta sola, dalla cartella del progetto:

```bash
python3 -m venv .venv
source .venv/bin/activate          # su Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Ogni volta che aprite un nuovo terminale riattivate l'ambiente con
`source .venv/bin/activate`. Il dataset (circa 540 MB) si scarica da solo in
`data/` la prima volta che serve; se vi serve spazio potete cancellare
`data/EMNIST/raw/gzip.zip` dopo il primo avvio.

## Uso

```bash
python predici.py esempi/              # il sistema sulle immagini di prova
python predici.py --test 12            # 12 immagini a caso del test set, con ✓ / ✗
python predici.py foto.jpg --anteprima # una vostra foto; salva anche cosa "vede" la rete
python addestra.py                     # riaddestra la rete (strategia di config.py)
python addestra.py --strategia binario
python valuta.py --confronta           # metriche e grafici di entrambe le strategie
```

L'addestramento dura 15 epoche. Su un Mac con chip Apple un'epoca dura circa 20
secondi con la GPU (`mps`, usata in automatico) e circa 35 secondi con il solo
processore; su portatili meno recenti senza GPU può volerci qualche minuto per epoca.
Per una prova veloce: `python addestra.py --epoche 2`.

**Cambiare i caratteri scelti**: modificate `CARATTERI_SCELTI` in `config.py`. Con la
strategia *completo* basta rilanciare `valuta.py` o `predici.py`; con *binario* prima
`python addestra.py --strategia binario`. Nello split *balanced* alcune minuscole
(c i j k l m o p s u v w x y z) sono nella stessa classe della maiuscola, perché a
mano si scrivono quasi uguali: il programma ve lo segnala.

**Provare con la vostra scrittura**: un carattere per foto, penna scura su foglio
bianco, inquadratura stretta sul carattere. `predici.py` converte l'immagine nel
formato di EMNIST (ritaglio, centratura, tratto spesso come in EMNIST, 28×28 pixel);
con `--anteprima` vedete il risultato in `risultati/anteprima.png`. Le immagini
`esempi/font-*.png` sono generate con font calligrafici del Mac, non sono scrittura
vera: aggiungete le vostre.

## Idee per migliorare (da dividersi nel gruppo)

- **Soglia**: scegliere la soglia che massimizza F1 sulla validazione invece di 0,5.
- **Rete**: un terzo blocco convoluzionale, più filtri; confrontare sempre sulla validazione.
- **Aumento dei dati**: più forte o più debole; aggiungere spessori del tratto diversi.
- **Sbilanciamento**: con la LeakyReLU, pesare di più i caratteri scelti (`pos_weight`
  di `BCEWithLogitsLoss`) aiuta ancora la strategia *binario*? Come cambiano
  sensibilità e precisione?
- **Più epoche per la *binario***: la sua loss di validazione scendeva ancora alla
  quindicesima epoca.
- **Insieme aperto**: addestrare la rete solo sui 5 caratteri scelti e rifiutare gli
  altri con una soglia sulla confidenza. Quanto si perde senza esempi "negativi"?
  È un buon confronto da discutere nella relazione.
- **Demo**: una finestra in cui disegnare il carattere con il mouse e vedere la risposta.
