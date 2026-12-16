"""
I grafici del progetto, salvati come immagini PNG in risultati/.
Tutti usano lo stesso stile, così stanno bene insieme nella relazione.
"""
import matplotlib

matplotlib.use("Agg")  # salva su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np

import config

BLU = "#257de0"       # caratteri scelti / prima serie
ARANCIO = "#f47230"   # seconda serie
NEUTRO = "#a6a6a6"    # caratteri non scelti
VERDE = "#0aac23"     # risposta giusta (sempre con il simbolo ✓)
ROSSO = "#dc3c3d"     # risposta sbagliata (sempre con il simbolo ✗)
TESTO = "#191919"
TESTO_2 = "#666666"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": TESTO_2,
    "axes.titlecolor": TESTO,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8,
    "xtick.color": TESTO_2,
    "ytick.color": TESTO_2,
    "legend.frameon": False,
    "legend.labelcolor": TESTO_2,
    "font.size": 10,
    "lines.linewidth": 2,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _salva(figura, nome):
    config.CARTELLA_RISULTATI.mkdir(exist_ok=True)
    percorso = config.CARTELLA_RISULTATI / nome
    figura.savefig(percorso)
    plt.close(figura)
    return percorso


def _percentuale(asse, assey=True, decimali=0):
    """Etichette dell'asse in percentuale, con la virgola decimale."""
    formato = matplotlib.ticker.FuncFormatter(lambda valore, _: pct(valore, decimali))
    (asse.yaxis if assey else asse.xaxis).set_major_formatter(formato)


def curva_addestramento(storia, strategia):
    """Loss di training e validazione e accuratezza di validazione, epoca per epoca."""
    epoche = np.arange(1, len(storia["loss_train"]) + 1)
    figura, (a_loss, a_acc) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"wspace": 0.4})

    for chiave, nome, colore in (("loss_train", "training", BLU), ("loss_val", "validazione", ARANCIO)):
        a_loss.plot(epoche, storia[chiave], color=colore, marker="o", markersize=4)
        a_loss.annotate(nome, (epoche[-1], storia[chiave][-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=TESTO_2)
    a_loss.set_title("Loss per epoca")
    a_loss.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    for asse in (a_loss, a_acc):
        asse.set_xlabel("epoca")
        asse.set_xlim(0.5, epoche[-1] + 0.5)
        asse.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    a_acc.plot(epoche, storia["acc_val"], color=BLU, marker="o", markersize=4)
    migliore = int(np.argmin(storia["loss_val"]))
    a_acc.scatter(epoche[migliore], storia["acc_val"][migliore], s=80, color=BLU,
                  edgecolor="white", linewidth=2, zorder=3)
    a_acc.annotate(f"rete salvata\n{pct(storia['acc_val'][migliore], 2)}",
                   (epoche[migliore], storia["acc_val"][migliore]), xytext=(0, -30),
                   textcoords="offset points", ha="center", va="top", color=TESTO_2)
    a_acc.set_title("Risposte giuste in validazione (appartiene / non appartiene)")
    _percentuale(a_acc, decimali=1)

    figura.text(0.01, -0.06, "La loss di training è calcolata con dropout e aumento dei dati attivi, "
                "per questo può restare sopra quella di validazione.", color=TESTO_2, fontsize=8)
    return _salva(figura, f"{strategia}_addestramento.png")


def curva_roc(curve):
    """Curva ROC e compromesso tra i due tipi di errore al variare della soglia.

    curve: dizionario {strategia: dict(fpr, tpr, soglie, auc, punto)}, dove
    punto = (falsi positivi, veri positivi) con la soglia scelta in config.py.
    """
    figura, (a_roc, a_soglia) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Con un buon classificatore la curva ROC sta tutta schiacciata nell'angolo
    # in alto a sinistra: ingrandiamo quella zona.
    for colore, (strategia, c) in zip([BLU, ARANCIO], curve.items()):
        a_roc.plot(c["fpr"], c["tpr"], color=colore, label=f"{strategia} (AUC = {decimale(c['auc'], 4)})")
        a_roc.scatter(*c["punto"], s=60, color=colore, edgecolor="white", linewidth=2, zorder=3)
    a_roc.text(0.03, 0.04, f"● = soglia scelta ({decimale(config.SOGLIA, 2)})", transform=a_roc.transAxes,
               color=TESTO_2, fontsize=8)
    a_roc.set_xlim(0, 0.05)
    a_roc.set_ylim(0.8, 1.005)
    a_roc.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    a_roc.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
    a_roc.set_title("Curva ROC (ingrandita)", fontsize=11)
    a_roc.set_xlabel("falsi positivi: altri caratteri presi per scelti")
    a_roc.set_ylabel("veri positivi: caratteri scelti riconosciuti")
    a_roc.grid(True, axis="both")
    _percentuale(a_roc)
    _percentuale(a_roc, assey=False)
    a_roc.legend(loc="lower right")

    # La stessa informazione in funzione della soglia: alzandola il sistema dice
    # "appartiene" meno spesso -> meno falsi positivi ma più falsi negativi.
    strategia, c = next(iter(curve.items()))
    soglie = np.clip(c["soglie"], 0, 1)
    falsi_positivi, falsi_negativi = c["fpr"], 1 - c["tpr"]
    a_soglia.plot(soglie, falsi_negativi, color=BLU, label="falsi negativi: caratteri scelti non riconosciuti")
    a_soglia.plot(soglie, falsi_positivi, color=ARANCIO, label="falsi positivi: altri caratteri presi per scelti")
    a_soglia.legend(loc="upper center", fontsize=8)
    a_soglia.axvline(config.SOGLIA, color="#c2c2c2", linewidth=1)
    a_soglia.annotate(f"soglia scelta: {decimale(config.SOGLIA, 2)}", (config.SOGLIA, 0.78), xytext=(4, 0),
                      textcoords="offset points", va="top", color=TESTO_2, fontsize=8,
                      xycoords=("data", "axes fraction"))
    a_soglia.set_xlim(0, 1)
    a_soglia.set_ylim(0, 0.2)
    a_soglia.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    a_soglia.set_title(f"Errori al variare della soglia ({strategia})", fontsize=11)
    a_soglia.set_xlabel("soglia su P(appartiene)")
    a_soglia.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: decimale(v, 1)))
    _percentuale(a_soglia)
    return _salva(figura, "confronto_roc.png" if len(curve) > 1 else f"{strategia}_roc.png")


def risposte_per_carattere(quota_appartiene, classi, indici, presenti, strategia):
    """Per ogni carattere del test set, quante volte il sistema ha risposto "appartiene".

    presenti: quali classi hanno immagini nel test set (nello split "letters"
    la classe 0 è vuota e non va disegnata).
    """
    scelto = np.zeros(len(classi), dtype=bool)
    scelto[indici] = True
    quota_appartiene = np.asarray(quota_appartiene)[presenti]
    scelto = scelto[presenti]
    classi = list(np.asarray(classi)[presenti])
    posizioni = np.arange(len(classi))

    figura, asse = plt.subplots(figsize=(15, 4.2))
    figura.subplots_adjust(left=0.05, right=0.99)  # barre più larghe: c'è posto per le etichette
    asse.bar(posizioni, quota_appartiene, width=0.6, color=np.where(scelto, BLU, NEUTRO))

    # Etichette solo dove servono: tutti i caratteri scelti e i 6 altri presi
    # più spesso per scelti (saltando i vicini di una barra già etichettata).
    da_etichettare = set(np.flatnonzero(scelto))
    for x in np.argsort(-quota_appartiene):
        if len(da_etichettare) >= scelto.sum() + 6 or quota_appartiene[x] < 0.01:
            break
        if not scelto[x] and not {x - 1, x + 1} & (da_etichettare - set(np.flatnonzero(scelto))):
            da_etichettare.add(x)
    for x in sorted(da_etichettare):
        q = quota_appartiene[x]
        asse.annotate(pct(q, 0) if q >= 0.1 else pct(q, 1), (x, q), xytext=(0, 3),
                      textcoords="offset points", ha="center", fontsize=8, color=TESTO)

    asse.set_xticks(posizioni, classi)
    for etichetta, s in zip(asse.get_xticklabels(), scelto):
        if s:
            etichetta.set_color(TESTO)
            etichetta.set_fontweight("bold")
    asse.set_xlim(-0.8, len(classi) - 0.2)
    asse.set_ylim(0, 1.08)
    _percentuale(asse)
    asse.set_title('Quante volte il sistema risponde "appartiene", carattere per carattere (test set)', pad=26)
    asse.text(0, 1.035, "in blu i caratteri scelti: la barra dovrebbe arrivare al 100%;   "
              "in grigio gli altri: la barra dovrebbe restare a 0", transform=asse.transAxes,
              color=TESTO_2, fontsize=9)
    return _salva(figura, f"{strategia}_per_carattere.png")


def griglia_immagini(immagini, didascalie, giuste, titolo, nome_file, colonne=8):
    """Griglia di immagini con la risposta del sistema sotto ciascuna.

    giuste: lista di True/False (✓ giusta, ✗ sbagliata) oppure None se la
    risposta giusta non si conosce (immagini vostre).
    """
    colonne = min(colonne, len(immagini))
    righe = int(np.ceil(len(immagini) / colonne))
    figura, assi = plt.subplots(righe, colonne, figsize=(colonne * 1.7, righe * 1.9), squeeze=False)
    for k, asse in enumerate(assi.flat):
        asse.axis("off")
        if k >= len(immagini):
            continue
        asse.imshow(immagini[k], cmap="gray_r")  # tratto nero su foglio bianco
        if giuste is None:
            asse.set_title(didascalie[k], fontsize=8, loc="center", color=TESTO, fontweight="normal")
        else:
            asse.set_title(f"{'✓' if giuste[k] else '✗'} {didascalie[k]}", fontsize=8, loc="center",
                           color=VERDE if giuste[k] else ROSSO, fontweight="normal")
    figura.suptitle(titolo, x=0.01, ha="left", fontweight="bold", color=TESTO)
    figura.tight_layout()
    return _salva(figura, nome_file)


def pct(x, decimali=1):
    """Percentuale all'italiana: 0.9734 -> '97,3%'."""
    return f"{x:.{decimali}%}".replace(".", ",")


def decimale(x, cifre=2):
    """Numero decimale all'italiana: 0.9978 -> '0,9978'."""
    return f"{x:.{cifre}f}".replace(".", ",")


def intero(n):
    """Numero intero all'italiana: 18800 -> '18.800'."""
    return f"{int(n):,}".replace(",", ".")


if __name__ == "__main__":
    # Rifà i grafici dell'addestramento dai numeri salvati da addestra.py,
    # senza riaddestrare (utile se cambiate lo stile dei grafici).
    import json

    for file in sorted(config.CARTELLA_RISULTATI.glob("*_addestramento.json")):
        storia = json.loads(file.read_text(encoding="utf-8"))
        print(curva_addestramento(storia, file.stem.removesuffix("_addestramento")))
