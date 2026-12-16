"""
Valuta il sistema sul test set EMNIST: 18.800 immagini che la rete non ha mai
visto durante l'addestramento.

Stampa le metriche, le salva in risultati/<strategia>_metriche.md e crea i
grafici in risultati/.

Esempi:
    python valuta.py                        # strategia di config.py
    python valuta.py --strategia binario
    python valuta.py --confronta            # confronta le strategie già addestrate
"""
import argparse

import numpy as np
import torch
from sklearn import metrics
from torch.utils.data import DataLoader

import config
import dati
import grafici
from grafici import decimale, intero, pct
from modello import Riconoscitore, percorso_modello, scegli_dispositivo


def risposte_sul_test(riconoscitore, test):
    """Per ogni immagine del test set: P(appartiene), carattere riconosciuto e
    (solo "completo") carattere più probabile tra tutti i 47."""
    probabilita, riconosciuti, classificati = [], [], []
    for immagini, _ in DataLoader(test, batch_size=1000):
        p, r = riconoscitore.analizza(immagini)
        probabilita.append(p)
        if r is not None:
            riconosciuti += r
            classificati += riconoscitore.classifica(immagini)
    return torch.cat(probabilita).numpy(), riconosciuti or None, classificati or None


def calcola_metriche(vero, probabilita, soglia):
    """Le misure di qualità di un classificatore sì/no."""
    risposta = probabilita > soglia
    vn, fp, fn, vp = metrics.confusion_matrix(vero, risposta, labels=[False, True]).ravel()
    sensibilita = vp / (vp + fn)
    specificita = vn / (vn + fp)
    precisione = vp / (vp + fp) if vp + fp else 0.0
    return {
        "vp": vp, "fp": fp, "fn": fn, "vn": vn,
        "accuratezza": (vp + vn) / len(vero),
        "accuratezza_bilanciata": (sensibilita + specificita) / 2,
        "sensibilita": sensibilita,
        "specificita": specificita,
        "precisione": precisione,
        "f1": 2 * precisione * sensibilita / (precisione + sensibilita) if precisione + sensibilita else 0.0,
        "auc": metrics.roc_auc_score(vero, probabilita),
    }


def rapporto(strategia, m, vero, quota, presenti, classi, indici, accuratezza_47):
    """Il riassunto della valutazione, in Markdown (si legge bene anche nel terminale)."""
    n, n_pos = len(vero), int(vero.sum())
    righe = [
        f'# Valutazione sul test set: strategia "{strategia}"',
        "",
        f"Caratteri scelti: **{' '.join(config.CARATTERI_SCELTI)}** · soglia {decimale(config.SOGLIA, 2)} · "
        f"{intero(n)} immagini di test, {intero(n_pos)} dei caratteri scelti e {intero(n - n_pos)} di altri",
        "",
        "| | il sistema dice APPARTIENE | il sistema dice NON APPARTIENE |",
        "|---|---:|---:|",
        f"| **è uno dei caratteri scelti** | {intero(m['vp'])} (veri positivi) | {intero(m['fn'])} (falsi negativi) |",
        f"| **è un altro carattere** | {intero(m['fp'])} (falsi positivi) | {intero(m['vn'])} (veri negativi) |",
        "",
        "| Misura | Valore | Cosa vuol dire |",
        "|---|---:|---|",
        f"| Accuratezza | {pct(m['accuratezza'], 2)} | risposte giuste sul totale |",
        f"| Sensibilità (recall) | {pct(m['sensibilita'], 2)} | dei caratteri scelti, quanti ne riconosce |",
        f"| Specificità | {pct(m['specificita'], 2)} | degli altri caratteri, quanti ne scarta |",
        f"| Precisione | {pct(m['precisione'], 2)} | quando dice \"appartiene\", quante volte ha ragione |",
        f"| F1 | {pct(m['f1'], 2)} | media armonica di precisione e sensibilità |",
        f"| Accuratezza bilanciata | {pct(m['accuratezza_bilanciata'], 2)} | media di sensibilità e specificità |",
        f"| AUC | {decimale(m['auc'], 4)} | area sotto la curva ROC: 1 = perfetto, 0,5 = a caso |",
        "",
        f"Attenzione: rispondere sempre \"non appartiene\" darebbe già un'accuratezza pari a "
        f"{pct((n - n_pos) / n, 2)}, perché i caratteri scelti sono pochi. Per questo contano "
        "soprattutto sensibilità, precisione e F1.",
    ]
    if accuratezza_47 is not None:
        righe += ["", f"Riconoscimento del carattere esatto tra tutti i {len(classi)}: "
                      f"{pct(accuratezza_47, 2)} (il compito \"appartiene sì/no\" è più facile, "
                      "perché uno scambio tra due caratteri scelti, o tra due non scelti, "
                      "non cambia la risposta)."]

    scelti = [(classi[i], quota[i]) for i in indici]
    altri = sorted(((classi[c], quota[c]) for c in np.flatnonzero(presenti)
                    if c not in indici and quota[c] > 0), key=lambda coppia: -coppia[1])
    righe += ["", "## Caratteri scelti: quante volte il sistema risponde \"appartiene\"", "",
              "| Carattere | Risposte \"appartiene\" |", "|---|---:|"]
    righe += [f"| {c} | {pct(q)} |" for c, q in scelti]
    righe += ["", "## Altri caratteri scambiati più spesso per uno di quelli scelti", "",
              "| Carattere | Risposte \"appartiene\" (sbagliate) |", "|---|---:|"]
    righe += [f"| {c} | {pct(q)} |" for c, q in altri[:8]] or ["| nessuno | |"]
    return "\n".join(righe) + "\n"


def immagine_dritta(test, i):
    """Immagine i del test set, dritta e con valori tra 0 e 255, per i grafici."""
    return test.data[i].T.numpy()


def grafici_esempi(strategia, test, etichette, classi, vero, probabilita, riconosciuti):
    """Due griglie: risposte su immagini a caso e una selezione di errori."""
    generatore = np.random.default_rng(config.SEME)
    risposta = probabilita > config.SOGLIA

    def didascalia(i):
        testo = "APPARTIENE" if risposta[i] else "NON APPARTIENE"
        if riconosciuti:
            testo += f" ({riconosciuti[i]})"
        return f"{testo}\nvero: {classi[etichette[i]]}  P={decimale(probabilita[i], 2)}"

    # 8 immagini dei caratteri scelti e 16 di altri caratteri, a caso
    a_caso = np.concatenate([generatore.choice(np.flatnonzero(vero), 8, replace=False),
                             generatore.choice(np.flatnonzero(~vero), 16, replace=False)])
    a_caso = generatore.permutation(a_caso)
    errori = np.flatnonzero(risposta != vero)
    errori = generatore.choice(errori, min(16, len(errori)), replace=False) if len(errori) else errori

    percorsi = []
    for indici_immagini, titolo, nome in (
            (a_caso, f'Risposte del sistema su immagini a caso del test set ("{strategia}")',
             f"{strategia}_esempi.png"),
            (errori, f'Alcuni errori del sistema ("{strategia}")', f"{strategia}_errori.png")):
        if len(indici_immagini):
            percorsi.append(grafici.griglia_immagini(
                [immagine_dritta(test, i) for i in indici_immagini],
                [didascalia(i) for i in indici_immagini],
                [risposta[i] == vero[i] for i in indici_immagini], titolo, nome))
    return percorsi


def main():
    parser = argparse.ArgumentParser(description="Valuta il sistema sul test set EMNIST")
    parser.add_argument("--strategia", choices=["completo", "binario"], default=config.STRATEGIA)
    parser.add_argument("--confronta", action="store_true",
                        help="valuta tutte le strategie già addestrate e le confronta")
    args = parser.parse_args()

    test = dati.carica_test()
    classi = test.classes
    etichette = dati.etichette(test).numpy()
    indici = dati.indici_scelti(config.CARATTERI_SCELTI, classi)
    vero = np.isin(etichette, indici)                 # la risposta giusta per ogni immagine
    presenti = np.bincount(etichette, minlength=len(classi)) > 0

    if args.confronta:
        strategie = [s for s in ("completo", "binario") if percorso_modello(s).exists()]
    else:
        strategie = [args.strategia]

    curve, tabella = {}, {}
    for strategia in strategie:
        riconoscitore = Riconoscitore(strategia, dispositivo=scegli_dispositivo())
        probabilita, riconosciuti, classificati = risposte_sul_test(riconoscitore, test)
        risposta = probabilita > config.SOGLIA
        m = calcola_metriche(vero, probabilita, config.SOGLIA)
        tabella[strategia] = m

        # quota di risposte "appartiene" per ogni carattere
        quota = (np.bincount(etichette, weights=risposta, minlength=len(classi))
                 / np.maximum(np.bincount(etichette, minlength=len(classi)), 1))
        accuratezza_47 = None
        if classificati:
            accuratezza_47 = np.mean([c == classi[e] for c, e in zip(classificati, etichette)])

        testo = rapporto(strategia, m, vero, quota, presenti, classi, indici, accuratezza_47)
        config.CARTELLA_RISULTATI.mkdir(exist_ok=True)
        (config.CARTELLA_RISULTATI / f"{strategia}_metriche.md").write_text(testo, encoding="utf-8")
        print(testo)

        fpr, tpr, soglie = metrics.roc_curve(vero, probabilita)
        curve[strategia] = {"fpr": fpr, "tpr": tpr, "soglie": soglie, "auc": m["auc"],
                            "punto": (1 - m["specificita"], m["sensibilita"])}
        grafici.curva_roc({strategia: curve[strategia]})
        grafici.risposte_per_carattere(quota, classi, indici, presenti, strategia)
        grafici_esempi(strategia, test, etichette, classi, vero, probabilita, riconosciuti)

    if len(curve) > 1:
        grafici.curva_roc(curve)
        righe = ["# Confronto tra le strategie", "",
                 "| Strategia | Accuratezza | Sensibilità | Specificità | Precisione | F1 | AUC |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for strategia, m in tabella.items():
            righe.append(f"| {strategia} | {pct(m['accuratezza'], 2)} | {pct(m['sensibilita'], 2)} | "
                         f"{pct(m['specificita'], 2)} | {pct(m['precisione'], 2)} | {pct(m['f1'], 2)} | "
                         f"{decimale(m['auc'], 4)} |")
        testo = "\n".join(righe) + "\n"
        (config.CARTELLA_RISULTATI / "confronto.md").write_text(testo, encoding="utf-8")
        print(testo)

    print(f"Metriche e grafici salvati in {config.CARTELLA_RISULTATI.relative_to(config.CARTELLA_PROGETTO)}/")


if __name__ == "__main__":
    main()
