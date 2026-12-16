"""
Il sistema in azione: per ogni immagine risponde APPARTIENE o NON APPARTIENE
ai caratteri scelti in config.py.

Esempi:
    python predici.py esempi/                 # tutte le immagini di una cartella
    python predici.py foto_A.jpg disegno.png  # immagini vostre (foto o disegni)
    python predici.py --test 12               # 12 immagini a caso del test set EMNIST
    python predici.py --strategia binario esempi/
    python predici.py esempi/ --anteprima     # salva anche cosa "vede" la rete

Per le vostre immagini: un solo carattere per immagine, penna scura su foglio
chiaro (o il contrario), inquadratura il più possibile stretta sul carattere.
"""
import argparse
from pathlib import Path

import torch

import config
import dati
import grafici
from grafici import decimale
from modello import Riconoscitore

ESTENSIONI = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def elenca_immagini(percorsi):
    """I file indicati; per le cartelle, tutte le immagini che contengono."""
    for percorso in map(Path, percorsi):
        if percorso.is_dir():
            yield from sorted(f for f in percorso.iterdir() if f.suffix.lower() in ESTENSIONI)
        else:
            yield percorso


def risposta_testuale(appartiene, carattere):
    if carattere is None:  # strategia "binario": la rete non sa quale carattere sia
        return "APPARTIENE" if appartiene else "NON APPARTIENE"
    if appartiene:
        return f"APPARTIENE      (riconosciuto: {carattere})"
    return f"NON APPARTIENE  (sembra: {carattere})"


def main():
    parser = argparse.ArgumentParser(description="Risponde APPARTIENE / NON APPARTIENE per ogni immagine")
    parser.add_argument("immagini", nargs="*", help="file o cartelle con immagini di caratteri scritti a mano")
    parser.add_argument("--test", type=int, metavar="N", help="usa N immagini a caso del test set EMNIST")
    parser.add_argument("--strategia", choices=["completo", "binario"], default=config.STRATEGIA)
    parser.add_argument("--anteprima", action="store_true",
                        help="salva in risultati/anteprima.png le immagini come le vede la rete")
    args = parser.parse_args()
    if not args.immagini and not args.test:
        parser.error("indica almeno un'immagine o una cartella, oppure --test N")

    sistema = Riconoscitore(args.strategia)
    print(f"Caratteri scelti: {' '.join(sistema.caratteri)}   "
          f"(strategia {args.strategia}, soglia {decimale(sistema.soglia, 2)})\n")

    giusta = None
    if args.test:
        test = dati.carica_test()
        scelte = torch.randperm(len(test))[:args.test].tolist()
        immagini = torch.stack([test[i][0] for i in scelte])
        veri = [test.classes[test.targets[i]] for i in scelte]
        nomi = [f"test n. {i} (vero: {v})" for i, v in zip(scelte, veri)]
    else:
        file = list(elenca_immagini(args.immagini))
        immagini, nomi = [], []
        for f in file:
            try:
                immagini.append(dati.prepara_immagine(f))
                nomi.append(f.name)
            except (OSError, ValueError) as errore:
                print(f"{f.name}: immagine saltata ({errore})")
        if not immagini:
            return
        immagini = torch.cat(immagini)

    probabilita, caratteri = sistema.analizza(immagini)
    risposte = probabilita > sistema.soglia
    if args.test:
        indici = set(sistema.indici)
        giusta = [bool(r) == (test.classes.index(v) in indici) for r, v in zip(risposte, veri)]

    larghezza = max(map(len, nomi))
    for k, nome in enumerate(nomi):
        esito = "" if giusta is None else ("  ✓" if giusta[k] else "  ✗ sbagliata")
        testo = risposta_testuale(bool(risposte[k]), caratteri[k] if caratteri else None)
        print(f"{nome:<{larghezza}}  ->  {testo:<40} P(appartiene) = {decimale(probabilita[k].item(), 2)}{esito}")

    if args.anteprima:
        visibili = (immagini[:, 0] * dati.DEV_STD + dati.MEDIA).clamp(0, 1).numpy()
        didascalie = [f"{nome[:18]}\n{'APPARTIENE' if r else 'NON APPARTIENE'}"
                      + (f" ({caratteri[k]})" if caratteri else "")
                      for k, (nome, r) in enumerate(zip(nomi, risposte))]
        percorso = grafici.griglia_immagini(visibili, didascalie, giusta,
                                            "Le immagini come le vede la rete (28x28 pixel)",
                                            "anteprima.png")
        print(f"\nAnteprima salvata in {percorso.relative_to(config.CARTELLA_PROGETTO)}")


if __name__ == "__main__":
    main()
