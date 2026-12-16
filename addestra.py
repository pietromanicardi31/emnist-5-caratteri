"""
Addestra la rete e la salva in modelli/<strategia>.pt

Esempi:
    python addestra.py                       # strategia ed epoche di config.py
    python addestra.py --strategia binario
    python addestra.py --epoche 2            # prova veloce
"""
import argparse
import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

import config
import dati
import grafici
from modello import ReteCaratteri, probabilita_appartenenza, salva_modello, scegli_dispositivo


def esegui_epoca(rete, loader, perdita, strategia, indici, dispositivo, ottimizzatore=None):
    """Un passaggio su tutte le immagini del loader.

    Con l'ottimizzatore la rete si addestra; senza, viene solo valutata.
    Restituisce (loss media, quota di risposte appartiene/non appartiene giuste).
    """
    addestramento = ottimizzatore is not None
    rete.train(addestramento)  # attiva/disattiva dropout e batch norm in modalità training
    indici = torch.tensor(indici)
    somma_loss, giuste, totale = 0.0, 0, 0
    with torch.set_grad_enabled(addestramento):
        for immagini, etichette in loader:
            appartiene = torch.isin(etichette, indici)  # vero se è uno dei caratteri scelti
            # "completo": l'obiettivo è il carattere; "binario": appartiene sì/no (1/0)
            obiettivo = etichette if strategia == "completo" else appartiene.float().unsqueeze(1)

            punteggi = rete(immagini.to(dispositivo))
            loss = perdita(punteggi, obiettivo.to(dispositivo))
            if addestramento:
                ottimizzatore.zero_grad()
                loss.backward()
                ottimizzatore.step()

            probabilita = probabilita_appartenenza(punteggi.detach(), strategia, indici).cpu()
            giuste += ((probabilita > config.SOGLIA) == appartiene).sum().item()
            somma_loss += loss.item() * len(etichette)
            totale += len(etichette)
    return somma_loss / totale, giuste / totale


def main():
    parser = argparse.ArgumentParser(description="Addestra la rete sui caratteri EMNIST")
    parser.add_argument("--strategia", choices=["completo", "binario"], default=config.STRATEGIA)
    parser.add_argument("--epoche", type=int, default=config.EPOCHE)
    args = parser.parse_args()

    torch.manual_seed(config.SEME)
    dispositivo = scegli_dispositivo()
    training, validazione, _, classi = dati.carica_dataset()
    indici = dati.indici_scelti(config.CARATTERI_SCELTI, classi)
    quota_positivi = torch.isin(dati.etichette(training), torch.tensor(indici)).float().mean().item()

    print(f"Caratteri scelti: {' '.join(config.CARATTERI_SCELTI)}")
    print(f"Strategia: {args.strategia}   dispositivo: {dispositivo}")
    print(f"Immagini: {len(training):,} di training, {len(validazione):,} di validazione "
          f"({quota_positivi:.1%} sono dei caratteri scelti)\n")

    loader_training = DataLoader(training, batch_size=config.DIMENSIONE_BATCH, shuffle=True)
    loader_validazione = DataLoader(validazione, batch_size=512)

    n_uscite = len(classi) if args.strategia == "completo" else 1
    rete = ReteCaratteri(n_uscite).to(dispositivo)
    perdita = nn.CrossEntropyLoss() if args.strategia == "completo" else nn.BCEWithLogitsLoss()
    ottimizzatore = torch.optim.Adam(rete.parameters(), lr=config.LEARNING_RATE)
    # Il learning rate parte da LEARNING_RATE e scende gradualmente fino a quasi 0
    # (andamento a coseno): passi grandi all'inizio, piccoli ritocchi alla fine.
    pianificatore = torch.optim.lr_scheduler.CosineAnnealingLR(ottimizzatore, T_max=args.epoche)

    storia = {"loss_train": [], "loss_val": [], "acc_val": []}
    migliore = float("inf")
    for epoca in range(1, args.epoche + 1):
        inizio = time.time()
        loss_train, _ = esegui_epoca(rete, loader_training, perdita, args.strategia, indici,
                                     dispositivo, ottimizzatore)
        loss_val, acc_val = esegui_epoca(rete, loader_validazione, perdita, args.strategia, indici,
                                         dispositivo)
        pianificatore.step()
        storia["loss_train"].append(loss_train)
        storia["loss_val"].append(loss_val)
        storia["acc_val"].append(acc_val)

        # Teniamo la rete dell'epoca con la loss di validazione più bassa
        nota = ""
        if loss_val < migliore:
            migliore = loss_val
            salva_modello(rete, args.strategia, classi, config.CARATTERI_SCELTI)
            nota = "  <- salvata"
        print(f"Epoca {epoca:2d}/{args.epoche}  loss training {loss_train:.4f}  "
              f"loss validazione {loss_val:.4f}  risposte giuste {acc_val:.2%}  "
              f"({time.time() - inizio:.0f}s){nota}")

    # I numeri dell'addestramento restano salvati: servono per la relazione e per
    # rifare il grafico senza riaddestrare (python grafici.py)
    config.CARTELLA_RISULTATI.mkdir(exist_ok=True)
    (config.CARTELLA_RISULTATI / f"{args.strategia}_addestramento.json").write_text(
        json.dumps(storia, indent=2), encoding="utf-8")
    grafico = grafici.curva_addestramento(storia, args.strategia)
    print(f"\nRete salvata in modelli/{args.strategia}.pt, grafico in {grafico.relative_to(config.CARTELLA_PROGETTO)}")
    print(f"Ora valutala sul test set: python valuta.py --strategia {args.strategia}")


if __name__ == "__main__":
    main()
