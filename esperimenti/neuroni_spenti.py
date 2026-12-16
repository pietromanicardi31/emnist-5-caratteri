"""
Esperimento: perché la rete "binario" con ReLU non superava P(appartiene) = 0,88?

Addestra per poche epoche la rete binaria in tre varianti e, sulla
validazione, misura accuratezza, AUC, la probabilità più alta data a un
carattere scelto e quanti caratteri scelti ricevono esattamente quella
probabilità (segno che i neuroni dell'ultimo strato nascosto sono tutti spenti
e la risposta dipende solo dal bias dell'ultimo strato).

    relu       ReLU nell'ultimo strato nascosto (la prima versione della rete)
    leaky      LeakyReLU al posto di ReLU (la versione adottata in modello.py)
    posweight  ReLU, ma con i caratteri scelti pesati di più nella loss

Uso, dalla cartella del progetto (non salva modelli):
    python esperimenti/neuroni_spenti.py relu
    python esperimenti/neuroni_spenti.py leaky --epoche 6
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # moduli del progetto

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

import config
import dati
from addestra import esegui_epoca
from modello import ReteCaratteri, scegli_dispositivo


def main():
    parser = argparse.ArgumentParser(description="Neuroni spenti nella rete binaria: tre varianti a confronto")
    parser.add_argument("variante", choices=["relu", "leaky", "posweight"])
    parser.add_argument("--epoche", type=int, default=6)
    args = parser.parse_args()
    variante, epoche = args.variante, args.epoche
    torch.manual_seed(config.SEME)
    dispositivo = scegli_dispositivo()
    training, validazione, _, classi = dati.carica_dataset()
    indici = dati.indici_scelti(config.CARATTERI_SCELTI, classi)

    rete = ReteCaratteri(1)
    perdita = nn.BCEWithLogitsLoss()
    if variante in ("relu", "posweight"):
        rete.classifica[3] = nn.ReLU()  # torna alla ReLU originale
    if variante == "posweight":
        quota = torch.isin(dati.etichette(training), torch.tensor(indici)).float().mean()
        perdita = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - quota) / quota], device=dispositivo))
    rete = rete.to(dispositivo)

    ottimizzatore = torch.optim.Adam(rete.parameters(), lr=config.LEARNING_RATE)
    pianificatore = torch.optim.lr_scheduler.CosineAnnealingLR(ottimizzatore, T_max=epoche)
    loader_training = DataLoader(training, batch_size=config.DIMENSIONE_BATCH, shuffle=True)
    loader_validazione = DataLoader(validazione, batch_size=512)
    scelto = np.isin(dati.etichette(validazione).numpy(), indici)

    for epoca in range(1, epoche + 1):
        esegui_epoca(rete, loader_training, perdita, "binario", indici, dispositivo, ottimizzatore)
        _, accuratezza = esegui_epoca(rete, loader_validazione, perdita, "binario", indici, dispositivo)
        pianificatore.step()

        rete.eval()
        with torch.no_grad():
            punteggi = torch.cat([rete(x.to(dispositivo)).cpu() for x, _ in loader_validazione]).squeeze(1).numpy()
        massimo = punteggi[scelto].max()
        uguali_al_massimo = np.isclose(punteggi[scelto], massimo, atol=1e-3).mean()
        print(f"[{variante}] epoca {epoca}: risposte giuste {accuratezza:.2%}   "
              f"AUC {roc_auc_score(scelto, punteggi):.4f}   "
              f"P massima a un carattere scelto {1 / (1 + np.exp(-massimo)):.2f}   "
              f"caratteri scelti con esattamente quella P {uguali_al_massimo:.1%}", flush=True)


if __name__ == "__main__":
    main()
