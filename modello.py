"""
La rete neurale e il "sistema" che la usa per rispondere
APPARTIENE / NON APPARTIENE.
"""
import torch
from torch import nn

import config
from dati import indici_scelti


def scegli_dispositivo():
    """GPU se disponibile (mps sui Mac con chip Apple, cuda con schede NVIDIA), altrimenti CPU."""
    return torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


class ReteCaratteri(nn.Module):
    """Rete convoluzionale (CNN) per immagini 28x28 in scala di grigi.

    Due blocchi convoluzione -> ReLU -> max pooling riconoscono tratti, curve
    e incroci; due strati lineari combinano queste informazioni e danno i
    punteggi finali.

    n_uscite = 47 per la strategia "completo" (un punteggio per carattere)
    n_uscite = 1  per la strategia "binario" (un solo punteggio: appartiene?)
    """

    def __init__(self, n_uscite):
        super().__init__()
        self.estrai_caratteristiche = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 32 filtri 3x3   -> 32 x 28 x 28
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # dimezza         -> 32 x 14 x 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 64 filtri 3x3   -> 64 x 14 x 14
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # dimezza         -> 64 x 7 x 7
        )
        self.classifica = nn.Sequential(
            nn.Flatten(),                                 # -> vettore di 64*7*7 = 3136 valori
            nn.Dropout(0.3),                              # spegne a caso il 30% dei valori: riduce l'overfitting
            nn.Linear(64 * 7 * 7, 128),
            # LeakyReLU invece di ReLU: anche un neurone "spento" lascia passare un
            # po' di gradiente. Con ReLU la strategia "binario" finiva con tutti i
            # neuroni spenti sui caratteri scelti (vedi il README).
            nn.LeakyReLU(0.01),
            nn.Dropout(0.3),
            nn.Linear(128, n_uscite),
        )

    def forward(self, x):
        return self.classifica(self.estrai_caratteristiche(x))


def probabilita_appartenenza(punteggi, strategia, indici):
    """Dall'uscita della rete alla probabilità che il carattere sia uno di quelli scelti."""
    if strategia == "binario":
        return torch.sigmoid(punteggi).squeeze(1)
    # "completo": softmax dà una probabilità per ognuno dei 47 caratteri;
    # P(appartiene) = P(1° carattere scelto) + ... + P(5° carattere scelto)
    return torch.softmax(punteggi, dim=1)[:, indici].sum(dim=1)


def percorso_modello(strategia):
    return config.CARTELLA_MODELLI / f"{strategia}.pt"


def salva_modello(rete, strategia, classi, caratteri):
    config.CARTELLA_MODELLI.mkdir(exist_ok=True)
    torch.save({
        "pesi": rete.state_dict(),
        "strategia": strategia,
        "classi": list(classi),
        "caratteri": list(caratteri),  # caratteri scelti al momento dell'addestramento
    }, percorso_modello(strategia))


class Riconoscitore:
    """Il sistema finito: carica la rete addestrata e dice se un'immagine
    contiene uno dei caratteri scelti."""

    def __init__(self, strategia=config.STRATEGIA, caratteri=config.CARATTERI_SCELTI,
                 soglia=config.SOGLIA, dispositivo="cpu"):
        percorso = percorso_modello(strategia)
        if not percorso.exists():
            raise FileNotFoundError(f"Manca {percorso}: prima addestra la rete con "
                                    f"'python addestra.py --strategia {strategia}'")
        salvato = torch.load(percorso, map_location=dispositivo, weights_only=True)
        if strategia == "binario" and sorted(salvato["caratteri"]) != sorted(caratteri):
            raise ValueError(f"La rete binaria è stata addestrata sui caratteri {salvato['caratteri']}, "
                             f"ma in config.py ci sono {list(caratteri)}: riaddestrala con "
                             "'python addestra.py --strategia binario'")
        self.strategia = strategia
        self.classi = salvato["classi"]
        self.caratteri = list(caratteri)
        self.indici = indici_scelti(caratteri, self.classi)
        self.soglia = soglia
        self.dispositivo = dispositivo
        n_uscite = len(self.classi) if strategia == "completo" else 1
        self.rete = ReteCaratteri(n_uscite).to(dispositivo)
        self.rete.load_state_dict(salvato["pesi"])
        self.rete.eval()

    @torch.no_grad()
    def analizza(self, immagini):
        """immagini: tensore N x 1 x 28 x 28 già normalizzato.

        Restituisce (probabilità di appartenere, carattere riconosciuto).
        Il carattere è il più probabile tra quelli coerenti con la risposta:
        tra i caratteri scelti se la risposta è "appartiene", tra gli altri se
        è "non appartiene". La strategia "binario" non sa quale carattere sia
        e restituisce None.
        """
        punteggi = self.rete(immagini.to(self.dispositivo))
        probabilita = probabilita_appartenenza(punteggi, self.strategia, self.indici).cpu()
        if self.strategia == "binario":
            return probabilita, None
        prob_classi = torch.softmax(punteggi, dim=1).cpu()
        scelto = torch.zeros(len(self.classi), dtype=torch.bool)
        scelto[self.indici] = True
        risposta = probabilita > self.soglia
        compatibili = torch.where(risposta[:, None], scelto, ~scelto)
        migliori = prob_classi.masked_fill(~compatibili, -1).argmax(dim=1)
        return probabilita, [self.classi[i] for i in migliori.tolist()]

    def appartiene(self, immagini):
        """La risposta del sistema: True/False per ogni immagine."""
        probabilita, _ = self.analizza(immagini)
        return probabilita > self.soglia

    @torch.no_grad()
    def classifica(self, immagini):
        """Solo per "completo": il carattere più probabile tra tutti i 47."""
        punteggi = self.rete(immagini.to(self.dispositivo))
        return [self.classi[i] for i in punteggi.argmax(dim=1).tolist()]
