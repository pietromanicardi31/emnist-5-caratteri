"""
Il dataset EMNIST: download, trasformazioni delle immagini, divisione in
training / validazione / test e corrispondenza tra etichette e caratteri.

EMNIST (Extended MNIST) contiene caratteri scritti a mano in immagini 28x28
in scala di grigi, tratto bianco su sfondo nero. Lo split "balanced" ha 47
classi con lo stesso numero di immagini ciascuna: 2.400 di training e 400
di test per carattere.
"""
import gzip
import shutil
import zipfile

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_url

import config

URL_EMNIST = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
MD5_EMNIST = "58c8d27c78d21e728a6bc7b3cc06412e"

# Media e deviazione standard dei pixel del training di EMNIST balanced
# (immagini con valori tra 0 e 1), usate per normalizzare l'input della rete.
MEDIA = 0.1751
DEV_STD = 0.3332


def scarica_emnist(split=config.SPLIT):
    """Scarica EMNIST (circa 540 MB, una volta sola) ed estrae solo lo split che serve.

    torchvision.datasets.EMNIST(download=True) estrarrebbe tutti e sei gli
    split, circa 1,8 GB su disco: qui teniamo solo i quattro file dello split
    scelto (immagini ed etichette di training e di test, circa 100 MB).
    """
    cartella_raw = config.CARTELLA_DATI / "EMNIST" / "raw"
    file_split = [
        cartella_raw / f"emnist-{split}-{parte}-{tipo}-ubyte"
        for parte in ("train", "test")
        for tipo in ("images-idx3", "labels-idx1")
    ]
    if all(f.exists() for f in file_split):
        return

    cartella_raw.mkdir(parents=True, exist_ok=True)
    download_url(URL_EMNIST, root=cartella_raw, filename="gzip.zip", md5=MD5_EMNIST)
    with zipfile.ZipFile(cartella_raw / "gzip.zip") as archivio:
        for f in file_split:
            parziale = f.with_suffix(".parziale")
            with archivio.open(f"gzip/{f.name}.gz") as compresso, \
                    gzip.open(compresso) as contenuto, open(parziale, "wb") as destinazione:
                shutil.copyfileobj(contenuto, destinazione)
            parziale.rename(f)  # rinomina solo a file completo
    print(f"EMNIST '{split}' pronto in {cartella_raw}")


def raddrizza(immagine):
    """Le immagini EMNIST sono salvate trasposte (ruotate e specchiate):
    scambiare righe e colonne le rimette dritte."""
    return immagine.transpose(1, 2)


def trasformazione(aumenta=False):
    """Da immagine PIL a tensore 1x28x28 normalizzato, pronto per la rete."""
    passi = [transforms.ToTensor(), raddrizza]  # valori dei pixel tra 0 e 1
    if aumenta:
        # Piccole deformazioni casuali, diverse a ogni epoca: la rete impara a
        # non dipendere dalla posizione esatta, dall'inclinazione e dalla grandezza.
        passi.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    passi.append(transforms.Normalize((MEDIA,), (DEV_STD,)))
    return transforms.Compose(passi)


def carica_dataset(split=config.SPLIT, aumenta=config.AUMENTA_DATI):
    """Restituisce (training, validazione, test, classi).

    - training:    90% del training EMNIST, con l'eventuale aumento dei dati
    - validazione: l'altro 10%, per scegliere l'epoca migliore
    - test:        il test set ufficiale, da usare solo per la valutazione finale
    - classi:      lista dei caratteri, classi[etichetta] = carattere
    """
    scarica_emnist(split)
    radice = config.CARTELLA_DATI
    train_aumentato = datasets.EMNIST(radice, split=split, train=True, transform=trasformazione(aumenta))
    train_semplice = datasets.EMNIST(radice, split=split, train=True, transform=trasformazione())
    test = datasets.EMNIST(radice, split=split, train=False, transform=trasformazione())

    # La divisione training/validazione è casuale ma con seme fisso:
    # tutti i membri del gruppo ottengono la stessa.
    generatore = torch.Generator().manual_seed(config.SEME)
    ordine = torch.randperm(len(train_semplice), generator=generatore).tolist()
    n_val = int(len(ordine) * config.QUOTA_VALIDAZIONE)
    validazione = Subset(train_semplice, ordine[:n_val])   # senza aumento dei dati
    training = Subset(train_aumentato, ordine[n_val:])
    return training, validazione, test, test.classes


def carica_test(split=config.SPLIT):
    """Solo il test set ufficiale (per valutare la rete senza caricare il training)."""
    scarica_emnist(split)
    return datasets.EMNIST(config.CARTELLA_DATI, split=split, train=False, transform=trasformazione())


def etichette(dataset):
    """Etichette di un dataset (anche di un Subset) senza caricare le immagini."""
    if isinstance(dataset, Subset):
        return dataset.dataset.targets[dataset.indices]
    return dataset.targets


def _spessore_tratto(tratto):
    """Spessore medio del tratto in pixel: area / (perimetro / 2).
    (Un tratto lungo L e spesso s ha area s*L e perimetro circa 2*L.)"""
    area = tratto.sum()
    interno = (tratto[1:-1, 1:-1] & tratto[:-2, 1:-1] & tratto[2:, 1:-1]
               & tratto[1:-1, :-2] & tratto[1:-1, 2:])
    return 2 * area / max(area - interno.sum(), 1)


def prepara_immagine(immagine):
    """Porta la foto o il disegno di un carattere nel formato di EMNIST.

    Ripete i passi usati per costruire EMNIST: scala di grigi, tratto chiaro
    su sfondo scuro, ritaglio attorno al tratto, centratura in un quadrato,
    tratto spesso come in EMNIST, riduzione a 24x24 più un bordo di 2 pixel.

    immagine: percorso di un file (png, jpg, ...) oppure immagine PIL.
    Restituisce un tensore 1 x 1 x 28 x 28 normalizzato, pronto per la rete.
    """
    if not isinstance(immagine, Image.Image):
        immagine = Image.open(immagine)
    immagine = ImageOps.exif_transpose(immagine)  # foto dal telefono: orientamento giusto
    if immagine.mode in ("RGBA", "LA", "P"):        # parti trasparenti -> bianco
        immagine = Image.alpha_composite(Image.new("RGBA", immagine.size, "white"),
                                         immagine.convert("RGBA"))
    grigi = np.asarray(immagine.convert("L"), dtype=np.float32) / 255
    if np.median(grigi) > 0.5:                      # foglio chiaro e tratto scuro: invertiamo
        grigi = 1 - grigi
    sfondo = np.median(grigi)
    grigi = np.clip((grigi - sfondo) / max(grigi.max() - sfondo, 1e-6), 0, 1)  # sfondo 0, tratto 1
    tratto = grigi > 0.5
    if not tratto.any():
        raise ValueError("Nell'immagine non si vede nessun tratto")

    # ritaglio attorno al tratto, centrato in un quadrato
    righe = np.flatnonzero(tratto.any(axis=1))
    colonne = np.flatnonzero(tratto.any(axis=0))
    ritaglio = grigi[righe[0]:righe[-1] + 1, colonne[0]:colonne[-1] + 1]
    alto, largo = ritaglio.shape
    lato = max(alto, largo)
    quadrato = np.zeros((lato, lato), dtype=np.float32)
    su, sinistra = (lato - alto) // 2, (lato - largo) // 2
    quadrato[su:su + alto, sinistra:sinistra + largo] = ritaglio

    # A 96x96 pixel (4 volte 24) il tratto di EMNIST è spesso circa 13 pixel:
    # se il vostro è più sottile (penna fine, foto grande) lo ingrossiamo.
    lavoro = np.asarray(Image.fromarray(np.uint8(quadrato * 255)).resize((96, 96), Image.LANCZOS),
                        dtype=np.float32)
    lavoro = Image.fromarray(np.uint8(255 * lavoro / max(lavoro.max(), 1)))
    spessore = _spessore_tratto(np.asarray(lavoro) > 127)
    if spessore < 11:
        lavoro = lavoro.filter(ImageFilter.MaxFilter(int(round(13 - spessore)) | 1))

    finale = Image.new("L", (28, 28))
    finale.paste(lavoro.resize((24, 24), Image.BICUBIC), (2, 2))
    tensore = transforms.ToTensor()(finale)
    tensore = tensore / tensore.max().clamp(min=1e-6)  # tratto pieno = 1, come in EMNIST
    return transforms.Normalize((MEDIA,), (DEV_STD,))(tensore).unsqueeze(0)


def indici_scelti(caratteri, classi):
    """Converte i caratteri scelti (es. ["A", "7"]) nelle etichette numeriche di EMNIST."""
    indici = []
    for carattere in caratteri:
        trovato = next((c for c in (carattere, carattere.upper(), carattere.lower()) if c in classi), None)
        if trovato is None:
            disponibili = " ".join(c for c in classi if c != "N/A")
            raise ValueError(f"Il carattere '{carattere}' non esiste in questo split di EMNIST. "
                             f"Caratteri disponibili: {disponibili}")
        if trovato != carattere:
            print(f"Nota: in questo split di EMNIST '{carattere}' è nella stessa classe di '{trovato}'.")
        indici.append(classi.index(trovato))
    if len(set(indici)) < len(indici):
        raise ValueError(f"Tra i caratteri scelti {caratteri} ce ne sono di ripetuti "
                         "o che EMNIST mette nella stessa classe.")
    return indici
