"""
Configurazione del progetto.

È l'unico file da toccare per cambiare i caratteri scelti o i parametri
dell'addestramento: tutti gli altri script leggono i valori da qui.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# I caratteri scelti dal gruppo
# ---------------------------------------------------------------------------
# Lo split "balanced" di EMNIST ha 47 classi:
#   cifre       0 1 2 3 4 5 6 7 8 9
#   maiuscole   A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
#   minuscole   a b d e f g h n q r t
# Le altre minuscole (c i j k l m o p s u v w x y z) scritte a mano sono quasi
# uguali alla maiuscola, quindi EMNIST le mette nella stessa classe: se
# scegliete "s" il programma usa la classe "S" (e ve lo segnala).
CARATTERI_SCELTI = ["A", "B", "C", "D", "E"]

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
SPLIT = "balanced"          # alternative: "letters" (solo lettere), "byclass" (62 classi)
QUOTA_VALIDAZIONE = 0.1     # parte del training tenuta da parte per scegliere l'epoca migliore
SEME = 42                   # stesso seme = stessa divisione dei dati e stessi pesi iniziali

# ---------------------------------------------------------------------------
# Addestramento
# ---------------------------------------------------------------------------
# "completo": la rete impara a riconoscere tutti i 47 caratteri e
#             P(appartiene) = somma delle probabilità dei caratteri scelti.
#             Se cambiate i caratteri scelti NON serve riaddestrare.
# "binario":  la rete impara direttamente "appartiene sì / no".
#             Se cambiate i caratteri scelti bisogna riaddestrare.
STRATEGIA = "completo"
EPOCHE = 15
DIMENSIONE_BATCH = 128
LEARNING_RATE = 1e-3
AUMENTA_DATI = True         # piccole rotazioni e spostamenti casuali delle immagini di training

# Il sistema risponde "appartiene" quando P(appartiene) supera questa soglia
SOGLIA = 0.5

# ---------------------------------------------------------------------------
# Cartelle
# ---------------------------------------------------------------------------
CARTELLA_PROGETTO = Path(__file__).resolve().parent
CARTELLA_DATI = CARTELLA_PROGETTO / "data"            # dataset (non va su GitHub)
CARTELLA_MODELLI = CARTELLA_PROGETTO / "modelli"      # reti addestrate (.pt)
CARTELLA_RISULTATI = CARTELLA_PROGETTO / "risultati"  # metriche e grafici
