# Come lavoriamo insieme

Il progetto sta in un **repository GitHub pubblico**,
[pietromanicardi31/emnist-5-caratteri](https://github.com/pietromanicardi31/emnist-5-caratteri): è l'ambiente condiviso.
Chiunque può leggerlo e scaricarlo; per modificarlo bisogna essere invitati come collaboratori.
Ognuno ha una copia del codice sul proprio computer, ci lavora e poi pubblica
le modifiche. GitHub conserva tutta la storia (chi ha cambiato cosa e quando):
niente si sovrascrive di nascosto e si può sempre tornare a una versione precedente.

## La prima volta

1. Crea un account su [github.com](https://github.com) (se non ce l'hai) e manda
   il tuo nome utente a chi gestisce il repository, che ti aggiunge come collaboratore.
2. Accetta l'invito che arriva per email.
3. Scarica il progetto sul tuo computer, in uno dei due modi:
   - **senza terminale**: installa [GitHub Desktop](https://desktop.github.com),
     accedi e scegli *File → Clone repository → emnist-5-caratteri*;
   - **da terminale**: `git clone https://github.com/pietromanicardi31/emnist-5-caratteri.git`
4. Installa l'ambiente Python seguendo il [README](README.md#installazione).

## Ogni volta che lavori

| Passo | GitHub Desktop | Terminale |
|---|---|---|
| 1. Scarica le modifiche degli altri **prima di iniziare** | *Fetch origin*, poi *Pull origin* | `git pull` |
| 2. Lavora sui file | | |
| 3. Salva un punto della storia, con una frase che dice cosa hai fatto | scrivi il messaggio in basso a sinistra, poi *Commit to main* | `git add -A` e `git commit -m "valuta: aggiunta matrice di confusione"` |
| 4. Pubblica, così gli altri vedono le tue modifiche | *Push origin* | `git push` |

Consigli: fai commit piccoli e frequenti, e `pull` spesso. Un messaggio di commit
buono dice *cosa* cambia e *perché*: "addestra: 15 epoche, la loss di
validazione scendeva ancora".

## Per non pestarsi i piedi

- **Ognuno lavora soprattutto sui suoi file** (vedi la divisione dei ruoli più sotto).
  Se due persone cambiano le stesse righe nello stesso momento, git segnala un
  *conflitto*.
- **Se c'è un conflitto**: git mette nel file entrambe le versioni tra i segni
  `<<<<<<<`, `=======` e `>>>>>>>`. Tieni la versione giusta (o uniscile), cancella
  i segni, poi commit e push. In GitHub Desktop e in VS Code ci sono i pulsanti
  *Accept current / incoming / both*. Nel dubbio, sentite chi ha scritto l'altra versione.
- **Esperimenti grossi su un ramo a parte**: crea un *branch* (GitHub Desktop:
  *Current branch → New branch*; terminale: `git switch -c prova-rete-piu-grande`),
  lavoraci, pubblicalo e su github.com apri una **Pull Request**: gli altri leggono
  le modifiche, commentano riga per riga e, quando siete d'accordo, la unite a `main`.
- **Non caricate** il dataset (`data/`) né l'ambiente Python (`.venv/`): li esclude
  già il file `.gitignore`.
- **I modelli addestrati** (`modelli/*.pt`): fate commit solo quando il gruppo decide
  che un nuovo modello diventa quello ufficiale, insieme alle metriche e ai grafici
  in `risultati/` che lo descrivono.

## Vedere e modificare il codice degli altri

- **Su github.com**: ogni file si legge nel browser; *History* mostra tutte le
  modifiche, *Blame* chi ha scritto ogni riga.
- **Modificare dal browser, senza installare niente**: nella pagina del repository
  premi il tasto `.` (punto). Si apre un editor (VS Code nel browser) dove puoi
  cambiare i file e fare commit. Per *eseguire* il codice serve invece l'installazione
  sul computer.
- **Scrivere insieme in tempo reale** (come Google Docs), per esempio in videochiamata:
  in VS Code installate l'estensione **Live Share**; chi ospita clicca *Live Share* e
  manda il link, gli altri vedono e modificano gli stessi file e possono usare il suo
  terminale. Alla fine chi ospita fa commit e push.

## Lista delle cose da fare

Usate le **Issues** del repository: una issue per compito ("provare l'aumento dei dati
più forte", "scrivere il capitolo sui risultati"), assegnata a una persona. Nel messaggio
di commit potete scrivere `chiude #3` per chiudere la issue numero 3 automaticamente.

## Proposta di divisione dei ruoli

| Ruolo | File principali | Compiti |
|---|---|---|
| Dati | `dati.py` | esplorare EMNIST, provare aumenti dei dati diversi, migliorare `prepara_immagine` per le foto |
| Modello | `modello.py`, `addestra.py` | provare architetture e iperparametri, confrontare le strategie "completo" e "binario" |
| Valutazione | `valuta.py`, `grafici.py` | metriche, analisi degli errori, scelta della soglia, grafici per la relazione |
| Demo e relazione | `predici.py`, `esempi/`, README | fotografare la propria scrittura, preparare la presentazione e la relazione |

`config.py` è di tutti: se cambiate i caratteri scelti o un parametro, scrivetelo
nel messaggio di commit.
