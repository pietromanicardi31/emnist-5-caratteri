# Valutazione sul test set: strategia "completo"

Caratteri scelti: **A B C D E** · soglia 0,50 · 18.800 immagini di test, 2.000 dei caratteri scelti e 16.800 di altri

| | il sistema dice APPARTIENE | il sistema dice NON APPARTIENE |
|---|---:|---:|
| **è uno dei caratteri scelti** | 1.918 (veri positivi) | 82 (falsi negativi) |
| **è un altro carattere** | 66 (falsi positivi) | 16.734 (veri negativi) |

| Misura | Valore | Cosa vuol dire |
|---|---:|---|
| Accuratezza | 99,21% | risposte giuste sul totale |
| Sensibilità (recall) | 95,90% | dei caratteri scelti, quanti ne riconosce |
| Specificità | 99,61% | degli altri caratteri, quanti ne scarta |
| Precisione | 96,67% | quando dice "appartiene", quante volte ha ragione |
| F1 | 96,29% | media armonica di precisione e sensibilità |
| Accuratezza bilanciata | 97,75% | media di sensibilità e specificità |
| AUC | 0,9979 | area sotto la curva ROC: 1 = perfetto, 0,5 = a caso |

Attenzione: rispondere sempre "non appartiene" darebbe già un'accuratezza pari a 89,36%, perché i caratteri scelti sono pochi. Per questo contano soprattutto sensibilità, precisione e F1.

Riconoscimento del carattere esatto tra tutti i 47: 88,36% (il compito "appartiene sì/no" è più facile, perché uno scambio tra due caratteri scelti, o tra due non scelti, non cambia la risposta).

## Caratteri scelti: quante volte il sistema risponde "appartiene"

| Carattere | Risposte "appartiene" |
|---|---:|
| A | 98,5% |
| B | 97,5% |
| C | 96,2% |
| D | 89,2% |
| E | 98,0% |

## Altri caratteri scambiati più spesso per uno di quelli scelti

| Carattere | Risposte "appartiene" (sbagliate) |
|---|---:|
| 0 | 2,0% |
| P | 1,8% |
| a | 1,8% |
| d | 1,8% |
| b | 1,5% |
| e | 1,5% |
| 8 | 1,0% |
| G | 1,0% |
