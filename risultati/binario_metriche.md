# Valutazione sul test set: strategia "binario"

Caratteri scelti: **A B C D E** · soglia 0,50 · 18.800 immagini di test, 2.000 dei caratteri scelti e 16.800 di altri

| | il sistema dice APPARTIENE | il sistema dice NON APPARTIENE |
|---|---:|---:|
| **è uno dei caratteri scelti** | 1.885 (veri positivi) | 115 (falsi negativi) |
| **è un altro carattere** | 62 (falsi positivi) | 16.738 (veri negativi) |

| Misura | Valore | Cosa vuol dire |
|---|---:|---|
| Accuratezza | 99,06% | risposte giuste sul totale |
| Sensibilità (recall) | 94,25% | dei caratteri scelti, quanti ne riconosce |
| Specificità | 99,63% | degli altri caratteri, quanti ne scarta |
| Precisione | 96,82% | quando dice "appartiene", quante volte ha ragione |
| F1 | 95,52% | media armonica di precisione e sensibilità |
| Accuratezza bilanciata | 96,94% | media di sensibilità e specificità |
| AUC | 0,9974 | area sotto la curva ROC: 1 = perfetto, 0,5 = a caso |

Attenzione: rispondere sempre "non appartiene" darebbe già un'accuratezza pari a 89,36%, perché i caratteri scelti sono pochi. Per questo contano soprattutto sensibilità, precisione e F1.

## Caratteri scelti: quante volte il sistema risponde "appartiene"

| Carattere | Risposte "appartiene" |
|---|---:|
| A | 95,8% |
| B | 94,5% |
| C | 95,2% |
| D | 88,8% |
| E | 97,0% |

## Altri caratteri scambiati più spesso per uno di quelli scelti

| Carattere | Risposte "appartiene" (sbagliate) |
|---|---:|
| e | 2,2% |
| d | 1,8% |
| P | 1,5% |
| R | 1,2% |
| a | 1,2% |
| b | 1,2% |
| t | 1,2% |
| 0 | 0,8% |
