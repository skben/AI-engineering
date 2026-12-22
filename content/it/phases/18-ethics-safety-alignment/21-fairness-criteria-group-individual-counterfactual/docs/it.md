# Criteri di equità: di gruppo, individuale, controfattuale

> Tre famiglie strutturano la letteratura sull'equità. Equità di gruppo: demographic parity, equalized odds, conditional use accuracy equality, cioè tassi uguali in media tra i gruppi protetti. Equità individuale (Dwork et al. 2012): individui simili ricevono decisioni simili; condizione di Lipschitz sulla mappa delle decisioni. Equità controfattuale (Kusner et al. 2017): una decisione è equa verso un individuo se non cambia quando gli attributi sensibili vengono alterati in modo controfattuale. Risultato teorico del 2024 (NeurIPS 2024): esiste un compromesso intrinseco tra equità controfattuale (CF) e accuratezza; un metodo model-agnostic converte un predittore ottimale ma ingiusto in uno CF con perdita di accuratezza limitata. I controfattuali backtracking (arXiv:2401.13935, gennaio 2024): nuovo paradigma che evita di richiedere interventi su attributi legalmente protetti. Riconciliazione filosofica (ICLR Blogposts 2024): con i grafi causali, soddisfare certe misure di equità di gruppo implica l'equità controfattuale.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, three-criteria comparison)
**Prerequisites:** Phase 18 · 20 (bias), Phase 02 (classical ML)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Enunciare i tre criteri di equità di gruppo (demographic parity, equalized odds, conditional use accuracy equality) e un risultato di impossibilità.
- Descrivere l'equità individuale tramite la formulazione di Lipschitz di Dwork et al. 2012.
- Descrivere l'equità controfattuale e la sua dipendenza dal grafo causale.
- Spiegare i controfattuali backtracking e perché aggirano il problema dell'intervento sull'attributo protetto.

## Il problema

La Lezione 20 riguardava la misurazione del bias. La Lezione 21 riguarda la definizione dello standard di equità che la misurazione dovrebbe servire. Le tre famiglie danno standard strutturalmente diversi: un modello può essere equo per gruppo e ingiusto per individuo, controfattualmente equo e ingiusto per gruppo. Scegliere uno standard è una decisione di policy; nessuno standard è ottimale in assoluto.

## Il concetto

### Equità di gruppo

- **Demographic parity.** P(Y=1 | A=a) = P(Y=1 | A=a') per tutti i gruppi. Tassi di accettazione uguali.
- **Equalized odds.** P(Y=1 | Y*=y, A=a) = P(Y=1 | Y*=y, A=a'). TPR e FPR uguali tra i gruppi.
- **Conditional use accuracy equality.** P(Y*=y | Y=y, A=a) = P(Y*=y | Y=y, A=a'). Valore predittivo uguale tra i gruppi.

Impossibilità (Chouldechova, Kleinberg-Mullainathan-Raghavan 2017): questi tre non possono essere soddisfatti simultaneamente con tassi di base diseguali.

### Equità individuale

Dwork et al. 2012. Una mappa di decisione f è individualmente equa rispetto a una metrica di similarità d specifica del task se |f(x) - f(x')| <= L * d(x, x') per qualche costante di Lipschitz L. Individui simili ottengono decisioni simili.

Richiede di definire d. È una questione di policy, non statistica.

### Equità controfattuale

Kusner et al. 2017. Una decisione è controfattualmente equa verso l'individuo i se, in un modello causale della popolazione, la decisione non cambia quando gli attributi sensibili di i vengono alterati in modo controfattuale.

Richiede un DAG causale. Il DAG è una scelta di modellazione. L'equità controfattuale è giustificata solo quanto lo è il DAG.

### Il compromesso CF contro accuratezza

Risultato teorico di NeurIPS 2024: esiste un compromesso intrinseco tra equità controfattuale e accuratezza predittiva. Un metodo model-agnostic può convertire un predittore ottimale ma ingiusto in uno CF, a un costo di accuratezza limitato. Il costo in accuratezza dipende dall'entità del coefficiente dell'attributo sensibile nel predittore ingiusto ottimale.

### Controfattuali backtracking

arXiv:2401.13935 (gennaio 2024). I controfattuali tradizionali richiedono interventi sull'attributo sensibile: "la decisione cambierebbe se questa persona fosse stata di un altro genere". Dal punto di vista legale è problematico: nel diritto della classificazione non si può intervenire sugli attributi protetti.

I controfattuali backtracking invertono la direzione: invece di intervenire sull'attributo, si chiede quale combinazione delle feature reali dell'individuo avrebbe prodotto l'esito controfattuale. Questo aggira l'obiezione legale.

### Riconciliazione filosofica

ICLR Blogposts 2024. Con un grafo causale in mano, soddisfare certe misure di equità di gruppo implica l'equità controfattuale. Le tre famiglie non sono ortogonali; sono sfaccettature diverse della stessa struttura causale sottostante.

Questo non risolve i teoremi di impossibilità (tassi di base diseguali impediscono comunque l'equità di gruppo simultanea). Ma mostra che l'apparente opposizione tra "gruppo" e "individuale / controfattuale" è in parte un artefatto del non essere espliciti sul modello causale.

### Dove si colloca nella Phase 18

La Lezione 20 è misurazione del bias. La Lezione 21 è definizione di equità. La Lezione 22 è privacy (differential privacy). La Lezione 23 è watermarking. Sono le lezioni vicine all'allocazione che completano le Lezioni 7-11, vicine all'inganno.

```figure
an-fairness-trilemma
```

## Usalo

`code/main.py` costruisce un dataset giocattolo di classificazione binaria con un attributo sensibile e tassi di base diseguali. Calcola demographic parity, equalized odds e conditional use accuracy equality su un semplice classificatore. Osserva le tre metriche in disaccordo. Applica una ripesatura per la demographic parity e osserva il suo costo sulle altre due.

## Mettilo in produzione

Questa lezione produce `outputs/skill-fairness-criterion.md`. Data un'affermazione o una policy di equità, identifica quale criterio viene rivendicato, se il modello può soddisfare i criteri restanti con i tassi di base diseguali dichiarati e da quale DAG causale dipende l'affermazione.

## Esercizi

1. Esegui `code/main.py`. Riporta le tre metriche di gruppo sui dati predefiniti. Applica la ripesatura mirata alla demographic parity e riporta di nuovo.

2. Implementa la metrica di equità individuale di Dwork et al. 2012 usando L2 sulle feature non sensibili. Riporta quante coppie violano Lipschitz con costante L=1.

3. Leggi Kusner et al. 2017. Costruisci un semplice DAG causale a due feature per la valutazione di curriculum e individua la condizione di equità controfattuale che implica.

4. Il paper del 2024 sui controfattuali backtracking evita l'intervento sugli attributi protetti. Descrivi uno scenario in cui questo conta per la conformità legale.

5. La riconciliazione di ICLR 2024 sostiene che l'equità di gruppo e quella controfattuale siano sfaccettature della stessa struttura. Scegli due dei tre criteri in `code/main.py` ed enuncia l'ipotesi causale che li renderebbe equivalenti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Demographic parity | "tassi uguali" | P(Y=1 | A=a) uguale tra i gruppi |
| Equalized odds | "TPR/FPR uguali" | Tassi di veri positivi e falsi positivi uguali tra i gruppi |
| Conditional use accuracy | "PPV/NPV uguali" | Valori predittivi uguali tra i gruppi |
| Equità individuale | "condizione di Lipschitz" | Individui simili ottengono decisioni simili |
| Equità controfattuale | "invarianza all'alterazione causale" | Decisione invariata sotto alterazione controfattuale dell'attributo |
| Controfattuale backtracking | "spiegare tramite i dati reali" | Controfattuale ragionato all'indietro dall'esito, non in avanti dall'attributo |
| Teorema di impossibilità | "i tre sono in conflitto" | Chouldechova / KMR 2017: i criteri di gruppo sono mutuamente esclusivi con tassi di base diseguali |

## Letture consigliate

- [Dwork et al. — Fairness through Awareness (arXiv:1104.3913)](https://arxiv.org/abs/1104.3913) — equità individuale
- [Kusner, Loftus, Russell, Silva — Counterfactual Fairness (arXiv:1703.06856)](https://arxiv.org/abs/1703.06856) — equità controfattuale
- [Chouldechova — Fair prediction with disparate impact (arXiv:1703.00056)](https://arxiv.org/abs/1703.00056) — impossibilità
- [Backtracking Counterfactuals (arXiv:2401.13935)](https://arxiv.org/abs/2401.13935) — nuovo paradigma per gli interventi sugli attributi protetti
