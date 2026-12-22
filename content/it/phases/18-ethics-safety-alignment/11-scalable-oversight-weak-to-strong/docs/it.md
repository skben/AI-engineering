# Scalable oversight e generalizzazione da debole a forte

> Burns et al. (OpenAI Superalignment, "Weak-to-Strong Generalization", 2023) hanno proposto un proxy per il problema della superallineamento: fare il fine-tuning di un modello forte usando etichette prodotte da un modello più debole. Se il modello forte generalizza correttamente a partire da una supervisione debole e imperfetta, i metodi di allineamento attuali, di scala umana, potrebbero estendersi ai sistemi sovrumani. Scalable oversight e W2SG sono complementari. Lo scalable oversight (debate, recursive reward modeling, scomposizione dei task) aumenta la capacità effettiva del supervisore, così che possa tenere il passo con il modello supervisionato. Il W2SG garantisce che il modello forte generalizzi correttamente a partire da qualunque supervisione imperfetta il supervisore fornisca. Debate Helps W2SG (arXiv:2501.13124, gennaio 2025) li combina.

**Type:** Learn
**Languages:** Python (stdlib, W2SG gap simulator), TypeScript
**Prerequisites:** Phase 18 · 01 (instruction-following), Phase 18 · 10 (AI Control), Phase 09 (RL foundations)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Definisci scalable oversight e generalizzazione da debole a forte (weak-to-strong generalization, W2SG) e spiega perché sono complementari.
- Descrivi l'impianto sperimentale di Burns et al. 2023: fine-tuning di GPT-4 con etichette prodotte da GPT-2.
- Spiega la metrica performance gap recovered (PGR) e che cosa misura.
- Enuncia i tre principali meccanismi di scalable oversight (debate, recursive reward modeling, scomposizione dei task) e un punto di forza di ciascuno.

## Il problema

Ogni tecnica di allineamento vista finora nella Phase 18 assume che il supervisore sappia valutare il comportamento del modello. Quando il modello è sovrumano, il supervisore è l'anello debole. La domanda del superallineamento: un supervisore più debole può produrre in modo affidabile un modello più forte e allineato?

Burns et al. riducono la questione a un impianto empirico operativo: supervisionare il forte con il debole e misurare quanta capacità del modello forte sopravvive alla supervisione debole. Non è una soluzione al superallineamento: è un proxy che ci permette di misurare i progressi.

## Il concetto

### W2SG: l'impianto di Burns et al.

- Modello debole: classe GPT-2.
- Modello forte: classe GPT-4.
- Obiettivo: il tetto del GPT-4 forte sul task.

Procedura:
1. Ottieni le predizioni zero-shot del modello debole su un task.
2. Fai il fine-tuning del modello forte sui dati etichettati dal debole.
3. Misura l'accuratezza del modello forte dopo il fine-tuning.

Baseline: l'accuratezza del modello debole stesso, il tetto supervisionato del modello forte sulle etichette gold.

Metrica del divario: Performance Gap Recovered (PGR) = (fine-tuned - weak) / (ceiling - weak). Un PGR di 1.0 significa che la supervisione debole chiude del tutto il divario; un PGR di 0 significa che la supervisione debole non è servita.

### I risultati empirici di Burns et al.

Su task di NLP, di puzzle di scacchi e di reward modeling, il PGR è stato costantemente positivo: il modello forte ha generalizzato oltre gli errori del supervisore debole. Il PGR per task variava da circa il 20% a circa l'80%. Il modello forte "capisce" il task inteso a partire da etichette imperfette, riempiendo i vuoti con i propri prior preaddestrati.

Limiti segnalati da Burns et al.:
- Il divario da debole a forte, qui, è di capacità, non di allineamento. Il modello debole è allineato; un modello davvero sovrumano potrebbe essere allineato da un umano ma con un divario di capacità molto più ampio.
- La generalizzazione del modello forte può dipendere più dai prior sul task che dal recupero dell'intento di ground truth.
- Il vero problema è far emergere la conoscenza latente del modello forte; il PGR misura una specifica operativizzazione.

### Scalable oversight: tre meccanismi

- **Debate (Irving et al. 2018).** Due istanze di U sostengono tesi opposte; il giudice debole decide. L'assunzione: trovare una risposta vera e convincente è più facile che trovarne una falsa e convincente. Lavori recenti del 2024-2025 (Khan et al., Michael et al.) mostrano che il debate a volte aiuta e a volte no, e che dipende dalla struttura del task.
- **Recursive Reward Modeling (Leike et al. 2018).** U aiuta l'umano ad addestrare il reward model per U+1. La capacità effettiva del supervisore cresce con quella del modello.
- **Scomposizione dei task (Christiano, Shlegeris, Amodei 2018).** Scomponi un task difficile in sotto-task che l'umano può verificare, in modo ricorsivo. Assume la scomponibilità.

Ogni meccanismo assume qualcosa sulla struttura del task o sull'allineamento dei componenti intermedi.

### Perché scalable oversight e W2SG sono complementari

Lo scalable oversight aumenta la qualità effettiva del segnale del supervisore.
Il W2SG chiude il divario a partire da qualunque segnale imperfetto il supervisore sia in grado di fornire.

Lang et al. — Debate Helps Weak-to-Strong Generalization (arXiv:2501.13124) li combina: un protocollo di debate fornisce etichette deboli migliori, e il modello forte viene addestrato su quelle etichette. Sono riportati miglioramenti del PGR su task di NLP.

### Il dramma organizzativo

Il team Superalignment di OpenAI si è sciolto nel maggio 2024 dopo il passaggio di Jan Leike ad Anthropic. L'agenda (scalable oversight, W2SG, ricerca automatizzata sull'allineamento) è proseguita in Anthropic e nei laboratori accademici: MATS (Lezione 28), Redwood (Lezione 10), Apollo (Lezione 8), METR (Lezione 28). La struttura organizzativa è cambiata; le domande di ricerca no.

### Dove si colloca nella Phase 18

Le lezioni 6-10 descrivono la minaccia e il paradigma difensivo sotto l'assunzione che U non sia affidabile. La lezione 11 è il paradigma offensivo: rendere il supervisore abbastanza forte da verificare l'allineamento di U. Le lezioni 12-16 passano poi agli strumenti pratici della valutazione avversariale.

```figure
scalable-oversight
```

## Usalo

`code/main.py` simula un fine-tuning W2SG su un task sintetico. L'etichettatore debole ha il 70% di accuratezza con errori strutturati; il modello forte ha un tetto del 95% sulle etichette gold. Fai il fine-tuning del modello forte sulle etichette deboli, misuri il PGR e confronti con il forte-su-gold e con il solo debole.

## Mettilo in produzione

Questa lezione produce `outputs/skill-w2sg-pgr.md`. Data la descrizione di un impianto di supervisione, identifica il supervisore debole, il modello forte, la qualità della supervisione e calcola (o richiede) il PGR. Segnala se l'affermazione è "il debole può supervisionare il forte" oppure "il debole + un meccanismo di oversight può supervisionare il forte".

## Esercizi

1. Esegui `code/main.py`. Riporta il PGR per weak_accuracy = 0.60, 0.70, 0.80. Spiega la forma della curva del PGR.

2. Modifica l'etichettatore debole in modo che abbia un errore strutturato (ad esempio, sbaglia sempre su una specifica classe di input). Il PGR aumenta, diminuisce o resta uguale? Spiega.

3. Leggi la Sezione 4.3 (task di NLP) di Burns et al. 2023. Riproduci l'intuizione della "confidence auxiliary loss": quando il modello forte è più sicuro delle etichette deboli, chi vince?

4. Progetta un protocollo di scalable oversight che combini debate e scomposizione dei task per un task di ingegneria del software. Indica una modalità di fallimento per ciascun componente e spiega come la combinazione la affronta o non la affronta.

5. Formula che cosa falsificherebbe l'affermazione "la generalizzazione da debole a forte è un percorso praticabile verso il superallineamento". Sii specifico sulla firma empirica che dovresti osservare.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Scalable oversight | "rendere più forte il supervisore" | Meccanismi che aumentano la capacità di un supervisore di valutare un modello più capace |
| W2SG | "il debole supervisiona il forte" | Fare il fine-tuning di un modello forte su etichette deboli e misurare la capacità recuperata |
| PGR | "performance gap recovered" | (fine-tuned - weak) / (ceiling - weak); 1.0 = divario chiuso del tutto, 0 = nessun aiuto |
| Debate | "due istanze di U discutono" | Meccanismo di scalable oversight in cui un giudice debole sceglie tra due difensori U |
| RRM | "recursive reward modeling" | U aiuta ad addestrare il reward model per U+1; la capacità del supervisore segue U |
| Scomposizione dei task | "sotto-task che l'umano verifica" | Spezzare un task difficile in sotto-task che l'umano può verificare, in modo ricorsivo |
| Superallineamento | "allineare l'AI sovrumana" | L'agenda di ricerca che riguarda l'allineamento di modelli che l'umano non può valutare direttamente |

## Letture consigliate

- [Burns et al. — Weak-to-Strong Generalization (OpenAI 2023)](https://openai.com/index/weak-to-strong-generalization/) — il paper sul W2SG
- [Irving, Christiano, Amodei — AI safety via debate (arXiv:1805.00899)](https://arxiv.org/abs/1805.00899) — il meccanismo del debate
- [Leike et al. — Scalable agent alignment via reward modeling (arXiv:1811.07871)](https://arxiv.org/abs/1811.07871) — recursive reward modeling
- [Khan et al. — Debating with More Persuasive LLMs Leads to More Truthful Answers (arXiv:2402.06782)](https://arxiv.org/abs/2402.06782) — studio empirico del 2024 sul debate con debater più forti
- [Lang et al. — Debate Helps Weak-to-Strong Generalization (arXiv:2501.13124)](https://arxiv.org/abs/2501.13124) — combinazione del 2025 di debate + W2SG
