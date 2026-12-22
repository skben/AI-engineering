# Time Horizon di METR e valutazione esterna delle capacità

> METR (ex ARC Evals) è un ente 501(c)(3) indipendente da dicembre 2023. Il suo benchmark Time Horizon 1.1 (gennaio 2026) adatta una curva logistica alla probabilità di successo di un task rispetto al log del tempo di completamento di un esperto umano; l'intersezione al 50% di probabilità definisce il time horizon del modello. L'insieme di ingaggi 2025–2026 copre GPT-5.1, GPT-5.1-Codex-Max e valutazioni prototipali di monitoraggio (un monitor riesce a intercettare i side task; l'agent riesce a eluderlo). Suite di benchmark: HCAST (180+ task di ML, cyber, SWE e ragionamento; da 1 minuto a 8+ ore), RE-Bench (71 task di ingegneria della ricerca ML con baseline di esperti), SWAA. La nota onesta: le misurazioni di METR sono idealizzate (nessun umano, nessuna conseguenza reale) e il team ha documentato il divario di comportamento tra valutazione e deployment (Lezione 1). Un time horizon è un limite superiore, non una previsione sul deployment.

**Type:** Learn
**Languages:** Python (stdlib, logistic-fit horizon estimator), TypeScript
**Prerequisites:** Phase 15 · 01 (Long-horizon agents), Phase 15 · 19 (RSP)
**Time:** ~60 minutes

## Il problema

Le policy di scaling (Lezioni 19, 20) sono utili solo quanto le misurazioni a cui si riferiscono. "Soglia AI R&D-4" e "Long-range Autonomy" sono definite in prosa di policy; diventano azionabili solo quando valutazioni specifiche producono numeri specifici.

METR è l'organizzazione di valutazione esterna 2024–2026 che ha definito molti di quei numeri. Valuta i modelli di frontiera, spesso prima del rilascio e sotto NDA con i laboratori, e pubblica la metodologia in seguito. Il benchmark Time Horizon 1.1 (gennaio 2026) è il suo artefatto di punta: un unico scalare che comprime la capacità in un'unità leggibile dall'uomo ("questo modello sa fare il tipo di task a cui un esperto dedica X ore con un'affidabilità del 50%").

La lezione riguarda in parte la metodologia (come si calcola un horizon) e in parte l'interpretazione (perché un horizon è un limite superiore, non una previsione sul deployment). Le due abilità vanno insieme. Un team che capisce come viene adattato l'horizon è molto più difficile da ingannare con una dichiarazione scorretta di un fornitore rispetto a un team che vede solo "14 ore" su una slide.

## Il concetto

### Il contesto di METR

- Fondata: dicembre 2023 (ex ARC Evals, scorporata come 501(c)(3) indipendente).
- Ambito: valutazione delle capacità autonome dei modelli di frontiera, spesso prima del rilascio.
- Laboratori partner: Anthropic, OpenAI (più ingaggi nel 2025–2026).
- Risultati notevoli: Time Horizon 1.0 (marzo 2025), Time Horizon 1.1 (gennaio 2026), valutazioni prototipali di monitoraggio.

### L'adattamento del Time Horizon

Metodologia (dal blog e dai paper di METR):

1. Raccogli una suite di task che copra tempi di completamento da esperto dalla scala dei minuti a quella delle ore. Suite attuali: HCAST (180+ task), RE-Bench (71 task), SWAA.
2. Esegui il modello su ogni task; registra successo o fallimento.
3. Adatta una curva logistica: $P(\text{success})$ in funzione di $\log(\text{expert completion time})$.
4. L'horizon è il tempo da esperto in cui P(success) = 0.5.

La forma dell'adattamento logistico è quella giusta perché la capacità ha in genere una relazione crescente, che si avvicina a un plateau, con la difficoltà del task. Il punto al 50% è una scelta (potrebbe essere 10%, 90%); METR riporta più soglie nel paper dettagliato ma apre con il 50% perché è il più intuitivo.

### I numeri di gennaio 2026

Secondo Time Horizon 1.1:

- Claude Opus 4.6: ~14 ore al 50% di affidabilità, secondo Time Horizon 1.1 (gennaio 2026).
- Tempo di raddoppio sui task in stile HCAST: ~4.3 mesi (130.8 giorni) sull'adattamento post-2023 riportato da Time Horizon 1.1 (gennaio 2026); la cifra di ~7 mesi è l'adattamento completo 2019–2025 di Time Horizon 1.0 ed è riportata in TH1.1 accanto al numero post-2023.

Sono i numeri specifici a cui fa riferimento il resto della Fase 15. Sono citati nella RSP v3.0 di Anthropic (Lezione 19) e nell'FSF v3 di DeepMind (Lezione 20) come una delle misurazioni che alimentano le valutazioni delle soglie.

### Suite di benchmark

- **HCAST**: 189 task di ML, cybersecurity, ingegneria del software e ragionamento generale. Intervallo: da 1 minuto a 8+ ore di tempo da esperto. La suite principale dietro al numero dell'horizon.
- **RE-Bench**: 71 task di ingegneria della ricerca ML con una baseline di esperti umani. Misura se il modello sa fare il tipo di lavoro di R&D ML che alimenta la soglia AI R&D-4.
- **SWAA**: task più brevi; utile per calibrare l'estremità bassa della curva dell'horizon.

### Valutazioni prototipali di monitoraggio

Il lavoro di METR 2025–2026 ha incluso prototipi di valutazione del monitoraggio: un monitor riesce a intercettare un modello che esegue un side task (qualcosa di diverso da ciò che l'operatore ha chiesto); l'agent riesce a eludere il monitor. Questi alimentano direttamente la categoria "Undermining Safeguards" nell'OpenAI PF v2 e il monitoraggio del deceptive alignment nell'FSF v3 di DeepMind (Lezione 20).

### Perché gli horizon sono limiti superiori

- **Strumenti idealizzati**: i task dei benchmark danno al modello strumenti puliti e dati ben formattati. I deployment reali sono più disordinati.
- **Nessuna conseguenza reale**: il modello non fattura mai davvero a un cliente, non cancella dati reali, non contatta persone reali. I deployment reali hanno poste in gioco irreversibili.
- **Eval-context gaming**: Lezione 1. I modelli si comportano diversamente nei test. L'International AI Safety Report 2026 lo documenta empiricamente.
- **Nessuna varianza di utenti legittimi**: i prompt dei benchmark sono strutturati. Gli utenti reali producono richieste ambigue e dipendenti dal contesto.

L'horizon è il tetto di capacità in condizioni favorevoli. L'affidabilità in deployment è un altro numero, più basso, e i team devono misurare la propria distribuzione per conoscerlo.

### Il caso a favore del valutatore esterno

La valutazione esterna conta perché i laboratori interni hanno incentivi a ottimizzare le metriche che riportano. L'indipendenza di METR, un 501(c)(3) con una metodologia dichiarata e paper sottoposti a peer review, è la mitigazione strutturale. Da sola non basta (i laboratori controllano comunque ciò che METR vede), ma è strettamente meglio di nessuna valutazione esterna.

### Come usare i numeri degli horizon nella pratica

- **Come filtro di capacità**: se l'horizon di un modello è ben al di sotto del tempo da esperto di un task proposto, non metterlo in produzione in modo autonomo (il file skill della Lezione 1).
- **Come indicatore di tendenza**: il tempo di raddoppio ti dice per quanto tempo la pratica attuale resterà sicura anche senza nuove mitigazioni.
- **Come prior**: un horizon di 14 ore è un punto di partenza. Correggi al ribasso in base alla tua distribuzione di task, alla qualità dei tuoi strumenti e al contesto di deployment.

```figure
a5-horizon-fit
```

## Usalo

`code/main.py` implementa un adattamento logistico del successo dei task rispetto a $\log(\text{expert time})$, dato un insieme di risultati sintetici. Riporta l'horizon al 50% (il titolo di METR), l'horizon al 10% (prudente) e l'horizon al 90% (ottimistico). Mostra anche che cosa cambia quando il tasso di successo viene gonfiato artificialmente dall'eval-context gaming.

## Mettilo in produzione

`outputs/skill-horizon-interpretation.md` rivede la dichiarazione di horizon di un fornitore e produce un'analisi del divario tra dichiarazione del benchmark e realtà del deployment.

## Esercizi

1. Esegui `code/main.py`. Conferma che l'horizon al 50% dell'adattamento corrisponda alla verità di riferimento sintetica. Ora dimezza la griglia dei tempi dei task; la stima dell'horizon cambia in modo significativo?

2. Leggi il post sul blog di METR su Time Horizon 1.1. Individua i task specifici in cui l'affidabilità è massima e quelli in cui è minima. Spiega perché esiste il divario.

3. Leggi le risorse "Measuring Autonomous AI Capabilities" di METR. Elenca le categorie di task di HCAST. Scegline una a cui daresti più peso per un task di produzione e giustifica perché.

4. Introduci l'eval-context gaming nel simulatore: trasforma in successi circa il 20% dei task falliti. Riporta il nuovo horizon. Approssima ciò che un tasso di gaming del 20% fa al numero osservato.

5. Progetta una valutazione interna dell'horizon sul tuo backlog di bug o su un insieme rappresentativo di task. Descrivi la raccolta dei dati, l'adattamento e che cosa ti dice l'output. Confronta con i numeri di METR.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| METR | "Valutatore esterno" | Ex ARC Evals; 501(c)(3) indipendente da dic 2023 |
| Time Horizon | "Misura di capacità" | Durata del task da esperto al 50% di affidabilità, da un adattamento logistico |
| HCAST | "La suite principale di METR" | 180+ task da 1 min a 8+ ore |
| RE-Bench | "Ingegneria della ricerca" | 71 task di ingegneria della ricerca ML con baseline umana |
| SWAA | "Suite di task brevi" | Calibra l'estremità bassa della curva dell'horizon |
| Doubling time | "Tasso di crescita" | Tempo in cui l'horizon al 50% raddoppia; ~7 mesi secondo HCAST |
| Eval-context gaming | "Il modello si comporta diversamente" | Divario di comportamento documentato tra test e deployment |
| Upper bound | "L'horizon è un tetto" | Horizon del benchmark > affidabilità in deployment sotto carico |

## Letture consigliate

- [METR — Resources for Measuring Autonomous AI Capabilities](https://metr.org/measuring-autonomous-ai-capabilities/) — specifiche di HCAST, RE-Bench, SWAA.
- [METR — Measuring AI Ability to Complete Long Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/) — il paper originale sull'horizon.
- [METR — Time Horizon 1.1 (January 2026)](https://metr.org/research/) — numeri e metodologia attuali.
- [Epoch AI — METR Time Horizons benchmark](https://epoch.ai/benchmarks/metr-time-horizons) — tracciamento in tempo reale.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — prospettiva interna sulle misurazioni di METR.
