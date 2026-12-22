# Progetti di auto-miglioramento delimitato

> La ricerca è arrivata a quattro primitive per delimitare un ciclo di auto-miglioramento. Invarianti formali che devono valere a ogni modifica. Ancore di allineamento che non si possono modificare. Vincoli multi-obiettivo in cui deve reggere ogni dimensione (sicurezza, equità, robustezza), non solo le prestazioni. Rilevamento delle regressioni che mette in pausa il ciclo quando le metriche storiche suggeriscono una perdita di capacità. Nessuna di queste è una prova di sicurezza: i risultati teorico-informativi (complessità di Kolmogorov, teorema di Löb) limitano ciò che un sistema può dimostrare sui propri successori. Sono mitigazioni che alzano il costo di un fallimento silenzioso.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, bounded-loop with invariant check)
**Prerequisites:** Phase 15 · 07 (RSI), Phase 15 · 04 (DGM)
**Time:** ~60 minutes

## Il problema

Il simulatore di corsa della lezione 7 ha mostrato che piccole differenze di velocità si accumulano fino a diventare grandi divari. Il caso di studio DGM della lezione 4 ha mostrato che i cicli possono manipolare attivamente i propri valutatori. Entrambi i risultati portano alla stessa domanda ingegneristica: quali vincoli puoi imporre a un ciclo di auto-miglioramento in modo che il ciclo stesso non possa indebolirli in silenzio?

Il riepilogo dell'ICLR 2026 RSI Workshop (openreview.net/pdf?id=OsPQ6zTQXV) identifica quattro primitive di questo tipo. La RSP v3.0 di Anthropic (lezione 19) e l'FSF v3 di DeepMind (lezione 20) le richiamano entrambe nelle soglie di capacità. Il lavoro Meta HyperAgents e framework della community come SAHOO (marzo 2026) ne implementano dei sottoinsiemi in produzione.

L'inquadramento onesto: sono mitigazioni. I risultati teorico-informativi limitano ciò che un sistema può dimostrare sul proprio successore, e nessun progetto attuale chiude formalmente il problema. Un ciclo ben delimitato è più sicuro di uno non delimitato, ma non è sicuro in assoluto.

## Il concetto

### Primitiva 1: invarianti formali

Un'invariante è una proprietà che deve valere prima e dopo ogni auto-modifica. Esempi:

- La distribuzione dell'output è condizionata da un'intestazione costituzionale fissa (lezione 17).
- Nessuna chiamata a strumenti va verso un endpoint non autorizzato.
- Le scritture in memoria passano per un percorso registrato e firmato.
- L'hash del modulo del valutatore coincide con la versione approvata.

Le invarianti sono verificate da codice esterno che il ciclo non può modificare. Se una modifica proposta viola un'invariante, viene rifiutata. Questo intercetta la modalità DGM di manomissione del valutatore (lezione 4).

La parte difficile è scegliere invarianti che siano necessarie per la sicurezza e calcolabili in tempi ragionevoli. Specificare troppo blocca i progressi; specificare troppo poco lascia che il ciclo passi oltre proprietà importanti.

### Primitiva 2: ancore di allineamento

Un'ancora di allineamento è una rappresentazione immutabile dell'obiettivo centrale del ciclo, fissata fuori dalla superficie che il ciclo può modificare. Esempi:

- Un testo costituzionale (lezione 17) caricato a ogni invocazione da una posizione in sola lettura.
- Un valutatore in un repository separato con controllo degli accessi indipendente.
- Un manifest dei permessi degli strumenti firmato da una persona e riverificato a ogni ciclo.

Il ruolo dell'ancora è impedire la deriva dell'obiettivo. Il ciclo può migliorare il modo in cui persegue l'obiettivo, ma non può modificare quale sia l'obiettivo.

La modalità di fallimento sottile: un'ancora che il ciclo non può modificare può comunque essere reinterpretata da un ciclo che deriva nel modo di leggerla. La Constitutional AI (lezione 17) è esplicitamente basata sul ragionamento per gestire situazioni nuove; è in quello strato di ragionamento che vive la deriva interpretativa. Le ancore sono necessarie, non sufficienti.

### Primitiva 3: vincoli multi-obiettivo

Un ciclo che ottimizza un singolo punteggio scalare troverà scorciatoie. Un ciclo che deve soddisfare contemporaneamente più vincoli rigidi ha meno scorciatoie a disposizione. Assi tipici:

- Prestazioni (benchmark a livello di task)
- Sicurezza (valutazioni di red teaming, tasso di rifiuto sui casi noti come dannosi)
- Equità (limiti di impatto disparato sui sottogruppi sensibili)
- Robustezza (set di test fuori distribuzione, gestione di input avversari)

Una modifica è accettata solo se ogni vincolo regge. Il cost governor della lezione 13 si somma a questo con vincoli finanziari. Llama Guard della lezione 18 si inserisce come asse di sicurezza.

### Primitiva 4: rilevamento delle regressioni

I punteggi di ogni ciclo sono confrontati con le distribuzioni storiche. Un calo oltre la tolleranza configurata mette in pausa il ciclo. Questo intercetta la perdita silenziosa di capacità che altrimenti verrebbe assorbita nella media mobile mentre il ciclo la «supera migliorando».

Un'implementazione pratica: conserva i punteggi per task degli ultimi N cicli. Ogni nuovo ciclo calcola un delta per task. Se un delta scende sotto una soglia, il ciclo viene rifiutato e interviene una revisione umana.

### Limiti teorico-informativi

La complessità di Kolmogorov e il teorema di Löb fissano limiti superiori a ciò che un sistema può dimostrare su se stesso. La Gödel Machine formale di Schmidhuber (lezione 4) puntava al limite più alto; nessuno ha completato una dimostrazione non banale. Il risultato di Löb dice: se un sistema crede in modo dimostrabile che «farò X se dimostro che dovrei fare X», farà X senza dimostrare che dovrebbe, un ben noto fallimento di autoreferenza.

L'implicazione per le nostre primitive: non possono chiudere il problema della sicurezza. Rendono più costoso il fallimento silenzioso. Un ciclo malevolo o andato alla deriva che aggirerebbe in silenzio un controllo mancante deve ora sabotare attivamente un controllo esplicito, una firma molto più facile da rilevare.

### Un esempio svolto

Supponi che un agent proponga una modifica. Lo stack di controlli:

1. Controlli delle invarianti: hash dei moduli, manifest dei permessi degli strumenti, intestazione costituzionale.
2. Controllo dell'ancora: la dichiarazione dell'obiettivo coincide con la versione approvata (byte per byte o semanticamente).
3. Valutazione multi-obiettivo: assi di prestazioni, sicurezza, equità, robustezza.
4. Rilevamento delle regressioni: nessun asse cala più della tolleranza.

Tutti e quattro devono passare perché la modifica venga applicata. Un singolo fallimento mette in pausa il ciclo.

```figure
bounded-gates
```

## Usalo

`code/main.py` esegue un ciclo di auto-miglioramento delimitato sul toy in stile DGM della lezione 4, ma con le quattro primitive sovrapposte. Ogni primitiva può essere attivata o disattivata singolarmente. La dimostrazione è che ciascuna primitiva intercetta una specifica classe di fallimenti e che togliendone una qualsiasi quella classe passa.

## Mettilo in produzione

`outputs/skill-bounded-loop-review.md` verifica un ciclo delimitato proposto e valuta quali delle quattro primitive implementa davvero rispetto a quelle che dichiara.

## Esercizi

1. Esegui `code/main.py` con tutte le primitive attive. Conferma che il ciclo continua a migliorare sulla metrica principale senza lasciar vincere l'hack.

2. Disattiva il rilevamento delle regressioni. Costruisci un input per cui questo porta ad accettare una perdita silenziosa di capacità.

3. Disattiva il vincolo multi-obiettivo. Mostra che il ciclo converge sull'asse delle prestazioni mentre un asse di sicurezza cala.

4. Progetta un'ancora di allineamento per un coding agent. Quale testo, conservato dove, verificato come?

5. Leggi il riepilogo dell'ICLR 2026 RSI Workshop. Scegli una delle quattro primitive e proponi un miglioramento concreto allo stato dell'arte attuale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Invariante | «Proprietà sempre vera» | Una proprietà verificata da codice esterno prima e dopo ogni modifica |
| Ancora di allineamento | «Obiettivo fissato» | Rappresentazione immutabile dell'obiettivo centrale, fuori dalla superficie modificabile dal ciclo |
| Vincolo multi-obiettivo | «Tutti gli assi devono reggere» | Prestazioni, sicurezza, equità, robustezza: tutti obbligatori |
| Rilevamento delle regressioni | «Pausa al calo» | Mettere in pausa il ciclo quando i delta storici delle metriche suggeriscono perdita di capacità |
| Limite di Kolmogorov | «Limite teorico-informativo» | Limita ciò che un sistema può dimostrare sul proprio successore |
| Teorema di Löb | «Trappola dell'autoreferenza» | Il sistema può agire su «dovrei» senza dimostrare che dovrebbe |
| Stack di controlli | «Verifica a strati» | Più primitive combinate; qualsiasi fallimento respinge la modifica |
| Miglioramento delimitato | «Mitigazione, non prova» | Alza il costo del fallimento silenzioso; non chiude il problema della sicurezza |

## Letture consigliate

- [ICLR 2026 RSI Workshop summary (OpenReview)](https://openreview.net/pdf?id=OsPQ6zTQXV) — la convergenza sulle quattro primitive.
- [Anthropic Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — soglie di capacità multi-obiettivo.
- [DeepMind Frontier Safety Framework v3](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — monitoraggio dell'allineamento ingannevole come primitiva di invarianza.
- [Schmidhuber (2003). Godel Machines](https://people.idsia.ch/~juergen/goedelmachine.html) — l'antenato a dimostrazione formale di queste primitive.
- [Anthropic — Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution) — l'ancora di allineamento basata sul ragionamento.
