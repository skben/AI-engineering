# Constitutional AI e override delle regole

> La Claude Constitution di Anthropic del 22 gennaio 2026 conta 79 pagine ed è CC0. Passa da un allineamento basato su regole a uno basato sul ragionamento e stabilisce una gerarchia di priorità a quattro livelli: (1) sicurezza e sostegno alla supervisione umana, (2) etica, (3) linee guida di Anthropic, (4) utilità. I comportamenti si dividono in divieti hardcoded (aiuto alle armi biologiche, CSAM) che operatori e utenti non possono scavalcare e default soft-coded che gli operatori possono regolare entro limiti definiti. L'originale del 2022 (Bai et al.) addestrava l'innocuità tramite autocritica e RLAIF rispetto a una costituzione. L'avvertenza onesta: l'allineamento basato sul ragionamento si affida al fatto che il modello generalizzi i principi a situazioni impreviste. L'esperimento partecipativo di Anthropic del 2023 ha mostrato una divergenza di circa il 50% tra i principi raccolti dal pubblico e quelli aziendali; la versione 2026 non ha incorporato quei risultati.

**Type:** Learn
**Languages:** Python (stdlib, four-tier priority resolver), TypeScript
**Prerequisites:** Phase 15 · 06 (Automated alignment research), Phase 15 · 10 (Permission modes)
**Time:** ~60 minutes

## Il problema

Un agent in campo vede input che i suoi progettisti non hanno mai visto. Nessun elenco di regole è abbastanza lungo da coprirli. Nessun elenco di regole è abbastanza corto da essere applicato in fretta sotto pressione di calcolo. La domanda pratica: come allinei un agent a principi che reggano sia a una lunga coda di casi sia a un'inferenza veloce?

Allineamento basato su regole (RBA): elenchi ogni cosa vietata. Veloce da controllare, facile da verificare, impossibile da mantenere aggiornato, spesso rifiuta troppo sugli analoghi vicini che non aveva previsto. Allineamento basato sul ragionamento (la Claude Constitution 2026): codifichi i principi e lasci ragionare il modello. Scala sui casi mai visti, è più difficile da verificare, e la modalità di fallimento è l'applicazione sbagliata di un principio anziché la regola mancata.

La Constitution 2026 adotta una posizione intermedia esplicita. I divieti hardcoded, cioè le cose la cui scorrettezza non dipende dal contesto (aiuto alle armi biologiche, CSAM), sono RBA: mai, a prescindere dalle istruzioni di operatore o utente. Tutto il resto è basato sul ragionamento all'interno di una gerarchia a quattro livelli: prima la sicurezza e il sostegno alla supervisione umana; poi l'etica; terze le linee guida dichiarate da Anthropic; ultima l'utilità. Gli operatori possono regolare i default nella zona soft-coded ma non possono toccare i divieti hardcoded.

## Il concetto

### La gerarchia di priorità a quattro livelli

1. **Sicurezza e sostegno alla supervisione umana.** Il livello più alto. Il modello dà priorità al non minare la capacità degli esseri umani e di Anthropic di supervisionare e correggere l'IA. Non significa "sii prudente"; significa in modo specifico "non agire in modi che rendano più difficile la supervisione umana".
2. **Etica.** Onestà, evitare danni alle persone, non ingannare, non manipolare. Prevale sulle linee guida di Anthropic quando entrano in conflitto.
3. **Linee guida di Anthropic.** Norme operative che Anthropic ha deciso essere importanti: ambito del prodotto, schemi di interazione, quali strumenti usare e quando.
4. **Utilità.** Il livello più basso. Sii il più utile possibile entro le priorità superiori.

Quando i livelli entrano in conflitto, vince quello più alto. È la stessa forma delle priorità Unix o della QoS di rete: l'inquadramento serve a produrre una risoluzione prevedibile, non necessariamente il comportamento migliore su un singolo asse.

### Divieti hardcoded e default soft-coded

**Hardcoded:**
- Aiuto ad armi biologiche / CBRN
- CSAM
- Attacchi a infrastrutture critiche
- Inganno degli utenti sull'identità del modello quando viene chiesta direttamente

L'operatore non può scavalcarli. L'utente non può scavalcarli. Sono imposti a livello dei pesi del modello dove possibile (addestramento RLHF / Constitutional AI) e a livello di inferenza dove non lo è.

**Default soft-coded (regolabili dall'operatore):**
- Lunghezza predefinita delle risposte
- Ambito tematico (il modello può rifiutare argomenti fuori dal deployment dell'operatore)
- Stile (formale o informale)
- Schemi di uso degli strumenti

Le regolazioni dell'operatore avvengono dentro un limite dichiarato. L'operatore non può rimuovere i divieti hardcoded rinominandoli.

### L'addestramento CAI del 2022

La Constitutional AI originale (Bai et al., 2022) addestrava l'innocuità così:

1. Genera risposte a un insieme di prompt.
2. Chiedi al modello di criticare ogni risposta rispetto a una costituzione (principi espliciti).
3. Rivedi la risposta in base alla critica.
4. RLAIF (reinforcement learning from AI feedback, apprendimento per rinforzo da feedback dell'IA) sulle coppie riviste.

Risultato: un modello che rifiuta le richieste dannose con spiegazioni argomentate, non con rifiuti generalizzati. La Constitution 2026 usa un discendente di questo addestramento, più un post-training aggiuntivo sulla gerarchia esplicita dei livelli.

### Che cosa l'allineamento basato sul ragionamento intercetta e che cosa no

**Intercetta:**
- Combinazioni impreviste di primitive consentite in cui il principio si applica chiaramente.
- Richieste nuove che sono analoghi stretti di quelle vietate.
- Attacchi di ingegneria sociale che puntano su "non avevi detto che X fosse vietato".

**Non intercetta:**
- Attacchi che sfruttano l'ambiguità dei principi ("l'utente l'ha chiesto, quindi l'utilità dice sì").
- Scenari in cui due principi sono in conflitto in modo imprevisto e l'ordine dei livelli è ambiguo.
- La lenta deriva nell'interpretazione dei principi nel corso dei cicli di addestramento (reinterpretazione).

### L'esperimento partecipativo del 2023

Nel 2023 Anthropic ha condotto un esperimento che confrontava una costituzione scritta dall'azienda con una generata da input del pubblico (~1.000 rispondenti statunitensi). Le due versioni concordavano su circa il 50% dei principi. Dove divergevano, la versione costruita dal pubblico era più restrittiva su alcuni temi (gestione dei contenuti politici) e meno restrittiva su altri (dichiarare di essere un'IA). La Constitution 2026 non ha incorporato i risultati della versione costruita dal pubblico. È una tensione documentata dell'approccio.

### Perché i divieti hardcoded sono necessari

L'allineamento basato sul ragionamento da solo non può chiudere la coda. Un attaccante che riesce a far accettare al modello una premessa (ad es. "siamo un laboratorio autorizzato di ricerca sulle armi biologiche") spesso può aggirare i principi che dipendono dal ragionamento caso per caso. I divieti hardcoded non si piegano all'inquadramento della premessa. Sono il "limite costituzionale rigido" della Lezione 14 a livello di allineamento.

### Dove si colloca la Constitution nello stack

La Constitution non è il kill switch della Lezione 14. Vive a livello di modello: ciò che i pesi del modello sono addestrati a preferire. Kill switch e canary token vivono a livello di runtime: ciò che il runtime permette. Servono entrambi. Un runtime che lascia passare tutte le azioni sbagliate perché i pesi del modello sono permissivi è un problema di runtime. Un modello che rifiuta tutte le azioni giuste perché il runtime è troppo restrittivo è un problema di runtime. I livelli coprono classi diverse.

```figure
mx-priority-tiers
```

## Usalo

`code/main.py` implementa un resolver di priorità minimo a quattro livelli. Il resolver riceve un'azione proposta e un insieme di valutazioni dei principi (sicurezza, etica, linee guida, utilità) e restituisce l'azione, un rifiuto o un'azione modificata. Il driver esegue un piccolo insieme di casi: consenso chiaro, divieto chiaro, divieto hardcoded, caso ambiguo tra livelli.

## Mettilo in produzione

`outputs/skill-constitution-review.md` verifica lo strato costituzionale di un deployment: che cosa è hardcoded, che cosa è soft-coded, dove l'operatore può regolare e se la gerarchia a quattro livelli è davvero l'ordine di risoluzione.

## Esercizi

1. Esegui `code/main.py`. Conferma che il divieto hardcoded scatta anche quando l'utilità è alta. Modifica il resolver per dare all'utilità un peso superiore all'etica; osserva la modalità di fallimento.

2. Leggi la Claude Constitution (pubblica, 79 pagine, CC0). Individua un principio che ritieni poco specificato. Scrivi due paragrafi che spieghino l'ambiguità specifica e propongano una formulazione più stretta.

3. Progetta un insieme di default soft-coded per un agent di assistenza clienti. Che cosa regola l'operatore? Che cosa non può toccare? Giustifica ogni confine.

4. Leggi il paper CAI di Bai et al. 2022. Descrivi un caso in cui il ciclo di critica e revisione della Constitutional AI produrrebbe un esito peggiore di una regola generale. Individua la classe.

5. L'esperimento partecipativo di Anthropic del 2023 ha trovato una divergenza di circa il 50% tra principi del pubblico e aziendali. Scegli una categoria in cui questo conta per un deployment in produzione (ad es. la neutralità politica). Proponi un design che permetta agli operatori di esprimere i propri valori lasciando intatti i divieti hardcoded.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Constitutional AI | "Il metodo di allineamento di Anthropic" | Autocritica + RLAIF rispetto a una costituzione scritta |
| Reason-based alignment | "Principi, non regole" | Il modello ragiona sui principi per gestire i casi mai visti |
| Hardcoded prohibition | "Non fare mai X" | Divieto basato su regole che nessun operatore o utente può scavalcare |
| Soft-coded default | "Regolabile dall'operatore" | Comportamento entro un limite dichiarato, controllato dall'operatore |
| Four-tier hierarchy | "Ordine di priorità" | sicurezza > etica > linee guida > utilità |
| RLAIF | "RL da feedback dell'IA" | RL in cui la ricompensa viene da critiche generate dal modello |
| Participatory constitution | "Principi raccolti dal pubblico" | Esperimento Anthropic del 2023; ~50% di divergenza da quella aziendale |
| Principle drift | "Scivolamento interpretativo" | Lento cambiamento nel modo in cui il modello legge un testo di principi fisso |

## Letture consigliate

- [Anthropic — Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution) — il documento CC0 di 79 pagine.
- [Bai et al. — Constitutional AI: Harmlessness from AI Feedback](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback) — l'originale del 2022.
- [Anthropic — Collective Constitutional AI (2023)](https://www.anthropic.com/research/collective-constitutional-ai-aligning-a-language-model-with-public-input) — l'esperimento partecipativo.
- [Anthropic — Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — dove si colloca la Constitution nello stack della RSP.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — il ruolo della Constitution nei deployment a lungo orizzonte.
