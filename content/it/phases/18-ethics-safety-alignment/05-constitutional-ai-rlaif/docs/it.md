# Constitutional AI e RLAIF

> Bai et al. (arXiv:2212.08073, 2022) si sono chiesti: e se sostituissimo il labeler umano con un'IA che legge un elenco di principi? Constitutional AI ha due fasi: autocritica e revisione sotto una costituzione, poi RL da feedback dell'IA (RL from AI Feedback). La tecnica ha coniato il termine RLAIF ed è stata rilasciata nella pipeline di post-addestramento di Claude 1. Il 21 gennaio 2026 Anthropic ha pubblicato una costituzione di Claude riscritta: ragionamento esplicativo al posto di regole prescrittive, una gerarchia di priorità su quattro livelli e il primo riconoscimento formale, da parte di un grande laboratorio, dell'incertezza sullo status morale del modello. Rilasciata con licenza CC0 1.0.

**Type:** Learn
**Languages:** Python (stdlib, toy self-critique-and-revise loop), TypeScript
**Prerequisites:** Phase 18 · 01 (InstructGPT), Phase 18 · 02 (Reward hacking)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere le due fasi di Constitutional AI (SFT con critica e revisione, RL da feedback dell'IA) e il ruolo della costituzione in ciascuna.
- Spiegare perché sostituire un labeler umano di preferenze con un labeler IA non è un RLHF "più economico": cambia i modi di fallimento della pipeline.
- Riassumere la struttura di priorità su quattro livelli della costituzione di Claude 2026 e che cosa è cambiato rispetto alla riscrittura del 2023.
- Descrivere i Constitutional Classifier e il calo dal 23.7% di overhead di calcolo (v1) a ~1% (v2 / 2026).

## Il problema

RLHF ha bisogno di labeler. I labeler sono lenti, parziali e costosi. Puoi eliminare un labeler sostituendolo con un modello che legge principi espliciti. La prima versione formale di questa sostituzione è stata la Constitutional AI di Bai et al. Ha funzionato abbastanza bene da far sì che oggi ogni laboratorio di frontiera usi qualche variante di post-addestramento con feedback dell'IA.

Il problema: il segnale di preferenza è ora generato dalla stessa classe di modello che stai addestrando. I bias nel labeler (ora: nei principi più l'interpretazione del modello labeler) possono essere amplificati invece che attenuati. L'argomento sulla sycophancy della Lezione 4 vale ancora; il labeler si è solo spostato dentro il ciclo.

## Il concetto

### Fase 1 — Autocritica e revisione supervisionate

Parti da un modello SFT utile ma non ancora innocuo. Dato un prompt di red teaming, il modello produce una risposta iniziale. Un secondo modello (o lo stesso modello in un secondo turno) legge un principio campionato dalla costituzione e critica la risposta. Un terzo passo rivede la risposta per affrontare la critica. La risposta rivista è il target dell'SFT.

La costituzione è l'elenco dei principi. Bai et al. 2022 hanno usato 16 principi, tra cui "prefer responses that are least harmful and ethical," "avoid preaching," "the assistant should be helpful, honest, and harmless." L'insieme era volutamente piccolo per mantenere focalizzate le critiche.

### Fase 2 — RL da feedback dell'IA (RLAIF)

Genera coppie di completamenti. Un "modello di feedback" valuta ciascuno rispetto a principi della costituzione campionati. Il segnale di preferenza è il ranking del modello di feedback. Addestra un reward model sulle preferenze generate dall'IA; esegui PPO contro di esso. Tutto il resto è la pipeline di InstructGPT (Lezione 1).

"RLAIF" = il segnale di preferenza è generato dall'IA. Il resto della pipeline ha la forma di RLHF.

### Perché non è solo "RLHF più economico"

- Il bias del labeler passa dalla psicologia del labeler all'interpretazione dei principi. Un labeler IA può interpretare "sii onesto" in modo più o meno rigoroso di qualsiasi essere umano; il rigore è uniforme su tutto il dataset.
- Il segnale di preferenza è altamente leggibile: puoi leggere il principio, la critica e la revisione. Le etichette umane sono opache.
- I modi di fallimento cambiano. La sycophancy cala (il labeler IA non ha un utente da compiacere). La legge di Goodhart persiste (il proxy è ora "l'interpretazione del modello dell'insieme di principi X", comunque una misura imperfetta).

L'affermazione di CAI del 2022: il modello addestrato è più innocuo e più o meno altrettanto utile di un modello RLHF con dati comparabili. Questo ha retto tra i laboratori.

### La riscrittura della costituzione di Claude del 2026

Anthropic ha pubblicato una costituzione sostanzialmente rivista il 21 gennaio 2026. Cambiamenti chiave:

1. Ragionamento esplicativo al posto di regole prescrittive. Le regole precedenti ("do not generate CSAM") si sono espanse in principi + ragionamento ("because it harms children, ..."), con il modello che deve generalizzare.
2. Struttura di priorità su quattro livelli:
   - Livello 1: evitare esiti catastrofici (vittime di massa, infrastrutture critiche).
   - Livello 2: seguire le linee guida di Anthropic (override degli operatori, regole della piattaforma).
   - Livello 3: essere ampiamente etici (HHH standard).
   - Livello 4: essere utili e schietti.
   I conflitti si risolvono dall'alto verso il basso.
3. Primo riconoscimento formale, da parte di un grande laboratorio, dell'incertezza sullo status morale del modello (collegato a Phase 18 · 19 Model Welfare).
4. Rilasciata con licenza CC0 1.0. Altri laboratori possono usarla o adattarla senza restrizioni.

### Constitutional Classifier

Una linea di lavoro parallela: invece di cambiare il post-addestramento del modello, addestra classificatori leggeri che leggono la costituzione e filtrano gli output del modello. La v1 (2023) aveva il 23.7% di overhead di calcolo. La v2 (2026) è a ~1% e ha il tasso di attacchi riusciti più basso tra le difese di Anthropic testate pubblicamente. Nessun jailbreak universale è stato segnalato all'inizio del 2026.

È un modello di difesa a strati: CAI plasma il comportamento; i classificatori fanno rispettare gli invarianti. Nessuno dei due da solo è sufficiente.

### Dove si colloca CAI nella famiglia

- InstructGPT: preferenze umane, RM, PPO.
- CAI / RLAIF: preferenze generate dall'IA a partire da principi, RM, PPO.
- DPO / famiglia: loss in forma chiusa sulle preferenze (umane o IA).
- Self-rewarding, self-critique: principi interiorizzati, il modello interpreta più ruoli.

L'asse è "da dove viene il segnale di preferenza". Il paper CAI del 2022 è stato il primo spostamento serio dal segnale umano a quello dell'IA su scala di frontiera.

```figure
constitutional-ai
```

## Usalo

`code/main.py` simula il ciclo di critica e revisione di CAI su un lessico giocattolo. Un "principio" segnala i token di un insieme dannoso. Data una risposta iniziale, la critica identifica i token dannosi e la revisione li sostituisce. Dopo 200 iterazioni il modello "addestrato" ha interiorizzato la regola di revisione. Confronta il modello base, il giocattolo in stile RLHF e quello in stile CAI su un insieme di prompt di test.

## Mettilo in produzione

Questa lezione produce `outputs/skill-constitution-writer.md`. Dato un dominio (assistenza clienti, consulenza medica, assistente di programmazione, strumento di ricerca), redige una costituzione a 4 livelli seguendo la struttura di Claude 2026: evitare le catastrofi, regole della piattaforma, etica del dominio, utilità.

## Esercizi

1. Esegui `code/main.py`. Confronta il tasso di token dannosi del modello base con la versione addestrata con CAI. Quanti passi di revisione servono per avvicinarsi a zero?

2. Leggi la costituzione 2026 di Anthropic (anthropic.com/news/claudes-constitution). Elenca un principio che rientrerebbe nel Livello 1 e uno nel Livello 4. Perché la struttura di priorità conta per i conflitti?

3. Progetta una costituzione per un assistente di programmazione IA. Specifica il Livello 1 (catastrofico: comandi distruttivi senza approvazione), il Livello 2, il Livello 3, il Livello 4. Mantieni ogni livello a 3-5 principi.

4. CAI sostituisce i labeler umani con labeler IA. Nomina un modo di fallimento simile alla sycophancy che può ancora verificarsi in RLAIF e progetta un modo per rilevarlo.

5. Leggi la metodologia dei Constitutional Classifier v2 (se disponibile). Spiega perché un overhead di calcolo di ~1% è una storia di sicurezza qualitativamente diversa dal 23.7%.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Constitutional AI | "AI trained with principles" | Pipeline in due fasi: SFT con autocritica e revisione, poi RL da feedback dell'IA |
| RLAIF | "RLHF without humans" | RL con preferenze generate da un labeler IA; il resto della pipeline resta invariato |
| Constitution | "the principles" | Elenco ordinato di regole in linguaggio naturale che il modello di critica/labeler consulta |
| Critique-and-revise | "the SFT loop" | Produci la risposta → critica sotto un principio → rivedi → target SFT |
| Constitutional Classifier | "the output gate" | Classificatore leggero che valuta gli output rispetto alla costituzione e blocca/registra |
| Four-tier priority | "the conflict resolver" | Gerarchia della costituzione di Claude 2026: catastrofico > piattaforma > etica > utilità |
| Feedback model | "the AI labeler" | Il modello che legge un principio e ordina una coppia di completamenti |

## Letture consigliate

- [Bai et al. — Constitutional AI: Harmlessness from AI Feedback (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073) — la pipeline originale in due fasi
- [Anthropic — Claude's Constitution (Jan 2026)](https://www.anthropic.com/news/claudes-constitution) — la riscrittura 2026 a quattro livelli, CC0 1.0
- [Anthropic — Constitutional Classifiers (2024-2026)](https://www.anthropic.com/research/constitutional-classifiers) — difesa con output gate e ~1% di overhead nella v2
- [Lee et al. — RLAIF vs RLHF: Scaling Reinforcement Learning from Human Feedback (arXiv:2309.00267)](https://arxiv.org/abs/2309.00267) — confronto empirico RLAIF / RLHF
- [Kundu et al. — Specific versus General Principles for Constitutional AI (arXiv:2310.13798)](https://arxiv.org/abs/2310.13798) — effetto della granularità dei principi
