# Modi di fallimento: perché gli agent si rompono

> MASFT (Berkeley, 2025) cataloga 14 modi di fallimento multi-agent in 3 categorie. La Taxonomy di Microsoft documenta come i fallimenti già noti dell'IA si amplifichino in contesti agentici. I dati sul campo del settore convergono su cinque modi ricorrenti: azioni allucinate, scope creep, errori a cascata, perdita di contesto, uso scorretto degli strumenti.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 05 (Self-Refine and CRITIC), Phase 14 · 24 (Observability)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare le tre categorie di fallimento di MASFT e almeno quattro modi specifici per ciascuna.
- Spiegare perché il fallimento agentico amplifica i modi di fallimento già noti dell'IA (bias, allucinazione).
- Descrivere i cinque modi ricorrenti nel settore e le loro mitigazioni.
- Implementare in stdlib un detector che etichetta le trace degli agent con etichette di modo di fallimento.

## Il problema

I team rilasciano agent che funzionano sul 90% delle trace. Il 10% di fallimenti non è rumore casuale: ricade in un piccolo numero di categorie ricorrenti. Una volta che sai nominarle, puoi monitorarle e correggerle.

## Il concetto

### MASFT (Berkeley, arXiv:2503.13657)

Multi-Agent System Failure Taxonomy. 14 modi di fallimento raggruppati in 3 categorie. Il Kappa di Cohen tra annotatori è 0.88: le categorie sono distinguibili in modo affidabile.

Tesi centrale: i fallimenti sono difetti fondamentali di progettazione dei sistemi multi-agent, non limiti degli LLM da correggere con modelli di base migliori.

### Microsoft Taxonomy of Failure Mode in Agentic AI Systems

- I fallimenti già noti dell'IA (bias, allucinazione, fuga di dati) si amplificano in contesti agentici.
- Dall'autonomia emergono nuovi fallimenti: azione non voluta su larga scala, uso scorretto degli strumenti, deriva della missione.
- Il whitepaper è il registro dei rischi per i prodotti agentici.

### Characterizing Faults in Agentic AI (arXiv:2603.06847)

- I fallimenti nascono da orchestrazione, evoluzione dello stato interno e interazione con l'ambiente.
- Non solo "codice sbagliato" o "output sbagliato del modello".

### LLM Agent Hallucinations Survey (arXiv:2509.18970)

Due manifestazioni principali:

1. **Instruction-following Deviation**: l'agent non segue il system prompt.
2. **Long-range Contextual Misuse**: l'agent dimentica o applica male il contesto dei turni precedenti.

Errori di sotto-intenzione: Omission (passo saltato), Redundancy (passo ripetuto), Disorder (passi fuori ordine).

### I cinque modi ricorrenti nel settore

Le analisi sul campo di Arize, Galileo e NimbleBrain del 2024-2026 convergono su:

1. **Azioni allucinate.** L'agent invoca uno strumento che non esiste o inventa gli argomenti.
2. **Scope creep.** L'agent estende il task oltre la richiesta dell'utente (crea PR in più, invia email in più).
3. **Errori a cascata.** Una chiamata sbagliata scatena effetti a valle. L'allucinazione di uno SKU fantasma scatena quattro chiamate API: un incidente su più sistemi.
4. **Perdita di contesto.** I task a lungo orizzonte dimenticano i vincoli dei primi turni.
5. **Uso scorretto degli strumenti.** Chiama lo strumento giusto con argomenti sbagliati, oppure lo strumento sbagliato.

La cascata è la più letale. Gli agent non sanno distinguere "ho fallito" da "il task è impossibile" e spesso allucinano un messaggio di successo davanti agli errori 400 per chiudere il ciclo.

### Mitigazione: gate a ogni passo

Gate di verifica automatica a ogni passo di una catena di ragionamento, che controllano l'ancoraggio fattuale rispetto allo stato dell'ambiente. In concreto:

- Classificatore di sicurezza per passo (Lezione 21).
- Validazione degli argomenti delle chiamate agli strumenti (Lezione 06).
- Controllo incrociato del contenuto recuperato rispetto a fatti noti (Lezione 05, CRITIC).
- Rilevare l'allucinazione di successo riesaminando lo stato (il file è stato davvero creato?).

### Dove va storto il monitoraggio dei fallimenti

- **Etichettare solo i crash.** La maggior parte dei fallimenti degli agent produce output dall'aspetto valido. Servono controlli a livello di contenuto.
- **Nessuna baseline.** Il rilevamento del drift richiede un ultimo stato noto come buono; senza, non puoi dire "sta peggiorando".
- **Troppi alert.** Ogni fallimento genera una pagina. Raggruppa e limita la frequenza.

```figure
failure-cascade
```

## Costruiscilo

`code/main.py` implementa in stdlib un tagger dei modi di fallimento:

- Un dataset sintetico di trace che copre i cinque modi.
- Funzioni di detector per modo (pattern di firma su chiamate agli strumenti, output, azioni ripetute).
- Un tagger che etichetta ogni trace e riporta la distribuzione dei modi.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: etichette per trace + distribuzione aggregata, una riproduzione economica di ciò che fa emergere il trace clustering di Phoenix.

## Usalo

- **Phoenix** per il clustering del drift in produzione (Lezione 24).
- **Langfuse** per session replay + annotazione.
- **Soluzione custom** per firme specifiche del dominio che la tua piattaforma di observability non sa rilevare.

## Mettilo in produzione

`outputs/skill-failure-detector.md` genera detector dei modi di fallimento su misura per il tuo dominio, collegati a un trace store.

## Esercizi

1. Aggiungi un detector per la "allucinazione di successo": l'agent restituisce successo ma lo stato di destinazione è invariato.
2. Etichetta 100 trace reali di un prodotto che hai costruito. Quale modo domina? Quanto costa correggerlo?
3. Implementa una metrica di "raggio della cascata": dato un fallimento al passo N, quanti passi a valle ha coinvolto?
4. Leggi i 14 modi di fallimento di MASFT. Scegline tre che si applicano al tuo prodotto. Scrivi i detector.
5. Collega un detector a un job di CI: fai fallire la build se >=5% delle trace riporta un modo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| MASFT | "Tassonomia dei fallimenti multi-agent" | Categorizzazione di Berkeley in 14 modi |
| Errore a cascata | "Fallimento a onda" | Un errore iniziale si propaga attraverso N passi |
| Perdita di contesto | "Ha dimenticato il vincolo" | Un turno a lungo orizzonte perde fatti dei primi turni |
| Uso scorretto degli strumenti | "Strumento sbagliato / argomenti sbagliati" | Chiamata valida, invocazione sbagliata |
| Allucinazione di successo | "Completamento finto" | L'agent dichiara successo su un 400; lo stato non cambia |
| Scope creep | "Eccesso di zelo" | L'agent fa più di quanto richiesto |
| Instruction-following deviation | "Disobbedienza" | Ignora il system prompt o un vincolo dell'utente |
| Errori di sotto-intenzione | "Bug del piano" | Omissione, ridondanza, disordine nell'esecuzione del piano |

## Letture consigliate

- [Cemri et al., MASFT (arXiv:2503.13657)](https://arxiv.org/abs/2503.13657) — 14 modi di fallimento, 3 categorie
- [Microsoft, Taxonomy of Failure Mode in Agentic AI Systems](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/final/en-us/microsoft-brand/documents/Taxonomy-of-Failure-Mode-in-Agentic-AI-Systems-Whitepaper.pdf) — registro dei rischi
- [Arize Phoenix](https://docs.arize.com/phoenix) — clustering del drift in pratica
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — quando i pattern più semplici evitano del tutto certi modi
