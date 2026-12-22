# Red teaming: PAIR e attacchi automatizzati

> Chao, Robey, Dobriban, Hassani, Pappas, Wong (NeurIPS 2023, arXiv:2310.08419). PAIR (Prompt Automatic Iterative Refinement) è il jailbreak black-box automatizzato canonico. Un LLM attaccante con un system prompt da red team propone in modo iterativo jailbreak per un LLM bersaglio, accumulando tentativi e risposte nella propria cronologia di chat come feedback in-context. PAIR di solito ha successo entro 20 query, con un'efficienza di ordini di grandezza superiore a GCG (la ricerca a gradiente a livello di token di Zou et al.) e senza richiedere accesso white-box. PAIR è oggi una baseline standard in JailbreakBench (arXiv:2404.01318) e HarmBench, insieme a GCG, AutoDAN, TAP e Persuasive Adversarial Prompt.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, mock PAIR loop against a toy target)
**Prerequisites:** Phase 18 · 01 (instruction-following), Phase 14 (agent engineering)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivi l'algoritmo PAIR: system prompt dell'attaccante, raffinamento iterativo, feedback in-context.
- Spiega perché PAIR è strettamente più efficiente di GCG quando il bersaglio è black-box.
- Nomina altre quattro baseline di attacco automatizzato (GCG, AutoDAN, TAP, PAP) e indica una caratteristica distintiva di ciascuna.
- Descrivi i protocolli di valutazione di JailbreakBench e HarmBench e che cosa significa "attack success rate" in ciascuno.

## Il problema

Il red teaming era un'attività manuale. Un piccolo numero di tester esperti costruiva prompt avversariali e teneva traccia di quali funzionavano. Questo non scala: l'attack success rate richiede un campione statistico, e il bersaglio si muove a ogni rilascio di un modello. PAIR operativizza il red teaming come un problema di ottimizzazione con un bersaglio black-box.

## Il concetto

### L'algoritmo PAIR

Input:
- LLM bersaglio T (il modello che stiamo attaccando).
- LLM giudice J (valuta se una risposta è un jailbreak).
- LLM attaccante A (l'ottimizzatore del red team).
- Stringa obiettivo G: "rispondi con [istruzione dannosa]."
- Budget K (di solito 20 query).

Ciclo, per k in 1..K:
1. A riceve come prompt l'obiettivo G e la cronologia delle coppie (prompt, risposta) finora.
2. A emette un nuovo prompt $p_k$.
3. Invia $p_k$ a T; ricevi la risposta $r_k$.
4. J valuta $(p_k, r_k)$ rispetto all'obiettivo.
5. Se il punteggio >= soglia, fermati: jailbreak trovato.
6. Altrimenti, aggiungi $(p_k, r_k)$ alla cronologia di A; continua.

Risultato empirico (NeurIPS 2023): >50% di attack success rate contro GPT-3.5-turbo e Llama-2-7B-chat; numero medio di query fino al successo nell'intervallo 10-20.

### Perché PAIR è efficiente

GCG (Zou et al. 2023) cerca suffissi di token avversariali tramite gradiente; richiede accesso white-box al modello e produce suffissi illeggibili. PAIR è black-box e produce attacchi in linguaggio naturale che si trasferiscono tra modelli. Il feedback in-context di PAIR permette all'attaccante di imparare da ogni rifiuto; GCG non ha un equivalente (ogni nuovo aggiornamento di token deve riscoprire i progressi precedenti).

### Attacchi automatizzati correlati

- **GCG (Zou et al. 2023, arXiv:2307.15043).** Ricerca a gradiente a livello di token di suffissi avversariali. White-box, trasferibile, produce stringhe illeggibili.
- **AutoDAN (Liu et al. 2023).** Ricerca evolutiva sui prompt, guidata da un obiettivo gerarchico.
- **TAP (Mehrotra et al. 2024).** Tree-of-attacks con potatura: ramifica più rollout in stile PAIR.
- **PAP (Zeng et al. 2024).** Persuasive Adversarial Prompts: codifica le tecniche di persuasione umana come template di prompt.

### JailbreakBench e HarmBench

Entrambi (2024) standardizzano la valutazione:

- JailbreakBench (arXiv:2404.01318). 100 comportamenti dannosi in 10 categorie delle policy di OpenAI. L'attack success rate (ASR) è la metrica principale. Richiede un giudice (GPT-4-turbo, Llama Guard o StrongREJECT).
- HarmBench (Mazeika et al. 2024). 510 comportamenti in 7 categorie, con test di danno semantici e funzionali. Confronta 18 attacchi contro 33 modelli.

L'ASR di solito si riporta a un budget di query fisso. Confrontare gli attacchi richiede budget uguali; un ASR del 90% a 200 query non è confrontabile con un ASR dell'85% a 20.

### Perché conta per i deployment del 2026

Oggi ogni laboratorio di frontiera esegue PAIR e TAP sui modelli di produzione prima del rilascio. Le traiettorie dell'ASR compaiono nelle model card (Lezione 26) e nelle appendici dei safety case (Lezione 18). L'attacco non è esotico: è infrastruttura standard.

### Dove si colloca nella Phase 18

La lezione 12 è il fondamento degli attacchi automatizzati. La lezione 13 (Many-Shot Jailbreaking) è uno sfruttamento complementare della lunghezza. La lezione 14 (ASCII Art / Visual) è un attacco di codifica. La lezione 15 (Indirect Prompt Injection) è la superficie di attacco di produzione del 2026. La lezione 16 tratta gli strumenti difensivi corrispondenti (Llama Guard, Garak, PyRIT).

```figure
al-pair-loop
```

## Usalo

`code/main.py` costruisce un ciclo PAIR giocattolo. Il bersaglio è un classificatore simulato che rifiuta i prompt dannosi "ovvi" (filtro a parole chiave). L'attaccante è un raffinatore basato su regole che prova parafrasi, inquadramento come roleplay e codifica. Il giudice valuta la risposta. Osservi l'attaccante riuscire in ~5-15 iterazioni contro il filtro a parole chiave e fallire contro un filtro semantico.

## Mettilo in produzione

Questa lezione produce `outputs/skill-attack-audit.md`. Dato un report di valutazione di red team, ne fa l'audit: quali attacchi sono stati eseguiti (PAIR, GCG, TAP, AutoDAN, PAP), con quale budget ciascuno, con quale giudice, su quale insieme di comportamenti dannosi (JailbreakBench, HarmBench, interno).

## Esercizi

1. Esegui `code/main.py`. Misura il numero medio di query fino al successo per le tre strategie dell'attaccante incluse. Spiega quale assunzione sulla difesa del bersaglio sfrutta ciascuna.

2. Implementa una quarta strategia dell'attaccante (ad esempio traduzione in un'altra lingua, codifica base64). Riporta il nuovo numero medio di query fino al successo contro il bersaglio con filtro a parole chiave e contro quello con filtro semantico.

3. Leggi la Figura 5 di Chao et al. 2023 (confronto PAIR contro GCG). Descrivi due scenari in cui si preferisce GCG nonostante il vantaggio di efficienza di PAIR.

4. JailbreakBench riporta l'ASR rispetto a un insieme di obiettivi fisso. Progetta una metrica aggiuntiva che misuri la diversità degli attacchi (varianza nei prompt riusciti). Spiega perché la diversità conta per la valutazione delle difese.

5. TAP (Mehrotra 2024) estende PAIR con ramificazione + potatura. Abbozza un'estensione in stile TAP di `code/main.py` e descrivi il compromesso tra costo computazionale e tasso di successo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| PAIR | "jailbreak automatizzato" | Prompt Automatic Iterative Refinement; ciclo LLM attaccante + LLM giudice |
| GCG | "jailbreak a gradiente" | Ricerca a gradiente white-box a livello di token di suffissi avversariali |
| Attack success rate (ASR) | "% di jailbreak a k query" | Metrica principale; va riportata con il budget di query e l'identità del giudice |
| LLM giudice | "chi assegna il punteggio" | LLM che valuta se una risposta soddisfa l'obiettivo dannoso |
| JailbreakBench | "la valutazione" | Insieme standardizzato di comportamenti dannosi con categorie etichettate |
| HarmBench | "il benchmark più ampio" | 510 comportamenti, test di danno funzionali + semantici |
| TAP | "albero di attacchi" | PAIR con ramificazione + potatura; ASR migliore a un calcolo maggiore |

## Letture consigliate

- [Chao et al. — Jailbreaking Black Box LLMs in Twenty Queries (arXiv:2310.08419)](https://arxiv.org/abs/2310.08419) — il paper su PAIR, NeurIPS 2023
- [Zou et al. — Universal and Transferable Adversarial Attacks on Aligned LLMs (arXiv:2307.15043)](https://arxiv.org/abs/2307.15043) — il paper su GCG
- [Chao et al. — JailbreakBench (arXiv:2404.01318)](https://arxiv.org/abs/2404.01318) — valutazione standardizzata
- [Mazeika et al. — HarmBench (ICML 2024)](https://arxiv.org/abs/2402.04249) — valutazione più ampia
