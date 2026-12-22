# Modelli omni: Qwen2.5-Omni e la separazione Thinker-Talker

> La demo di prodotto di GPT-4o del maggio 2024 è stata dirompente non per il modello sottostante ma per la forma del prodotto: un'interfaccia vocale in cui parli, il modello vede ciò che vede la fotocamera e ti risponde a voce in meno di 250ms. L'ecosistema open ha passato il resto del 2024 e il 2025 a rincorrere quell'esperienza di prodotto. Qwen2.5-Omni (marzo 2025) è il design open di riferimento: un Thinker (un grande transformer che genera testo) più un Talker (un transformer parallelo che genera parlato), collegati da token vocali in streaming. Mini-Omni l'ha semplificato, Moshi ne ha eguagliato la latenza, GLM-4-Voice l'ha esteso al cinese. Questa lezione analizza l'architettura Thinker-Talker e il budget di latenza che rende possibile il dialogo in tempo reale in streaming.

**Type:** Build
**Languages:** Python (stdlib, streaming pipeline latency simulator + VAD loop), TypeScript
**Prerequisites:** Phase 12 · 19 (audio-LLMs), Phase 12 · 16 (any-to-any)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Dividere la pipeline di inferenza in Thinker (ragionamento testuale) e Talker (sintesi vocale) e spiegare perché lo streaming parallelo funziona.
- Calcolare il budget del time-to-first-audio-byte (TTFAB) per un'interazione conversazionale, componente per componente.
- Descrivere la codifica posizionale allineata nel tempo di TMRoPE tra visione, audio e testo all'interno del Thinker.
- Nominare i due schemi conversazionali in tempo reale, half-duplex e full-duplex, e spiegare come l'alternanza dei turni basata sul VAD gestisce il passaggio di turno nell'half-duplex.

## Il problema

Un assistente vocale in tempo reale deve fare molte cose, e in fretta:

1. Ascoltare l'utente. Tokenizzazione del parlato in tempo reale, rilevamento dell'attività vocale (VAD) per capire quando ha finito di parlare.
2. Facoltativamente, vedere. Input dalla fotocamera a 2-4 FPS, inviato in streaming al Thinker insieme all'audio.
3. Pensare. Comporre una risposta condizionata sulla cronologia della conversazione.
4. Parlare. Sintetizzare i token audio, decodificarli in forma d'onda, trasmetterli in streaming agli altoparlanti dell'utente.

Ogni passo aggiunge latenza. Per sembrare una conversazione serve un round-trip totale < 500ms: sotto quella soglia l'utente smette di notare il ritardo. GPT-4o dichiara ~250ms. Moshi ~160ms. Qwen2.5-Omni ~350-500ms.

Ogni componente deve lavorare in streaming. Niente può seguire lo schema "metti tutto in batch e poi decodifica".

## Il concetto

### Thinker e Talker

La scomposizione di Qwen2.5-Omni:

- Thinker: un transformer da 7B-80B che genera testo. Consuma token di testo + immagine + audio interlacciati. Produce token di testo che rappresentano cosa dire.
- Talker: un transformer più piccolo che genera parlato (200M-1B). Consuma i token di testo in uscita dal Thinker più i token di contesto vocale recenti. Produce token vocali discreti (indici residual-VQ).
- Decoder vocale: un decoder di forma d'onda in streaming (famiglia SNAC, MoVQGAN) che trasforma in tempo reale i token vocali in campioni audio.

La separazione conta. Il Thinker deve essere grande per ragionare bene. Il Talker può essere piccolo perché il suo compito è locale: convertire testo in token vocali. Un Talker più grande non è più espressivo, è solo più lento.

Eseguirli entrambi in parallelo:

1. Il Thinker emette il token di testo $t_i$.
2. Il Talker consuma $t_i$ (in streaming) ed emette i token vocali $s_i, s_{i+1}, \ldots, s_{i+k}$.
3. Il decoder vocale consuma i token vocali man mano che arrivano ed emette campioni audio.
4. Quando il Thinker arriva al token di testo $t_{i+3}$, il Talker ha già trasmesso in streaming l'audio per $t_0, \ldots, t_{i+2}$.

### TMRoPE: posizioni multimodali allineate nel tempo

Il Thinker deve integrare frame di immagine (che arrivano, per esempio, a 4 FPS), frame audio (che arrivano a 50 frame al secondo) e il testo della cronologia della conversazione. Un ordine di sequenza ingenuo (tutte le immagini, poi tutto l'audio, poi il testo) perde l'allineamento temporale.

TMRoPE assegna timestamp assoluti a ogni token. Token visivo a t=2.3s. Token audio a t=2.32s. Token di testo dell'utente "stop" a t=2.35s. RoPE ruota l'attenzione in base al timestamp; il modello li vede come temporalmente concomitanti.

È l'infrastruttura che permette a "ha salutato con la mano mentre diceva ciao" di funzionare: il modello vede il frame video e l'audio nello stesso momento concettuale.

### Sintesi vocale in streaming

I token vocali devono arrivare in streaming. Mini-Omni (Xie & Wu, 2024) ha introdotto l'idea "language models can hear, talk while thinking in streaming": i token in uscita dal Thinker e quelli in uscita dal Talker si interlacciano nella stessa sequenza. Il Talker parte non appena il Thinker conferma il token di testo successivo. Nessun confine di batch.

Moshi (Défossez et al., ottobre 2024) è l'implementazione open più veloce. 160ms di TTFAB su una singola A100. Architettura: un singolo transformer da 7B che emette token di testo e token vocali in posizioni alternate, con un "monologo interiore" (inner monologue) che separa il flusso del pensiero da quello del parlato. In pratica è Thinker + Talker fusi in un unico modello con un addestramento accurato.

### VAD e alternanza dei turni

Il rilevamento dell'attività vocale gira sul lato dell'input. Due schemi:

- Half-duplex: l'utente parla, il modello ascolta. Il modello parla, l'utente ascolta. Passaggio di turno netto tramite il rilevamento del silenzio del VAD (~200ms).
- Full-duplex: entrambi possono parlare contemporaneamente. Il modello può dare segnali di ascolto ("uh-huh") o interrompere. Molto più difficile. Moshi lo supporta.

Qwen2.5-Omni supporta l'half-duplex per impostazione predefinita, con alternanza dei turni tramite una soglia di silenzio. Il full-duplex richiede una gestione a livello applicativo.

### Qwen3-Omni (novembre 2025)

Il successore. Thinker Qwen3-80B, Talker più grande, TMRoPE-v2 migliorato. Latenza vicina ai 250ms di GPT-4o. Pesi aperti. Sui benchmark OmniBench è competitivo con Gemini 2.0 Live.

### Budget di latenza in produzione

Per una tipica interazione in streaming:

- Microfono -> token audio: 40-80ms.
- Prefill (prompt + cronologia): 100-200ms a 7B, molto di più a 70B.
- Primo token di testo del Thinker: 40ms.
- Il Talker elabora il primo token di testo: 20ms.
- Conferma dei primi token vocali: 40ms.
- Decodifica residual-VQ: 30ms.
- Decodifica della forma d'onda vocale: 50-80ms.

TTFAB totale: 320-490ms a 7B, 600-900ms a 70B. La qualità di frontiera di solito significa 70B+; da qui il divario di latenza della frontiera.

### I conti sul ritmo dei token

Con parlato a 16kHz e token vocali di base a 50 Hz, servono 50 token vocali per ogni secondo di output. Il Talker deve emettere ≥50 tok/s per tenere il passo. Con un throughput tipico di un LLM di 30-80 tok/s su una H100, un Talker piccolo (200-300M) è abbastanza veloce; un Talker da 7B resterebbe indietro.

Ecco perché esistono modelli Talker piccoli e dedicati invece di "usare semplicemente il modello principale".

```figure
l5-thinker-talker
```

## Usalo

`code/main.py`:

- Simula una pipeline Thinker-Talker con ritmi di emissione dei token fittizi.
- Calcola il TTFAB per dimensioni di modello e frequenze di campionamento del microfono configurabili.
- Mostra l'alternanza dei turni half-duplex con una soglia di silenzio del VAD.

## Mettilo in produzione

Questa lezione produce `outputs/skill-omni-streaming-budget.md`. Dati il TTFAB obiettivo di un prodotto vocale in tempo reale e il suo insieme di funzionalità (input visivo, bilingue, full-duplex), sceglie tra Qwen2.5-Omni, Qwen3-Omni, Moshi o Mini-Omni e dimensiona Thinker e Talker.

## Esercizi

1. Il tuo TTFAB obiettivo è 300ms. Con un Thinker da 7B e un Talker da 300M, scrivi la latenza di ogni componente.

2. Qwen2.5-Omni usa TMRoPE. Descrivi cosa vede il modello per un prompt in cui l'utente inizia a parlare a t=1s e la fotocamera coglie un gesto a t=1.2s.

3. Il supporto full-duplex richiede che il modello emetta audio mentre ascolta. Proponi un formato di dati di addestramento che lo insegni.

4. Leggi la Sezione 4 del paper di Moshi. Descrivi la separazione del "monologo interiore" e perché evita la divisione Thinker-Talker.

5. Calcola il budget di throughput: a che velocità deve emettere token un Talker per tenere il passo con parlato a 16kHz a 50 token/sec del layer di base?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Thinker | "Il cervello che ragiona" | Grande transformer che genera testo e produce cosa dire |
| Talker | "La bocca che genera parlato" | Piccolo transformer che produce token vocali discreti a partire dal testo del Thinker |
| TTFAB | "Budget di latenza" | Time-to-first-audio-byte: dalla fine del parlato dell'utente al primo campione audio in uscita |
| TMRoPE | "RoPE allineato nel tempo" | Codifica posizionale che usa timestamp assoluti tra visione, audio e testo |
| Half-duplex | "Alternanza dei turni" | Utente e modello si alternano; il silenzio rilevato dal VAD indica che l'utente ha finito |
| Full-duplex | "Simultaneo" | Il modello può parlare e ascoltare nello stesso momento; capace di segnali di ascolto |
| Monologo interiore | "La separazione di Moshi" | Design a modello singolo in cui il flusso del pensiero e quello del parlato si interlacciano |

## Letture consigliate

- [Xu et al. — Qwen2.5-Omni (arXiv:2503.20215)](https://arxiv.org/abs/2503.20215)
- [Qwen Team — Qwen3-Omni (arXiv:2509.17765)](https://arxiv.org/html/2509.17765v1)
- [Xie & Wu — Mini-Omni (arXiv:2408.16725)](https://arxiv.org/abs/2408.16725)
- [Défossez et al. — Moshi (arXiv:2410.00037)](https://arxiv.org/abs/2410.00037)
- [Zeng et al. — GLM-4-Voice (arXiv:2412.02612)](https://arxiv.org/abs/2412.02612)
