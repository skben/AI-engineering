# Speculative decoding EAGLE-3 in produzione

> Lo speculative decoding accoppia un modello draft veloce con il modello target. Il draft propone K token; il target li verifica in un singolo forward; i token accettati sono gratis. Nel 2026 EAGLE-3 è la variante di livello produzione — addestra una testa di draft sugli stati nascosti del modello target anziché sui token grezzi, portando il tasso di accettazione alpha nella fascia 0.6-0.8 sulla chat generica. La domanda giusta non è «quanto è veloce il draft» ma «quanto vale alpha sul mio traffico?». Se alpha scende sotto ~0.55, lo speculative decoding è netto negativo ad alta concorrenza, perché ogni draft rifiutato costa un secondo forward pass del target. Questa lezione ti insegna a misurare prima alpha e ad attivare il flag dopo.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy acceptance-rate simulator)
**Prerequisites:** Phase 17 · 04 (Serving Engine Internals), Phase 10 · 18 (Multi-Token Prediction)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nomina le tre generazioni di speculative decoding e spiega cosa cambia EAGLE-3 rispetto a EAGLE-2 e a un classico modello draft.
- Definisci il tasso di accettazione alpha, calcola lo speedup atteso da alpha e K (lunghezza del draft) e individua l'alpha di pareggio per la tua concorrenza target.
- Spiega perché lo speculative decoding è opt-in (non di default) in vLLM 2026 e perché attivarlo senza misurare alpha è un anti-pattern di produzione.
- Scrivi un piano di misura: quale benchmark, quale distribuzione di prompt, quale punto di concorrenza, su quale metrica fare da gate.

## Il problema

Il decode è memory-bound. Su una H100 che esegue Llama 3.3 70B FP8, ogni passo di decode legge tutti i ~70 GB di pesi dalla HBM ed emette un token per sequenza. Il calcolo della GPU è quasi inattivo durante il decode — il collo di bottiglia è la banda della HBM, non il throughput delle matmul.

Lo speculative decoding sfrutta questo divario. Genera K token candidati con un modello draft economico, poi chiedi al modello target di verificare tutti e K in un singolo forward pass. Ogni token verificato è di fatto gratis (ammortizzato in un forward da K token che il target avrebbe dovuto fare comunque).

L'approccio classico con modello draft usa un modello più piccolo della stessa famiglia (Llama 3.2 1B che fa da draft per Llama 3.3 70B). Funziona, ma il tasso di accettazione è mediocre — la distribuzione del modello piccolo diverge da quella del target. EAGLE, poi EAGLE-2, poi EAGLE-3 addestrano una testa di draft leggera direttamente sugli stati interni del modello target, così la distribuzione del draft segue molto più da vicino quella del target. Per questo alpha passa da 0.4 con il modello draft a 0.6-0.8 con EAGLE-3.

Il problema: EAGLE-3 è opt-in in vLLM 2026. `speculative_config` va impostato esplicitamente. Nessun flag, nessuna accelerazione. I team che lo attivano senza misurare alpha sul proprio traffico reale spesso vedono la latenza di coda peggiorare, non migliorare.

## Il concetto

### Cosa compra davvero lo speculative decoding

Senza spec decode, il costo per token è un forward del target. Con spec decode a lunghezza di draft K e accettazione alpha, i token attesi per forward del target sono `1 + K * alpha`. Lo speedup è `(1 + K * alpha) / (1 + epsilon)` dove epsilon è l'overhead di draft più verifica. Per K=5, alpha=0.7: `(1 + 5*0.7) / (1 + 0.1) = 4.5 / 1.1 = 4.1x`. I numeri reali si concentrano intorno a 2-3x perché alpha raramente è così alto sul traffico di produzione ed epsilon cresce con batch grandi.

### Perché alpha è l'unica metrica che conta

I token rifiutati non scompaiono — forzano un secondo forward del target per il primo token rifiutato. Su un carico in cui alpha scende a 0.4, paghi overhead del draft più verifica più re-roll. Ad alta concorrenza (diciamo 256 concorrenti), il batch di decode è già abbastanza grande che il divario di banda di memoria tra «target da solo» e «target con verifica» si riduce. Sotto alpha 0.55 sulla maggior parte dell'hardware 2026, lo spec decode è netto negativo.

Alpha varia con il carico. Sulla chat generica in stile ShareGPT, EAGLE-3 addestrato su ShareGPT raggiunge 0.6-0.8. Sul traffico di dominio (codice, medico, legale) la testa di draft addestrata su dati generici scende a 0.4-0.6. Addestrare una testa di draft specifica per dominio recupera alpha — è un job di addestramento leggero e rapido rispetto al fine-tuning del target. Phase 7 · 16 e Phase 10 · 15 citano valori più alti (0.85 e oltre). Sono tassi per token su benchmark di chat che corrispondono ai dati di addestramento del draft. Pianifica con le fasce di questa pagina e misura alpha sul tuo traffico.

### Le generazioni di EAGLE in breve

- **Modello draft classico**: modello piccolo della stessa famiglia. Alpha 0.3-0.5. Infrastruttura semplice — due modelli caricati, il draft esegue K forward per ogni forward del target.
- **EAGLE-1 (2024)**: singola testa di draft addestrata sugli stati nascosti del target (ultimo layer). Alpha ~0.5-0.6. Piccolo overhead di parametri sopra il target.
- **EAGLE-2 (2025)**: lunghezza del draft adattiva e draft ad albero (verifica più rami in un solo passaggio del target). Alpha ~0.6-0.7. Scheduler del draft più complesso.
- **EAGLE-3 (2025-2026)**: testa di draft addestrata su più layer del target (non solo l'ultimo), allineamento migliore. Alpha ~0.6-0.8 sulla chat generica.

### La ricetta di produzione 2026

1. Rilascia il modello target semplice. Misura TTFT, ITL e throughput di base alla concorrenza target.
2. Abilita il draft EAGLE-3 tramite `speculative_config` di vLLM. Riesegui il benchmark.
3. Registra il tasso di accettazione alpha. vLLM V1 lo riporta come `spec_decode_metrics.accepted_tokens_per_request`. Dividi per la lunghezza di draft richiesta per ottenere alpha.
4. Se alpha < 0.55 sulla distribuzione del traffico di produzione, disabilita lo spec decode o addestra un draft EAGLE-3 specifico per dominio.
5. Alla concorrenza di produzione, riesegui. Conferma che l'ITL P99 non sia peggiorato.

### L'insidia di produzione: la coda P99

L'ITL medio scende con lo spec decode. Il P99 può peggiorare se non regoli. I draft rifiutati innescano una sequenza a due passaggi (draft + verifica fallita + re-roll). A batch pieno, quei due passaggi si serializzano. Osserva l'ITL P99, non il P50.

### Dove EAGLE-3 è già in uso

Google ha adottato lo speculative decoding in AI Overviews nel 2025 (stessa qualità, risposta più rapida). vLLM V1 fornisce `speculative_config` come interfaccia documentata, e la sua matrice delle funzionalità segna lo speculative decoding come compatibile con il chunked prefill. SGLang supporta EAGLE-3 come percorso di draft raccomandato per i carichi ricchi di prefissi.

### Matematica del pareggio in una riga

Speedup atteso: `S(alpha, K) = (1 + K*alpha) / (1 + verify_overhead)`. Ponendo `S = 1` e risolvendo per alpha: `alpha_breakeven = verify_overhead / K`. Per un verify_overhead tipico di ~0.15 e K=5: `alpha_breakeven = 0.03`. Ma questa è la matematica grezza del decode. Ad alta concorrenza l'overhead di verifica sale e il batch di decode ammortizza già le letture di memoria tra le sequenze, quindi in pratica l'alpha_breakeven effettivo sale a ~0.45-0.55.

### Quando non usare lo speculative decoding

- Generazione offline a batch 1 in cui la latenza non conta. Usa il target semplice.
- Output molto brevi (sotto i 50 token). L'overhead del draft e il costo di verifica dominano.
- Domini specializzati senza una testa di draft addestrata sul dominio. Alpha troppo basso.
- Dare per scontato che ogni coppia di funzionalità si componga. Controlla la matrice di compatibilità di vLLM per la tua versione: la v0.18.0 segna lo speculative decoding compatibile con il chunked prefill.

```figure
mx-speculative-tree
```

## Usalo

`code/main.py` simula un ciclo di decode con e senza speculative decoding su un intervallo di valori di alpha e lunghezze di draft K. Stampa l'alpha di pareggio, lo speedup misurato e il comportamento di coda. Eseguilo su diverse combinazioni (alpha, K) per vedere esattamente dove lo speculative decoding smette di convenire.

## Mettilo in produzione

Questa lezione produce `outputs/skill-eagle3-rollout.md`. Dati un modello target, la descrizione della distribuzione del traffico e la concorrenza target, produce un piano di rollout di EAGLE-3 a fasi — benchmark di base, abilitazione della config, misura di alpha, gate su alpha >= 0.55, osservazione dell'ITL P99.

## Esercizi

1. Esegui `code/main.py`. A K=5, quale alpha ti serve per uno speedup di 2x? Per 3x? Quanto è sensibile a verify_overhead?
2. Immagina che il traffico di produzione si divida in 70% chat generica e 30% codice. La chat generica raggiunge alpha 0.7 con EAGLE-3 addestrato su ShareGPT; il codice raggiunge alpha 0.4. Qual è l'alpha misto e lo spec decode è netto positivo?
3. Leggi la documentazione di `speculative_config` di vLLM. Nomina le tre modalità (draft model, EAGLE, N-gram) e verifica con quali funzionalità ciascuna si compone nella tua versione di vLLM.
4. Vedi l'ITL medio scendere del 25% dopo aver abilitato EAGLE-3, ma l'ITL P99 è salito del 15%. Fai la diagnosi e proponi una mitigazione.
5. Calcola il costo di memoria della testa di draft EAGLE-3 per Llama 3.3 70B. Come si confronta con l'esecuzione di Llama 3.2 1B come draft classico?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Speculative decoding | «draft più verifica» | Proponi K token con un modello economico, verifica tutti e K in un forward del target |
| Acceptance rate alpha | «tasso di accettazione spec» | Frazione di token del draft accettati dal target; l'unica metrica che conta |
| Draft length K | «spec k» | Quanti token il draft propone per forward del target; tipico 4-8 |
| Verify overhead epsilon | «overhead spec» | Costo extra di verifica e re-roll rispetto a un forward semplice del target; cresce con il batch |
| EAGLE-3 | «l'ultimo EAGLE» | Variante 2025-2026; addestra la testa di draft su più layer del target; alpha 0.6-0.8 sulla chat generica |
| `speculative_config` | «config spec di vLLM» | L'opt-in esplicito in vLLM V1; nessun default significa nessuna accelerazione |
| N-gram spec decode | «draft N-gram» | Draft lato GPU con lookup N-gram nel prompt; compatibile con il chunked prefill |
| Break-even alpha | «alpha neutro» | Alpha a cui lo spec decode dà speedup zero; da osservare alla concorrenza di produzione |
| Rejected-draft two-pass | «costo del re-roll» | Due forward del target quando i draft vengono rifiutati; determina la coda P99 |

## Letture consigliate

- [vLLM — Speculative Decoding docs](https://docs.vllm.ai/en/latest/features/spec_decode/) — fonte autorevole su `speculative_config` e sulla compatibilità con il chunked prefill in V1.
- [vLLM Speculative Config API](https://docs.vllm.ai/en/latest/api/vllm/config/speculative/) — l'insieme esatto dei campi.
- [EAGLE paper (arXiv:2401.15077)](https://arxiv.org/abs/2401.15077) — formulazione originale della testa di draft EAGLE.
- [EAGLE-2 paper (arXiv:2406.16858)](https://arxiv.org/abs/2406.16858) — draft adattivi e alberi.
- [UC Berkeley EECS-2025-224](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-224.html) — sistema LLM efficiente con speculative decoding.
- [BentoML — Speculative Decoding](https://bentoml.com/llm/inference-optimization/speculative-decoding) — checklist di rollout in produzione.
