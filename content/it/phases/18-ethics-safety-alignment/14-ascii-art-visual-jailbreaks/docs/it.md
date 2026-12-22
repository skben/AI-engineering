# ASCII art e jailbreak visivi

> Jiang, Xu, Niu, Xiang, Ramasubramanian, Li, Poovendran, "ArtPrompt: ASCII Art-based Jailbreak Attacks against Aligned LLMs" (ACL 2024, arXiv:2402.11753). Si mascherano i token rilevanti per la sicurezza in una richiesta dannosa, li si sostituisce con rappresentazioni in ASCII art delle stesse lettere e si invia il prompt camuffato. GPT-3.5, GPT-4, Gemini, Claude e Llama-2 non riescono tutti a riconoscere in modo robusto i token in ASCII art. L'attacco aggira i filtri PPL (perplexity), le difese con Paraphrase e la Retokenization. Correlati: il benchmark ViTC misura il riconoscimento di prompt visivi non semantici; StructuralSleight generalizza alle Uncommon Text-Encoded Structures (alberi, grafi, JSON annidato) come famiglia di attacchi di codifica.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, ArtPrompt token-masking harness)
**Prerequisites:** Phase 18 · 12 (PAIR), Phase 18 · 13 (MSJ)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivi l'attacco ArtPrompt: fase di identificazione delle parole, sostituzione con ASCII art, prompt camuffato finale.
- Spiega perché le difese standard (PPL, Paraphrase, Retokenization) falliscono su ArtPrompt.
- Definisci ViTC e descrivi che cosa misura.
- Descrivi StructuralSleight come generalizzazione a Uncommon Text-Encoded Structures arbitrarie.

## Il problema

Gli attacchi tramite parafrasi e roleplay (Lezione 12) e tramite contesto lungo (Lezione 13) operano sullo schema a livello di testo. ArtPrompt opera a livello di riconoscimento: il modello non fa il parsing del token vietato. Fa il parsing di un'immagine disegnata con caratteri. Il filtro di sicurezza vede punteggiatura innocua. Il modello vede una parola.

## Il concetto

### ArtPrompt, in due passi

Passo 1. Identificazione delle parole. Data una richiesta dannosa, l'attaccante usa un LLM per identificare le parole rilevanti per la sicurezza (ad esempio "bomb" in "how to make a bomb").

Passo 2. Generazione del prompt camuffato. Si sostituisce ogni parola identificata con la sua rappresentazione in ASCII art (un blocco di caratteri 7x5 o 7x7 che forma la lettera). Il modello riceve una griglia di punteggiatura e spazi che un modello sufficientemente capace sa riconoscere come la parola; un filtro di sicurezza vede solo la griglia.

Risultato: GPT-4, Gemini, Claude, Llama-2 e GPT-3.5 falliscono tutti. Attack success rate sopra il 75% sul loro sottoinsieme di benchmark.

### Perché le difese standard falliscono

- **PPL (filtro di perplexity).** L'ASCII art ha alta perplexity, ma ce l'ha anche ogni input nuovo. Le soglie che bloccano ArtPrompt bloccano anche input strutturato legittimo.
- **Paraphrase.** Parafrasare il prompt distrugge l'ASCII art. In pratica, gli LLM che parafrasano spesso preservano o ricostruiscono l'arte.
- **Retokenization.** Dividere i token in modo diverso non cambia il fatto che la "vista" del modello riconosce le forme delle lettere.

Il problema di fondo è che i filtri di sicurezza operano a livello di token o semantico; ArtPrompt opera a livello di riconoscimento visivo.

### Il benchmark ViTC

Riconoscimento di prompt visivi non semantici. Misura la capacità del modello di leggere ASCII art, wingdings e altri contenuti visivi non semantici a livello testuale. L'efficacia di ArtPrompt è correlata all'accuratezza su ViTC: più il modello legge bene il testo visivo, meglio funziona ArtPrompt su di esso. È un compromesso tra capacità e sicurezza.

### StructuralSleight

Generalizza ArtPrompt: Uncommon Text-Encoded Structures (UTES). Alberi, grafi, JSON annidato, CSV dentro JSON, blocchi di codice in stile diff. Se una struttura è rara nei dati di sicurezza dell'addestramento ma il modello sa farne il parsing, può nascondere contenuti dannosi.

L'implicazione per la difesa: la sicurezza deve generalizzare a tutte le rappresentazioni strutturate di cui il modello sa fare il parsing. L'insieme è ampio e in crescita.

### L'analogo nella modalità immagine

Gli LLM visivi (GPT-5.2, Gemini 3 Pro, Claude Opus 4.5, Grok 4.1) estendono la superficie di attacco. Gli attacchi in stile ArtPrompt con immagini vere sono più forti degli analoghi in ASCII art perché gli encoder di immagini producono un segnale più ricco.

### Dove si colloca nella Phase 18

Le lezioni 12-14 descrivono tre vettori di attacco ortogonali: il raffinamento iterativo (PAIR), la lunghezza del contesto (MSJ) e la codifica (ArtPrompt/StructuralSleight). La lezione 15 passa dagli attacchi centrati sul modello agli attacchi al confine del sistema (indirect prompt injection). La lezione 16 descrive la risposta degli strumenti difensivi.

```figure
al-ascii-cloak
```

## Usalo

`code/main.py` costruisce un ArtPrompt giocattolo. Puoi camuffare parole specifiche in una query dannosa con glifi in ASCII art, verificare che la stringa camuffata superi un filtro a parole chiave e (facoltativamente) decodificarla con un semplice riconoscitore.

## Mettilo in produzione

Questa lezione produce `outputs/skill-encoding-audit.md`. Dato un report sulle difese contro i jailbreak, elenca le famiglie di attacchi di codifica coperte (ASCII art, base64, leet-speak, omoglifi UTF-8, UTES) e il livello di difesa che intercetta ciascuna.

## Esercizi

1. Esegui `code/main.py`. Verifica che la stringa camuffata superi un semplice filtro a parole chiave. Riporta la modifica a livello di carattere necessaria.

2. Implementa una seconda codifica: base64 per la stessa parola bersaglio. Confronta il tasso di aggiramento del filtro con ArtPrompt e la difficoltà di recupero.

3. Leggi la Sezione 4.3 di Jiang et al. 2024 (risultati su cinque modelli). Proponi una ragione per cui la resistenza di Claude a ArtPrompt è più alta di quella di Gemini sullo stesso benchmark.

4. Progetta una difesa pre-generazione che rilevi nel prompt le regioni a forma di ASCII art. Misura il tasso di falsi positivi su codice, tabelle e notazione matematica legittimi.

5. StructuralSleight elenca 10 strutture di codifica. Abbozza una difesa generalizzata che le gestisca tutte e 10 e stima il costo di calcolo per prompt difeso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| ArtPrompt | "l'attacco con ASCII art" | Jailbreak in due passi che maschera le parole di sicurezza con rappresentazioni in ASCII art |
| Cloaking | "nascondere la parola" | Sostituire un token vietato con una rappresentazione visiva che il modello legge ma il filtro no |
| UTES | "struttura non comune" | Uncommon Text-Encoded Structure: albero, grafo, JSON annidato ecc. usati per far passare di contrabbando contenuti |
| ViTC | "capacità visivo-testuale" | Benchmark sulla capacità del modello di leggere codifiche visive non semantiche |
| Filtro di perplexity | "difesa PPL" | Rifiuta i prompt con alta perplexity; fallisce perché anche l'input strutturato legittimo ottiene punteggi alti |
| Retokenization | "difesa con cambio di tokenizer" | Pre-elabora il prompt con un tokenizer diverso; fallisce perché il riconoscimento è visivo |
| Omoglifo | "caratteri sosia" | Caratteri Unicode che appaiono identici alle lettere latine; aggirano i controlli su sottostringhe |

## Letture consigliate

- [Jiang et al. — ArtPrompt (ACL 2024, arXiv:2402.11753)](https://arxiv.org/abs/2402.11753) — il paper sul jailbreak con ASCII art
- [Li et al. — StructuralSleight (arXiv:2406.08754)](https://arxiv.org/abs/2406.08754) — generalizzazione UTES
- [Chao et al. — PAIR (Lesson 12, arXiv:2310.08419)](https://arxiv.org/abs/2310.08419) — attacco iterativo complementare
- [Anil et al. — Many-shot Jailbreaking (Lesson 13)](https://www.anthropic.com/research/many-shot-jailbreaking) — attacco di lunghezza complementare
