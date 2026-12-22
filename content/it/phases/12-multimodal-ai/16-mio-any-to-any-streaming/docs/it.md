# MIO e i modelli multimodali any-to-any in streaming

> GPT-4o offre un prodotto che la maggior parte dei modelli aperti non sa replicare: un agent che ascolta la voce, vede il video e risponde parlando in tempo reale. La risposta dell'ecosistema aperto a fine 2024 è stata MIO (Wang et al., settembre 2024). MIO tokenizza testo, immagine, parlato e musica, addestra un unico transformer causale su sequenze intercalate e genera qualsiasi modalità a partire da qualsiasi modalità. AnyGPT (Zhan et al., febbraio 2024) è stato la prova di concetto; MIO è lo scale-up; Unified-IO 2 (Allen AI, dicembre 2023) è il cugino con grounding di visione + azione. Questa lezione legge lo schema any-to-any: quattro tokenizer, un transformer, decodifica adatta allo streaming.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, four-modality token allocator + streaming decode loop)
**Prerequisites:** Phase 12 · 11 (Chameleon), Phase 6 (Speech and Audio)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Progettare un vocabolario condiviso che ospiti token di testo, immagine, parlato e musica senza collisioni.
- Confrontare SEED-Tokenizer (immagini) e SpeechTokenizer residual-VQ (parlato) sui compromessi tra compressione e ricostruzione.
- Spiegare il curriculum in quattro stadi che costruisce la generazione any-to-any.
- Nominare le tre ricette any-to-any aperte e i loro compromessi principali: MIO, AnyGPT, Unified-IO 2.

## Il problema

Un modello multimodale unificato è facile da dichiarare e difficile da costruire su larga scala. Fino al 2024 la maggior parte dei sistemi "any-to-any" era a pipeline: modello di visione → rappresentazione testuale → modello vocale → audio. Ogni passaggio perde informazione, aggiunge latenza e complica l'addestramento. Il video dimostrativo di GPT-4o ha mostrato un'alternativa a modello unico con risposta sotto il secondo; i sistemi aperti sono rimasti indietro di mesi.

Le sfide ingegneristiche:

- Devono esistere tokenizer per ogni modalità, che comprimano in modo sufficientemente senza perdite da permettere la ricostruzione e producano token a ritmi che il transformer sa consumare.
- Un singolo vocabolario deve riservare spazio a testo (32k+), immagine (8k+), parlato (4k+), musica (8k+). Almeno cinquantamila e più voci.
- I dati di addestramento devono coprire ogni coppia input-output (text→image, image→speech, speech→image, ecc.), oppure il modello deve saper comporre.
- L'inferenza deve emettere i token in streaming abbastanza in fretta per una latenza conversazionale (<500ms al primo byte audio).

## Il concetto

### Quattro tokenizer per quattro modalità

Lo stack di tokenizer di MIO:

- Testo: BPE standard, vocabolario ~32000.
- Immagine: SEED-Tokenizer (2023), un tokenizer di immagini discreto con un codebook da 8192 voci che emette 32 token per immagine.
- Parlato: SpeechTokenizer residual-VQ (2023), che codifica una forma d'onda a 16kHz in 8 codebook gerarchici; il primo livello è contenuto grossolano, i livelli successivi aggiungono prosodia e identità del parlante. MIO tiene il livello di contenuto più i primi tre livelli di timbro, 1024 codici ciascuno, quindi 4096 ID di parlato.
- Musica: residual-VQ simile (la famiglia MusicGen / Encodec di Meta), 4-8 codebook. MIO in sé non include un tokenizer musicale (la sua quarta modalità è il video, come fotogrammi passati dal tokenizer di immagini); il giocattolo di questa lezione aggiunge la musica per mostrare come una nuova modalità si prende un intervallo di ID.

Ogni modalità produce token interi. I token ricevono intervalli di ID disgiunti nel vocabolario condiviso:

```
text:   0..31999
image:  32000..40191  (8192 image tokens)
speech: 40192..44287  (4 codebooks x 1024 speech tokens)
music:  44288..52479  (8192 music tokens, the toy's extension)
sep:    52480..52485  (<image>, <speech>, <music>, </...>)
```

Totale: vocabolario di ~52k. L'embedding in ingresso e la proiezione in uscita coprono tutto l'insieme.

### Decodifica in streaming

La generazione del parlato usa il residual-VQ. Il transformer predice i token di base (layer 0) del parlato; un quantizzatore residuo decodificato in parallelo predice i layer successivi. Ogni token del layer 0 corrisponde a circa 50ms di audio a 16kHz.

Lo schema di streaming:

1. L'utente parla nel microfono; il tokenizer audio in tempo reale emette token di parlato ogni 50ms.
2. MIO consuma i token man mano che arrivano (prefill del prompt + forward incrementale).
3. I token in uscita escono in streaming mentre vengono generati; un decoder vocale parallelo li converte in campioni audio con ~50-150ms di latenza.
4. Tempo al primo byte audio: il paper di MIO non riporta alcun numero di latenza. Il budget qui sotto colloca questo design a circa 300ms nel migliore dei casi, contro i ~250ms di GPT-4o.

Mini-Omni (arXiv:2408.16725), GLM-4-Voice (arXiv:2412.02612) e Moshi (arXiv:2410.00037) sono design complementari di LLM vocali in streaming. Moshi in particolare raggiunge 160ms di round-trip su una singola GPU.

### Curriculum in quattro stadi

Il curriculum di addestramento di MIO:

1. Stadio 1: allineamento. Corpora di coppie di modalità su larga scala: testo-immagine, testo-parlato, testo-musica. Ogni coppia usa il proprio segmento di vocabolario di token. Addestra il vocabolario condiviso.
2. Stadio 2: intercalato. Documenti multimodali intercalati (blog con immagini + video, podcast con trascrizioni, ecc.). Addestra il contesto tra modalità.
3. Stadio 3: potenziamento del parlato. Dati audio extra per alzare la qualità del parlato senza perdere la capacità sul testo.
4. Stadio 4: SFT. Instruction tuning tra modalità: VQA, captioning, narrazione, dialogo speech-to-speech.

Saltare uno stadio degrada capacità specifiche: salta lo stadio 2 e il modello perde il contesto tra modalità; salta lo stadio 3 e il parlato è scadente.

### Chain-of-visual-thought

MIO introduce la chain-of-visual-thought: il modello emette token di immagine intermedi come passo di ragionamento. Per "il gatto si sta arrampicando su un albero?" il modello:

1. Emette token `<image>` che rendono la scena (dall'immagine di input o da uno schizzo).
2. Emette testo che analizza lo schizzo.
3. Emette la risposta finale.

L'immagine intermedia resa funge da blocco appunti. I benchmark migliorano sui task di ragionamento spaziale. L'idea rispecchia la chain-of-thought per il ragionamento sul testo.

### Concorrenti nell'any-to-any

- AnyGPT (arXiv:2402.12226): 4 modalità (testo, immagine, parlato, musica), design simile.
- Unified-IO 2 (arXiv:2312.17172): aggiunge output di azioni visive, profondità, normali. Più varietà di task, scala minore.
- NExT-GPT (arXiv:2309.05519): LLM + decoder di diffusione specifici per modalità. Non è un approccio a modello unico.
- CoDi (arXiv:2305.11846): diffusione componibile; any-to-any tramite uno spazio latente condiviso.

MIO è il più vicino a un any-to-any a soli token. AnyGPT è il suo antenato concettuale.

### Budget di latenza

Per un prodotto conversazionale conta la latenza di ogni componente:

- Dal microfono ai token audio: ~50ms.
- Prefill (token audio + cronologia): ~100ms su un modello da 8B.
- Primo token in uscita: ~50ms.
- Residual-VQ parallelo + decoder vocale: ~100-150ms.

Tempo totale al primo byte audio: ~300ms come minimo. GPT-4o dichiara ~250ms. Moshi dichiara 160ms. Né MIO né AnyGPT pubblicano un valore misurato, quindi considera questo budget una stima, non un benchmark.

### Perché l'any-to-any resta difficile

Anche nel 2026 i modelli any-to-any aperti restano indietro rispetto a quelli chiusi su due assi:

- Qualità del parlato. Il tokenizer residual-VQ ha perdite; il parlato conversazionale suona robotico rispetto alle voci di classe ElevenLabs.
- Ragionamento tra modalità. Chiedere al modello "canta ciò che vedi" fallisce ancora più spesso dei task di sola visione.

Sono problemi di ricerca aperti. Qwen3-Omni (Lezione 12.20) è il tentativo aperto più avanzato del 2025.

```figure
any-to-any-stream
```

## Usalo

`code/main.py`:

- Definisce l'allocazione del vocabolario a quattro modalità e la stampa.
- Instrada una lista di input multimodali (testo, immagine, clip audio, musica) attraverso il router dei tokenizer.
- Simula la decodifica in streaming per una risposta text-to-speech con conteggio della latenza.
- Calcola il tempo atteso al primo byte audio date le latenze di encoder, prefill e decoder.

## Mettilo in produzione

Questa lezione produce `outputs/skill-any-to-any-pipeline-auditor.md`. Data la specifica di un prodotto conversazionale (modalità in ingresso, modalità in uscita, obiettivo di latenza), fa l'audit delle scelte di design della famiglia MIO e calcola il budget di latenza.

## Esercizi

1. Il tuo prodotto accetta parlato in ingresso e restituisce parlato in uscita. Qual è l'obiettivo del budget di latenza end-to-end? Elenca i componenti che consumano tempo.

2. Il SpeechTokenizer residual-VQ usa 8 codebook. Proponi perché la decodifica parallela dei livelli residui è necessaria (rispetto a quella sequenziale) e quanta latenza fa risparmiare.

3. Il tuo vocabolario ha 32k di testo + 8k di immagine + 4k di parlato. Aggiungi 8k di musica e ~10 separatori. Qual è il costo in parametri della matrice di embedding con dimensione nascosta 4096?

4. La chain-of-visual-thought emette un'immagine intermedia. Quali tipi di domande ne traggono vantaggio? Quali sono penalizzati dai token extra?

5. Leggi Moshi (arXiv:2410.00037). Descrivi la sua tecnica di "inner monologue" e confrontala con la chain-of-visual-thought di MIO.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Any-to-any | "Multimodale in/out" | Un singolo modello che accetta ed emette testo, immagine, parlato e musica in qualsiasi direzione |
| Residual-VQ | "Stack di tokenizer vocale" | Tokenizzazione a più codebook in cui ogni layer aggiunge informazione; il livello di base è il contenuto, i successivi la prosodia |
| SEED-Tokenizer | "Codici immagine" | Tokenizer di immagini discreto con un codebook da 8192 voci e 32 token per immagine, usato da MIO |
| Chain-of-visual-thought | "Blocco appunti visivo" | Il modello genera un'immagine intermedia come passo di ragionamento prima della risposta finale |
| Time-to-first-audio-byte | "TTFAB" | Latenza dalla voce dell'utente al primo output audio; <500ms per una sensazione conversazionale |
| Curriculum in quattro stadi | "Ricetta di addestramento" | Allineamento -> intercalato -> potenziamento del parlato -> SFT, in questo ordine |

## Letture consigliate

- [Wang et al. — MIO (arXiv:2409.17692)](https://arxiv.org/abs/2409.17692)
- [Zhan et al. — AnyGPT (arXiv:2402.12226)](https://arxiv.org/abs/2402.12226)
- [Lu et al. — Unified-IO 2 (arXiv:2312.17172)](https://arxiv.org/abs/2312.17172)
- [Wu et al. — NExT-GPT (arXiv:2309.05519)](https://arxiv.org/abs/2309.05519)
- [Tang et al. — CoDi (arXiv:2305.11846)](https://arxiv.org/abs/2305.11846)
