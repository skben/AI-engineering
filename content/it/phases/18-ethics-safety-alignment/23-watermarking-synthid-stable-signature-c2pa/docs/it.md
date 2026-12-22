# Watermarking: SynthID, Stable Signature, C2PA

> Tre tecnologie strutturano nel 2026 la provenienza dei contenuti generati dall'AI. SynthID (Google DeepMind): watermarking di immagini lanciato ad agosto 2023, testo e video a maggio 2024 (Gemini + Veo), testo reso open source a ottobre 2024 tramite il Responsible GenAI Toolkit, rilevatore unificato multimediale a novembre 2025 insieme a Gemini 3 Pro. Il watermarking del testo regola in modo impercettibile le probabilità di campionamento del token successivo; i watermark di immagini e video sopravvivono a compressione, ritaglio, filtri e cambi di frame rate. Stable Signature (Fernandez et al., ICCV 2023, arXiv:2303.15435): esegue il fine-tuning del decoder della latent diffusion in modo che ogni output contenga un messaggio fisso; le immagini generate ritagliate (10% del contenuto) sono rilevate oltre il 90% con FPR<1e-6. Seguito "Stable Signature is Unstable" (arXiv:2405.07145, maggio 2024): il fine-tuning rimuove il watermark preservando la qualità. C2PA: standard di metadati firmati crittograficamente e a prova di manomissione (C2PA 2.2 Explainer 2025). Watermarking e C2PA sono complementari: i metadati si possono rimuovere ma portano una provenienza più ricca; i watermark persistono al transcoding ma portano meno informazione.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, token-watermark embed + detect)
**Prerequisites:** Phase 10 · 04 (sampling), Phase 01 · 09 (information theory)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere il watermarking a livello di token (in stile SynthID-text) e il meccanismo che lo rende rilevabile.
- Descrivere Stable Signature e l'attacco di rimozione del 2024 che lo ha violato.
- Enunciare il ruolo di C2PA e perché è complementare al watermarking.
- Descrivere le limitazioni principali: segnale specifico del modello, robustezza alla parafrasi e attacchi che preservano il significato (arXiv:2508.20228).

## Il problema

Nel 2023-2024 i deepfake e i contenuti generati dall'AI sono entrati su larga scala nei contesti politici e di consumo. Il watermarking è il segnale tecnico di provenienza proposto: marcare le generazioni al momento della creazione, rilevarle dopo. Evidenza 2025: nessun watermark è robusto in modo incondizionato, ma combinato con i metadati C2PA offre una storia di provenienza utilizzabile.

## Il concetto

### Watermarking del testo (stile SynthID-text)

Il meccanismo di Kirchenbauer et al. 2023, portato in produzione da Google:

1. A ogni passo di decodifica, calcola l'hash degli ultimi K token per produrre una partizione pseudocasuale del vocabolario in insiemi "green" e "red".
2. Sposta il campionamento verso l'insieme green sommando δ ai logit green.
3. La generazione contiene più token green di quelli che darebbe il caso.

Rilevamento: ricalcola l'hash di ogni prefisso, conta i token green nella generazione, calcola uno z-score. Lo z-score è >0 per il testo con watermark, ~0 per il testo umano.

Proprietà:
- Impercettibile per i lettori (δ è abbastanza piccolo da rendere minore la perdita di qualità).
- Rilevabile con accesso alla funzione di partizione del vocabolario.
- Non robusto alla parafrasi: riscrivere il testo distrugge il segnale.

SynthID-text è stato reso open source a ottobre 2024 tramite il Responsible GenAI Toolkit di Google.

### Stable Signature (immagine)

Fernandez et al. ICCV 2023. Fine-tuning del decoder della latent diffusion in modo che ogni immagine generata contenga un messaggio binario fisso incorporato nella rappresentazione latente. Il rilevamento è decodificato dal latente con un decoder neurale. Le immagini ritagliate (al 10% del contenuto) sono rilevate oltre il 90% con FPR<1e-6.

"Stable Signature is Unstable" di maggio 2024 (arXiv:2405.07145): il fine-tuning del decoder rimuove il watermark preservando la qualità dell'immagine. Il fine-tuning avversario dopo la generazione costa poco; la robustezza avversaria del watermark è limitata.

### Rilevatore unificato SynthID (novembre 2025)

Insieme a Gemini 3 Pro: un rilevatore multimediale che legge i segnali SynthID da testo, immagine, audio e video in un'unica API. Unifica lo stack di provenienza di Google.

### C2PA

Coalition for Content Provenance and Authenticity. Standard di metadati a prova di manomissione e firmati crittograficamente. C2PA 2.2 Explainer (2025). Un manifest C2PA registra le dichiarazioni di provenienza (chi ha creato, quando, quali trasformazioni) firmate con la chiave del creatore.

Complementare al watermarking:
- I metadati si possono rimuovere; i watermark non (facilmente).
- I metadati sono ricchi (catena di provenienza completa); i watermark portano bit.
- C2PA dipende dall'adozione delle piattaforme; i watermark si incorporano automaticamente.

Google integra entrambi in Search, Ads e "About this image".

### Limitazioni

- **Specifico del modello.** SynthID marca le generazioni dei modelli con SynthID attivo. Una generazione di un modello senza SynthID non ha watermark, quindi "nessun segnale SynthID" non è prova di autenticità.
- **Parafrasi.** I watermark del testo non sopravvivono a una parafrasi che preserva il significato.
- **Attacchi di trasformazione.** arXiv:2508.20228 (2025) mostra attacchi che preservano il significato e distruggono sia i watermark del testo sia molti watermark delle immagini.
- **Rimozione tramite fine-tuning.** Secondo "Stable Signature is Unstable", il fine-tuning dopo la generazione rimuove i watermark incorporati.

### EU AI Act, articolo 50

Codice di trasparenza per l'etichettatura dei contenuti generati dall'AI (prima bozza dicembre 2025, seconda bozza marzo 2026, versione finale prevista giugno 2026 secondo la [pagina di stato della Commissione europea](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)). Il Codice resta in bozza ad aprile 2026 e la tempistica può cambiare. Lo strato normativo che richiede lo strato tecnico. I deepfake devono essere etichettati.

### Dove si colloca nella Phase 18

Le lezioni 22-23 riguardano ciò che il modello emette (dati privati, segnale di provenienza). La Lezione 27 tratta la governance dei dati di addestramento. La Lezione 24 è il quadro normativo che richiede queste misure tecniche.

```figure
an-watermark-greenlist
```

## Usalo

`code/main.py` costruisce un watermark di testo giocattolo. I token sono interi 0..N-1; il campionamento con watermark favorisce l'insieme green definito dall'hash. Un rilevatore calcola lo z-score dei token green. Puoi osservare il rilevamento su generazioni di 1000 token, vedere la parafrasi distruggere il segnale e misurare il tasso di falsi positivi sul testo umano.

## Mettilo in produzione

Questa lezione produce `outputs/skill-provenance-audit.md`. Dato un deployment di contenuti con un'affermazione di provenienza, ne verifica: il meccanismo di watermark (se presente), la catena di firma C2PA (se presente), la robustezza avversaria di ciascuno e la copertura per modalità.

## Esercizi

1. Esegui `code/main.py`. Riporta gli z-score per una generazione con watermark di 1000 token e per testo scritto da umani. Individua il tasso di falsi positivi alla soglia di confidenza del 95%.

2. Implementa un attacco di parafrasi che sostituisce il 30% dei token con sinonimi. Misura di nuovo lo z-score.

3. Leggi la Sezione 6 di Kirchenbauer et al. 2023 sulla robustezza. Perché i watermark del testo falliscono sotto parafrasi mentre quelli delle immagini sopravvivono al ritaglio?

4. Progetta un deployment che usa SynthID-text + metadati C2PA. Descrivi la catena di provenienza che vede il consumatore. Individua una modalità di guasto per ciascun componente.

5. Il risultato del 2024 "Stable Signature is Unstable" mostra che il fine-tuning rimuove il watermark dell'immagine. Progetta un controllo di deployment che limiti questo attacco, ad esempio richiedendo rilasci firmati dei checkpoint con fine-tuning.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| SynthID | "il watermark di Google" | Segnale di provenienza cross-modale; testo, immagine, audio, video |
| Watermark a token | "stile Kirchenbauer" | Watermark di testo a campionamento sbilanciato, rilevabile tramite z-score dei token green |
| Stable Signature | "watermark di immagini" | Watermark tramite decoder con fine-tuning; ICCV 2023 |
| C2PA | "lo standard dei metadati" | Metadati di provenienza firmati crittograficamente e a prova di manomissione |
| Robustezza alla parafrasi | "riformulare lo rompe?" | Proprietà del watermark di testo; oggi limitata |
| Rimozione con fine-tuning | "un-watermark avversario" | Attacco che rimuove il watermark delle immagini tramite fine-tuning del decoder |
| Rilevatore cross-modale | "SynthID unificato" | API unificata tra modalità di novembre 2025 |

## Letture consigliate

- [Kirchenbauer et al. — A Watermark for Large Language Models (ICML 2023, arXiv:2301.10226)](https://arxiv.org/abs/2301.10226) — il meccanismo del watermark a token
- [Fernandez et al. — Stable Signature (ICCV 2023, arXiv:2303.15435)](https://arxiv.org/abs/2303.15435) — il paper sul watermark di immagini
- ["Stable Signature is Unstable" (arXiv:2405.07145)](https://arxiv.org/abs/2405.07145) — l'attacco di rimozione
- [Google DeepMind — SynthID](https://deepmind.google/models/synthid/) — il watermark cross-modale
- [C2PA 2.2 Explainer (2025)](https://c2pa.org/specifications/specifications/2.2/explainer/Explainer.html) — standard dei metadati
