# La famiglia Qwen-VL e il video a FPS dinamico

> La famiglia Qwen-VL (Qwen-VL del 2023, Qwen2-VL del 2024, Qwen2.5-VL del 2025, Qwen3-VL del 2025) è il filone di modelli visione-linguaggio open più influente del 2026. Ogni generazione ha fatto una singola scommessa architetturale decisiva che il resto dell'ecosistema open ha copiato entro dodici mesi: risoluzione dinamica nativa tramite M-RoPE, campionamento a FPS dinamico con allineamento temporale assoluto, window attention nel ViT e formati di output strutturati per gli agent. Con Qwen3-VL la ricetta si era stabilizzata: un encoder 2D-RoPE-ViT con input ad aspect ratio nativo, un proiettore MLP verso un'ampia base linguistica Qwen3 e stage di addestramento che puntano su OCR, grounding e comportamento da agent come obiettivi di prima classe. Questa lezione legge la famiglia in ordine cronologico, così capisci perché ogni manopola è dove si trova.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, M-RoPE encoder + dynamic-FPS sampler)
**Prerequisites:** Phase 12 · 06 (patch-n'-pack)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Calcolare le rotazioni a tre assi di M-RoPE (temporale, altezza, larghezza) e spiegare perché servono tutte e tre.
- Scegliere una strategia di campionamento a FPS dinamico per un video e ragionare su token al secondo contro accuratezza nel rilevamento di eventi.
- Nominare in ordine i quattro aggiornamenti generazionali di Qwen-VL e che cosa ha reso possibile ciascuno.
- Collegare un formato di output JSON per agent in stile Qwen2.5-VL e fare il parsing delle chiamate a strumenti strutturate da una risposta di un VLM.

## Il problema

Qwen-VL è uscito nell'agosto 2023 come risposta diretta a LLaVA-1.5 e BLIP-2. Il divario che il team Qwen puntava a colmare era triplice: risoluzione, video e output strutturato.

Risoluzione: LLaVA-1.5 girava a 336x336. Va bene per le foto, inutile per una fattura in cinese o lo screenshot di un foglio di calcolo denso. La prima innovazione di Qwen-VL è stata 448x448 più un output di bounding box ancorato, che permetteva al modello di indicare le cose.

Video: Video-LLaMA impilava encoder per frame e li dava all'LLM. Funzionava per clip brevi, non per video di più minuti in cui l'asse temporale è il segnale. Il team Qwen voleva un singolo encoder che capisse il tempo.

Output strutturato: LLaVA emetteva testo libero. Un agent ha bisogno di JSON. Qwen-VL è stato addestrato su formati di output JSON espliciti, incluse le coordinate dei bounding box come testo.

Ogni generazione di Qwen-VL estende uno di questi tre assi.

## Il concetto

### Qwen-VL (agosto 2023)

La prima generazione: OpenCLIP ViT-bigG/14 come encoder (2.5B parametri), Q-Former compatibile con LLama (a 1 passo con 256 query), base Qwen-7B. Contributi:

- Risoluzione 448x448 (allora lo stato dell'arte per un VLM open).
- Grounding: addestrato su coppie immagine-testo con output esplicito a token di coordinate. "The cat is at <box>(112, 204), (280, 344)</box>".
- Addestramento multilingue cinese + inglese fin dall'inizio.

Benchmark dell'epoca: competitivo con GPT-4V in inglese, dominante in cinese. La supervisione del grounding era il vero titolo.

### Qwen2-VL (settembre 2024): M-RoPE e risoluzione nativa

Qwen2-VL ha sostituito lo stack a risoluzione fissa + Q-Former con un encoder ViT a risoluzione dinamica nativa. Cambiamenti chiave:

- Risoluzione dinamica nativa. Il ViT accetta qualsiasi HxW divisibile per 28 (patch 14 con merge spaziale 2x). Un'immagine a 1120x672 (40x24 patch unite) produce 960 token visivi. Nessun resize, nessun tiling, nessuna miniatura.
- M-RoPE (Multimodal RoPE). Ogni token porta una posizione 3D (t, h, w) invece che 1D. Per le immagini t=0, per il video t = indice del frame. RoPE ruota i vettori query/key con una frequenza per asse. Nessuna tabella di embedding posizionale.
- Proiettore MLP. Via il Q-Former; si usa una MLP a 2 layer sui token di patch uniti.
- Video con FPS dinamico. Il video è campionato a 1-2 FPS per impostazione predefinita, ma il modello accetta un numero arbitrario di frame.

Risultato: Qwen2-VL-7B ha eguagliato GPT-4o su diversi benchmark multimodali e lo ha battuto su DocVQA (94.5 contro 88.4). Il cambio di architettura è stata la mossa decisiva.

### Qwen2.5-VL (febbraio 2025): FPS dinamico + tempo assoluto

Il grande cambiamento di Qwen2.5-VL è stato il video. L'FPS dinamico non significa solo "campiona più frame quando serve". Il paper ha formalizzato:

- Tempo assoluto negli ID di posizione. Invece degli indici di frame (frame 0, 1, 2...), l'asse temporale di M-RoPE segue i timestamp reali, così la distanza tra gli ID di due frame rispecchia i secondi che li separano. "At 0:04, the cat jumps." Nessun token di testo extra porta il tempo, quindi la codifica non aggiunge lunghezza di sequenza.
- FPS dinamico. Campiona a 1 FPS per filmati lenti, 4+ FPS per l'azione. Lo sceglie l'utente o chi addestra; M-RoPE si adatta.
- Window attention nel ViT. L'attenzione spaziale è a finestre (locale all'interno di blocchi) per il throughput; attenzione globale ogni pochi layer.
- Formato di output JSON esplicito. Addestrato su dati di tool call: "{\"tool\": \"click\", \"coords\": [380, 220]}". Pronto per gli agent fin da subito.
- Scaling MRoPE-v2. Le posizioni scalano con la dimensione massima dell'input, così un video di 10 minuti non esaurisce l'intervallo di frequenze.

Benchmark: Qwen2.5-VL-72B batte GPT-4o sulla maggior parte dei benchmark video, eguaglia Gemini 2.0 sui documenti e fissa lo stato dell'arte dei modelli open per il grounding di GUI (ScreenSpot: 84% di accuratezza contro il 38% di GPT-4o).

### Qwen3-VL (novembre 2025)

Qwen3-VL è un aggiornamento incrementale che consolida anziché reinventare: backbone LLM più grande (Qwen3-72B), dati di addestramento ampliati, OCR migliorato, ragionamento più forte grazie alla "thinking mode" di Qwen3. ViT e M-RoPE restano. Il paper si concentra sui miglioramenti di dati e addestramento più che sull'architettura.

La lezione del filone: nel 2025 l'architettura di Qwen-VL si era stabilizzata. Le generazioni successive scalano calcolo e dati, non le primitive.

### M-RoPE in termini matematici

RoPE classico ruota una query `q` di dimensione `d` per la posizione `m` usando coordinate a coppie:

```math
\begin{aligned}
q_{\text{rot}}[2i] &= q[2i] \cos(m \theta_i) - q[2i+1] \sin(m \theta_i) \\
q_{\text{rot}}[2i+1] &= q[2i] \sin(m \theta_i) + q[2i+1] \cos(m \theta_i) \\
\theta_i &= 10000^{-2i/d}
\end{aligned}
```

M-RoPE divide la dimensione nascosta in tre bande. Diciamo `d = 96`. Assegna 32 dimensioni al tempo, 32 all'altezza, 32 alla larghezza. Ogni banda ruota in base alla posizione sul proprio asse. Una patch in (t=5, h=10, w=20) riceve le rotazioni `R_t(5)`, `R_h(10)`, `R_w(20)` applicate alle sue tre bande.

I token di testo usano `t = text_index, h = 0, w = 0` (o una scelta normalizzata), mantenendo la compatibilità. I frame video usano `t = frame_time, h = row, w = col`. Le immagini singole usano `t = 0`.

Il vantaggio: un'unica codifica di posizione gestisce testo, immagine e video senza codice con diramazioni o tabelle di posizione diverse.

### Logica del campionamento a FPS dinamico

Dato un video di durata `T` secondi e un budget di token target `B`:

1. Calcola l'FPS massimo che puoi permetterti: `fps_max = B / (T * tokens_per_frame)`.
2. Scegli un FPS target da `{1, 2, 4, 8}` che soddisfi `fps <= fps_max`.
3. Se il movimento è alto (euristica di optical flow o richiesta esplicita dell'utente), scegli un FPS più alto. Se il movimento è basso, più basso.
4. Campiona uniformemente all'FPS scelto; imposta l'ID temporale M-RoPE di ogni frame dal suo timestamp in secondi.

Qwen2.5-VL addestra questa logica in modo implicito; in inferenza l'utente la controlla con il parametro `fps`. Una sequenza d'azione di 60 secondi a 4 FPS con 81 token per frame = 19440 token, gestibili in un contesto da 32k.

### Output strutturato per gli agent

L'addestramento da agent di Qwen2.5-VL punta esplicitamente a tool call strutturate:

```
{
  "tool": "mouse_click",
  "coords": [1024, 512],
  "button": "left",
  "modifier": null
}
```

Il parsing è deterministico: JSON.parse sull'output del modello. Confrontalo con il testo libero "click at (1024, 512)", che richiedeva regex e gestione delle ambiguità. Questo cambiamento è il motivo per cui i punteggi ScreenSpot di Qwen2.5-VL sono saliti dal 55% di Qwen2-VL all'84%.

```figure
mm-mrope-axes
```

## Usalo

`code/main.py` implementa:

- Il calcolo delle posizioni M-RoPE per una sequenza impacchettata che mescola testo, patch di immagine e frame video.
- Un campionatore a FPS dinamico: dati (durata, budget, motion_level), sceglie l'FPS ed emette i timestamp dei frame.
- Un parser giocattolo dell'output JSON di Qwen2.5-VL che gestisce risposte di tool call con campi di coordinate.

Eseguilo, poi senti la differenza quando sostituisci l'FPS fisso con l'FPS dinamico su un video di 5 minuti.

## Mettilo in produzione

Questa lezione produce `outputs/skill-qwen-vl-pipeline-designer.md`. Dato un compito video (monitoraggio, agent, riconoscimento di azioni, accessibilità), emette la configurazione di Qwen2.5-VL (budget di frame, strategia FPS, flag di window attention, modalità di output per agent) e una stima della latenza. Usalo ogni volta che fai il deploy di un modello della famiglia Qwen-VL per un prodotto video.

## Esercizi

1. Calcola le rotazioni M-RoPE per una patch in (t=3, h=5, w=7) con dimensione nascosta 48 (16 per banda, base theta 10000). Mostra gli angoli di rotazione per le prime tre coppie di ogni banda.

2. Una registrazione di telecamera di sicurezza di 10 minuti a 1 FPS produce quanti frame? A risoluzione 384 con pool 3x, quanti token in totale? Il contesto predefinito da 32k di Qwen2.5-VL lo gestisce?

3. Scegli l'FPS per un'azione di tennis di 30 secondi, per una dimostrazione di ricetta di 30 secondi e per una registrazione di un UI-agent di 30 secondi. Giustifica ciascuna con la logica dell'FPS dinamico.

4. Qwen2.5-VL elimina del tutto il Q-Former. Perché una semplice MLP funziona nel 2025 ma non funzionava nel 2023? (Suggerimento: scala dei dati e qualità dell'encoder.)

5. Fai il parsing di tre output JSON di tool call di Qwen2.5-VL in dict Python. Che cosa fallisce con JSON malformato e quale strategia di recupero raccomanda il cookbook di Qwen?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| M-RoPE | "RoPE multimodale" | Embedding di posizione rotazionale 3D con bande temporale, altezza e larghezza nella dimensione nascosta |
| FPS dinamico | "Campionamento intelligente" | Frequenza di campionamento dei frame scelta per ogni video in base a movimento, durata e budget di token |
| Codifica del tempo assoluto | "M-RoPE allineato al tempo" | ID di posizione temporale impostati dal timestamp di ciascun frame, così il modello vede i secondi reali e non l'indice del frame, senza token extra |
| Window attention | "Attenzione locale" | Self-attention spaziale limitata a piccole finestre per velocità; attenzione globale aggiunta periodicamente |
| Output strutturato per agent | "Modalità JSON" | Supervisione nei dati di addestramento che insegna al VLM a emettere JSON analizzabile con coordinate e nomi degli strumenti |
| min_pixels / max_pixels | "Limiti di risoluzione" | Controlli per richiesta di Qwen2.5-VL che limitano il numero totale di pixel e quindi di token |
| Grounding | "Indicalo" | Emettere coordinate di bounding box come token di testo; usato fin da Qwen-VL v1 |

## Letture consigliate

- [Bai et al. — Qwen-VL (arXiv:2308.12966)](https://arxiv.org/abs/2308.12966)
- [Wang et al. — Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)
- [Qwen Team — Qwen2.5-VL Technical Report (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)
- [Qwen Team — Qwen3-VL (arXiv:2511.21631)](https://arxiv.org/abs/2511.21631)
- [Zhu et al. — InternVL3 (arXiv:2504.10479)](https://arxiv.org/abs/2504.10479)
