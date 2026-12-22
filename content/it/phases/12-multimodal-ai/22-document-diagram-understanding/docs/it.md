# Comprensione di documenti e diagrammi

> I documenti non sono foto. Un PDF, un articolo scientifico, una fattura o un modulo scritto a mano hanno layout, tabelle, diagrammi, note a piè di pagina, intestazioni e una struttura semantica che la semplice comprensione delle immagini non riesce a catturare. Lo stack pre-VLM era una pipeline: OCR Tesseract + LayoutLMv3 + euristiche di estrazione delle tabelle. L'ondata dei VLM l'ha sostituita con modelli senza OCR (OCR-free), come Donut (2022), Nougat (2023) e DocLLM (2023), che emettono direttamente markup strutturato. Nel 2026 la frontiera è semplicemente "dai l'immagine della pagina a Claude Opus 4.7 a 2576px nativi", e l'output in markup strutturato arriva gratis. Questa lezione ripercorre l'arco in tre ere della document AI.

**Type:** Build
**Languages:** Python (stdlib, layout-aware document parser skeleton), TypeScript
**Prerequisites:** Phase 12 · 05 (LLaVA), Phase 5 (NLP)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Spiegare le tre ere della document AI: pipeline OCR, OCR-free, VLM-native.
- Descrivere i tre flussi di input di LayoutLMv3: testo, layout (bbox), patch dell'immagine, con masking unificato.
- Confrontare Donut (OCR-free, immagine → markup), Nougat (articolo scientifico → LaTeX), DocLLM (generativo e consapevole del layout), PaliGemma 2 (VLM-native).
- Scegliere un modello per documenti per un nuovo compito (fatture, articoli scientifici, moduli scritti a mano, scontrini cinesi).

## Il problema

"Capire questo PDF" è ingannevolmente difficile. L'informazione sta in:

- Contenuto testuale (90% del segnale).
- Layout (intestazioni, note a piè di pagina, barre laterali, formato a due colonne).
- Tabelle (righe, colonne, celle unite).
- Figure e diagrammi.
- Annotazioni scritte a mano.
- Font e tipografia (titolo contro corpo del testo).

L'OCR grezzo scarica il testo e perde il resto. Un sistema che si occupa di fatture deve sapere che "Total: $1,245" arriva dal basso a destra, non da una nota a piè di pagina.

## Il concetto

### Era 1: pipeline OCR (prima del 2021)

Lo stack classico:

1. PDF → un'immagine per pagina.
2. Tesseract (o un OCR commerciale) estrae il testo con bounding box per parola.
3. L'analizzatore di layout identifica i blocchi (intestazione, tabella, paragrafo).
4. Il riconoscitore di struttura delle tabelle analizza le tabelle.
5. Regole di dominio + regex estraggono i campi.

Funziona con testo stampato pulito. Si rompe con scrittura a mano, scansioni storte, tabelle complesse, alfabeti non inglesi. Ogni modalità di errore richiede un percorso di eccezione su misura.

### TrOCR (2021)

TrOCR (Li et al., arXiv:2109.10282) ha sostituito la classica CNN-CTC di Tesseract con un transformer encoder-decoder addestrato su immagini di testo sintetiche + reali. Un netto miglioramento su testo scritto a mano e multilingue. Resta una pipeline (detector, poi TrOCR, poi layout), ma il passo di OCR è migliorato drasticamente.

### Era 2: OCR-free (2022-2023)

I primi modelli OCR-free dicevano: salta del tutto il rilevamento e mappa direttamente i pixel dell'immagine su un output strutturato.

Donut (Kim et al., arXiv:2111.15664):
- Transformer encoder-decoder, l'encoder è Swin-B.
- L'output è JSON per la comprensione di moduli, markdown per il riassunto, o qualsiasi schema specifico del compito.
- Niente OCR, niente layout, niente rilevamento.

Nougat (Blecher et al., arXiv:2308.13418):
- Addestrato specificamente su articoli scientifici.
- L'output è LaTeX / markdown.
- Gestisce equazioni, layout a più colonne, figure.
- Il modello che chiama ogni parser di arXiv.

Sono specialisti, non generalisti. Donut su un articolo scientifico fallisce; Nougat su una fattura fallisce.

### LayoutLMv3 (2022)

Un percorso diverso. LayoutLMv3 (Huang et al., arXiv:2204.08387) mantiene l'OCR ma aggiunge la comprensione del layout:

- Tre flussi di input: token di testo OCR, bounding box 2D per token, patch dell'immagine.
- Obiettivo di addestramento con masking su tutte e tre le modalità (testo mascherato, patch mascherate, layout mascherato).
- Task a valle: classificazione, estrazione di entità, QA su tabelle.

LayoutLMv3 è il picco della comprensione di documenti basata su OCR. Forte su moduli e fatture. Richiede l'OCR a monte. La migliore accuratezza pre-VLM sui benchmark standardizzati di documenti.

### DocLLM (2023)

DocLLM (Wang et al., arXiv:2401.00908, inviato il 31 dicembre 2023, per questo l'ID ha il prefisso di gennaio 2024) è il fratello generativo di LayoutLM. Genera risposte libere condizionate dai token di layout. Migliore per il QA sui documenti; dipende ancora dall'input OCR.

### Era 3: VLM-native (2024+)

Nel 2024 i VLM sono diventati abbastanza buoni da sostituire interamente la pipeline. Dai l'immagine della pagina intera ad alta risoluzione a un VLM, fai la domanda, ottieni una risposta.

- L'AnyRes a tile da 336 di LLaVA-NeXT funziona per documenti piccoli.
- La risoluzione dinamica di Qwen2.5-VL gestisce nativamente 2048+ pixel.
- Claude Opus 4.7 supporta documenti a 2576px.
- PaliGemma 2 (dicembre 2024) è addestrato specificamente per documenti + scrittura a mano.

Il divario tra VLM-native e pipeline OCR si è chiuso rapidamente. Nel 2026 il VLM-native vince su:

- Testo di scena (scritto a mano + stampato, alfabeti misti).
- Tabelle complesse con celle unite.
- Equazioni matematiche inserite nel testo.
- Figure con annotazioni testuali.

Le pipeline OCR vincono ancora su:

- Carichi di sola scansione su scala enorme, dove conta la latenza per pagina.
- Affidabilità della pipeline (errori deterministici contro allucinazioni del VLM).
- Ambienti regolamentati che richiedono un output OCR verificabile.

### La frontiera Claude 4.7 / GPT-5

A un input nativo di 2576 pixel, i VLM di frontiera fanno comprensione di documenti con un'accuratezza quasi umana. I numeri dei benchmark di inizio 2026:

- DocVQA: Claude 4.7 ~95.1, PaliGemma 2 ~88.4, Nougat ~77.3, LayoutLMv3 in pipeline ~83.
- ChartQA: Claude 4.7 ~92.2, GPT-4V ~78.
- VisualMRC: Claude 4.7 ~94.

Il divario dei modelli chiusi dipende soprattutto dalla risoluzione e dalla scala dell'LLM di base. I modelli open da 7B sono qualche punto indietro, ma stanno recuperando.

### Equazioni matematiche e output LaTeX

Gli articoli scientifici richiedono un output LaTeX esatto per le equazioni. Nougat è stato addestrato su questo. I VLM addestrati con target LaTeX (Qwen2.5-VL-Math, derivati di Nougat) producono LaTeX utilizzabile. Senza un addestramento esplicito su LaTeX, i VLM producono trascrizioni leggibili ma imprecise.

Per le pipeline di articoli scientifici nel 2026: concatena Nougat sul PDF, poi un VLM sulle pagine difficili.

### Scrittura a mano

Resta il sotto-compito più difficile. Il misto stampato + scritto a mano (note dei medici, moduli compilati) è dove le pipeline OCR battono ancora i VLM in termini di costo. I VLM solo per scrittura a mano stanno migliorando (Claude 4.7, PaliGemma 2).

### Ricetta 2026

Per un nuovo progetto di document AI:

- Fatture solo stampate su larga scala: LayoutLMv3 + regole, conveniente.
- Documenti misti (scientifici + scritti a mano + moduli): VLM-native (PaliGemma 2 o Qwen2.5-VL).
- Ingestione completa di arXiv: Nougat per la matematica, VLM per le figure.
- Regolamentato: pipeline OCR + validatore VLM per il controllo incrociato.

```figure
mm-doc-layout
```

## Usalo

`code/main.py`:

- Un tokenizer giocattolo consapevole del layout: date coppie (testo, bbox), produce l'input in stile LayoutLMv3.
- Un generatore di schemi di compito in stile Donut: template JSON per moduli.
- Un confronto dei budget di token per pagina tra pipeline OCR, Donut, Nougat e VLM-native.

## Mettilo in produzione

Questa lezione produce `outputs/skill-document-ai-stack-picker.md`. Dato un progetto di document AI (dominio, scala, qualità, vincoli regolamentari), sceglie tra pipeline OCR, specialista OCR-free e VLM-native.

## Esercizi

1. Il tuo progetto è 10M di fatture al giorno. Quale stack minimizza il costo per pagina senza perdere accuratezza?

2. Perché LayoutLMv3 supera i VLM puramente CLIP sul QA di moduli ma va peggio sul testo di scena? Cosa cede il flusso bbox?

3. Nougat genera LaTeX. Proponi un caso di test in cui l'output VLM-native batte Nougat in fedeltà LaTeX, e un caso in cui vince Nougat.

4. Leggi il paper di PaliGemma 2 (Google, 2024). Qual è stata l'aggiunta chiave ai dati di addestramento che ha migliorato l'accuratezza sui documenti rispetto a PaliGemma 1?

5. Progetta un ibrido sicuro dal punto di vista regolamentare: pipeline OCR come primaria, VLM come controllo incrociato secondario. Come risolvi un disaccordo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Pipeline OCR | "Stile Tesseract" | Stack a stadi: rilevamento -> OCR -> layout -> regole; deterministico, fragile |
| OCR-free | "Stile Donut" | Transformer da immagine a output che salta l'OCR esplicito; un solo modello |
| Layout-aware | "LayoutLM" | L'input include le coordinate bbox per token; masking unificato tra le modalità |
| VLM-native | "VLM di frontiera" | Dare l'immagine della pagina direttamente a un VLM Claude/GPT/Qwen ad alta risoluzione; nessuna pipeline |
| DocVQA | "Benchmark per documenti" | Standard di VQA su documenti; il punteggio più citato |
| Output in markup | "LaTeX / MD" | Formato di output strutturato invece di testo libero; abilita l'automazione a valle |

## Letture consigliate

- [Li et al. — TrOCR (arXiv:2109.10282)](https://arxiv.org/abs/2109.10282)
- [Blecher et al. — Nougat (arXiv:2308.13418)](https://arxiv.org/abs/2308.13418)
- [Huang et al. — LayoutLMv3 (arXiv:2204.08387)](https://arxiv.org/abs/2204.08387)
- [Kim et al. — Donut (arXiv:2111.15664)](https://arxiv.org/abs/2111.15664)
- [Wang et al. — DocLLM (arXiv:2401.00908)](https://arxiv.org/abs/2401.00908)
