# Agent multimodali e computer use (Capstone)

> Il prodotto di frontiera del 2026 è un agent multimodale che legge screenshot, clicca pulsanti, naviga interfacce web, compila moduli e completa flussi di lavoro end-to-end. SeeClick e CogAgent (2024) hanno dimostrato la primitiva del GUI grounding. Ferret-UI ha aggiunto il mobile. ChartAgent ha introdotto l'uso visivo di strumenti per i grafici. VisualWebArena e AgentVista (2026) sono i benchmark che la frontiera insegue, e persino Gemini 3 Pro e Claude Opus 4.7 ottengono circa il 30% sui compiti difficili di AgentVista. Questo capstone riunisce tutti i fili della Fase 12: percezione (VLM ad alta risoluzione), ragionamento (LLM con uso degli strumenti), grounding (output di coordinate), memoria a lungo orizzonte e valutazione.

**Type:** Capstone
**Languages:** Python (stdlib, action schema + agent loop skeleton), TypeScript
**Prerequisites:** Phase 12 · 05 (LLaVA), Phase 12 · 09 (Qwen-VL JSON), Phase 14 (Agent Engineering)
**Time:** ~240 minutes

## Obiettivi di apprendimento

- Progettare un ciclo di agent multimodale: percepisci → ragiona → agisci → osserva → ripeti.
- Costruire uno schema di output per il GUI grounding (coordinate di click, digitazione di testo, scroll, drag) che il VLM possa emettere come JSON.
- Confrontare agent solo-screenshot, agent con albero di accessibilità e agent ibridi.
- Impostare la valutazione su un benchmark per agent multimodali su una piccola porzione di VisualWebArena.

## Il problema

Un flusso di lavoro su un sito di prenotazioni: "trovami un volo per Tokyo per il 15 aprile, posto corridoio sotto i $800, prenotalo".

Un agent multimodale deve:

1. Fare uno screenshot del browser.
2. Trasformare screenshot + URL + obiettivo in un piano.
3. Emettere un'azione strutturata: click (a x,y), digitare "Tokyo" (nell'elemento E), scroll verso il basso, select (radio button).
4. Applicare l'azione al browser.
5. Osservare il nuovo stato (lo screenshot successivo).
6. Ripetere finché il compito non è finito.

Ogni passo è una chiamata VLM multimodale. L'output del VLM deve essere JSON analizzabile. Gli errori si accumulano nei passi, quindi il recupero è importante.

## Il concetto

### GUI grounding: la primitiva

Il GUI grounding è: dati uno screenshot e un'istruzione in linguaggio naturale, produrre la coordinata (x, y) su cui cliccare (o un'altra azione).

SeeClick (arXiv:2401.10935) è stato il primo risultato open su larga scala: fine-tuning di un VLM su dati GUI sintetici + reali, con le coordinate prodotte come semplici token di testo. Funziona.

CogAgent (arXiv:2312.08914) ha aggiunto la codifica ad alta risoluzione 1120x1120 per le UI dense. Punteggio: ~84% sulla navigazione web.

Ferret-UI (arXiv:2404.05719) si concentra sulle UI mobile e si integra con i dati di accessibilità di iOS.

Il formato di output è di solito JSON:

```json
{"action": "click", "x": 384, "y": 220, "element_desc": "Search button"}
```

L'`element_desc` aiuta il recupero: se le coordinate si spostano tra uno screenshot e l'altro, il suggerimento semantico permette al sistema di rifare il grounding.

### Schemi di azione

Uno schema di azione tipico ha 6-10 tipi di azione:

- `click`: (x, y)
- `type`: (text, x?, y?)
- `scroll`: (direction, amount)
- `drag`: (x0, y0, x1, y1)
- `select`: (option_index)
- `hover`: (x, y)
- `navigate`: (url)
- `wait`: (ms)
- `done`: (success, explanation)

L'agent emette un'azione per passo. Il wrapper del browser la esegue e restituisce il nuovo stato.

### Solo screenshot contro albero di accessibilità

Due modalità di input:

- Solo screenshot: immagine intera, nessuna informazione strutturale. La più generale; funziona su qualsiasi app.
- Albero di accessibilità: informazioni strutturate di DOM / accessibilità iOS. Molto più affidabile per il grounding; funziona dove l'albero è disponibile.
- Ibrido: entrambi, con l'albero come grounder affidabile per le azioni atomiche e lo screenshot per il contesto semantico.

Gli agent di produzione usano l'ibrido quando possibile. L'automazione del browser (Selenium + accessibilità) ha sempre l'albero; le app desktop a volte sì.

### Memoria a lungo orizzonte

Un flusso di 20 passi genera 20 screenshot. Il contesto del VLM si riempie in fretta. Tre strategie di compressione:

- Summary-chain: ogni 5 passi, riassumi quello che è successo e scarta i vecchi screenshot.
- Skip-frame: tieni il primo, l'ultimo e uno ogni 3 screenshot.
- Log registrato dagli strumenti: esegui le azioni, tieni un log testuale di quello che è stato fatto; non rivedere i vecchi screenshot.

L'API di computer use di Claude usa il pattern del log. Più semplice, più affidabile.

### Uso visivo degli strumenti

ChartAgent (arXiv:2510.04514) introduce l'uso visivo degli strumenti per la comprensione dei grafici: crop, zoom, OCR, chiamata a un rilevatore esterno. L'agent può emettere "crop to region (100, 200, 300, 400) then call OCR" come tool call. Lo strumento restituisce testo; il VLM continua a ragionare.

Questo pattern si generalizza: set-of-mark prompting, annotazione di regioni e strumenti di rilevamento esterni rientrano tutti nello stesso schema "emetti una tool call, ricevi una risposta strutturata".

### I benchmark del 2026

- ScreenSpot-Pro. GUI grounding su ~1k screenshot web. SOTA open Qwen2.5-VL-72B ~85%. Frontiera ~90%.
- VisualWebArena. Compiti web end-to-end (shop, forum, annunci). SOTA open ~20%. Gemini 3 Pro ~27%.
- AgentVista (arXiv:2602.23166). Il benchmark più difficile del 2026. Flussi di lavoro realistici in 12 domini. I modelli di frontiera ottengono 27-40%; i modelli open 10-20%.
- WebArena / WebShop. Benchmark più vecchi; saturati dalla frontiera.

### Perché è ancora difficile

Colli di bottiglia delle prestazioni degli agent:

1. Visual grounding a scala fine. "Clicca la piccola X" fallisce spesso alla risoluzione mobile.
2. Pianificazione a lungo orizzonte. Dopo 10 azioni, l'agent si allontana dall'obiettivo.
3. Recupero dagli errori. Quando un click fallisce (pulsante sbagliato), rilevare e recuperare è raramente presente nei dati di addestramento.
4. Contesto tra pagine. Saltare tra schede o moduli lunghi fa perdere lo stato.

Direzioni di ricerca: architetture di memoria, ripianificazione esplicita, verifica multimodale (corrispondenza dello screenshot per il successo dell'azione).

### Il capstone: costruiscilo

Il compito del capstone: costruire un agent di computer use che:

1. Legge l'HTML + lo screenshot di una pagina finta di un sito di prenotazioni.
2. Pianifica una sequenza di più passi: cerca → seleziona → compila il modulo → invia.
3. Emette azioni JSON conformi allo schema di azione.
4. Si valuta su una porzione fissa di 10 compiti.

La lezione fornisce codice scaffold facile da estendere a un vero browser.

```figure
mm-agent-loop
```

## Usalo

`code/main.py` è lo scaffold del capstone:

- Definizione JSON dello schema di azione (10 azioni: le nove elencate sopra più `screenshot_region`, uno strumento di crop + zoom).
- Stato del browser finto come dict.
- Scheletro del ciclo dell'agent: ricevi lo stato, emetti l'azione, applicala, ripeti.
- Mini-benchmark di 10 compiti (pagine sintetiche) per misurare il tasso di successo end-to-end.
- Hook di recupero dagli errori per quando un'azione fallisce.

## Mettilo in produzione

Questa lezione produce `outputs/skill-multimodal-agent-designer.md`. Dato un prodotto di computer use (dominio, insieme di azioni, obiettivo di valutazione), progetta l'intero ciclo dell'agent, la strategia di memoria, la modalità di grounding e il punteggio atteso sul benchmark.

## Esercizi

1. Lo schema del codice aggiunge uno strumento `screenshot_region` (crop + zoom) alle nove azioni di base. Quali compiti ne traggono beneficio?

2. Leggi AgentVista (arXiv:2602.23166). Descrivi la categoria di compiti più difficile e perché i modelli di frontiera falliscono ancora.

3. Compressione della memoria a lungo orizzonte: progetta una summary-chain con ≤4 screenshot tenuti vivi e un numero qualsiasi registrato nel log.

4. Costruisci un hook di recupero dagli errori: quando un'azione fallisce (pulsante non trovato), cosa fa l'agent dopo?

5. Confronta Claude 4.7 solo-screenshot con Qwen2.5-VL ibrido screenshot + albero di accessibilità su 10 compiti web. Quale vince su quali compiti?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| GUI grounding | "Coordinate di click" | Il modello produce (x,y) per il bersaglio di un'istruzione su uno screenshot |
| Action schema | "Definizioni degli strumenti" | Descrizione JSON delle azioni valide (click, type, scroll, drag) |
| Albero di accessibilità | "DOM strutturato" | Gerarchia della UI leggibile da una macchina, dalle API del browser/iOS |
| Agent ibrido | "Screenshot + albero" | Usa sia l'immagine sia le informazioni strutturate; più affidabile di ciascuno da solo |
| Uso visivo degli strumenti | "Zoom/crop/rilevamento" | L'agent chiama strumenti di visione esterni (OCR, rilevamento) a metà piano |
| Summary-chain | "Compressione della memoria" | Riassunti testuali periodici sostituiscono la lunga cronologia di screenshot |
| VisualWebArena | "Bench web E2E" | Benchmark del 2024 per compiti web end-to-end |
| AgentVista | "Bench difficile del 2026" | Flussi di lavoro realistici in 12 domini; persino Gemini 3 Pro ottiene ~30% |

## Letture consigliate

- [Cheng et al. — SeeClick (arXiv:2401.10935)](https://arxiv.org/abs/2401.10935)
- [Hong et al. — CogAgent (arXiv:2312.08914)](https://arxiv.org/abs/2312.08914)
- [You et al. — Ferret-UI (arXiv:2404.05719)](https://arxiv.org/abs/2404.05719)
- [ChartAgent (arXiv:2510.04514)](https://arxiv.org/abs/2510.04514)
- [Koh et al. — VisualWebArena (arXiv:2401.13649)](https://arxiv.org/abs/2401.13649)
- [AgentVista (arXiv:2602.23166)](https://arxiv.org/abs/2602.23166)
