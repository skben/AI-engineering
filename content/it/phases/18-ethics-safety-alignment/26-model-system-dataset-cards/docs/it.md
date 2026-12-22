# Model card, system card e dataset card

> Tre formati di documentazione strutturano la trasparenza dell'AI. Model Card (Mitchell et al. 2019): etichette nutrizionali per i modelli, con dati di addestramento, analisi quantitative disaggregate, considerazioni etiche e avvertenze; solo lo 0.3% delle model card su Hugging Face documenta considerazioni etiche (Oreamuno et al. 2023). Datasheets for Datasets (Gebru et al. 2018, CACM): motivazione, composizione, processo di raccolta, etichettatura, distribuzione, manutenzione; analogia con i datasheet dell'elettronica. Data Card (Pushkarna et al., Google 2022): dettaglio modulare a strati (telescopico, periscopico, microscopico) come oggetti di confine per lettori diversi. Sviluppi 2024-2025: generazione automatica tramite LLM (CardGen, Liu et al. 2024); il dettaglio della model card è correlato a un aumento fino al 29% dei download su HF (Liang et al. 2024); attestazioni verificabili (Laminator, Duddu et al. 2024); aggiunte di rendicontazione di sostenibilità per carbonio/acqua (Jouneaux et al. luglio 2025); card normative UE/ISO in arrivo. System Card (Sidhpurwala 2024; trasparenza a livello di sistema di Meta; "Blueprints of Trust" arXiv:2509.20394): documentazione end-to-end del sistema AI che copre capacità di sicurezza, protezione dalla prompt injection, rilevamento dell'esfiltrazione di dati, allineamento con i valori umani.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, model-card + datasheet + system-card generator)
**Prerequisites:** Phase 18 · 18 (safety frameworks), Phase 18 · 24 (regulatory)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere la model card originale di Mitchell et al. 2019 e il datasheet di Gebru et al. 2018.
- Descrivere la stratificazione telescopica/periscopica/microscopica delle Data Card.
- Descrivere le System Card e la loro copertura end-to-end.
- Enunciare tre sviluppi 2024-2025 (generazione automatica, attestazioni verificabili, rendicontazione di sostenibilità).

## Il problema

I quadri normativi (Lezione 24) e le policy di sicurezza dei laboratori (Lezione 18) richiedono entrambi documentazione. I formati di documentazione si sono evoluti dal livello del modello (model card) a quello del dataset (datasheet) a quello del sistema (system card). Ciascuno risponde a un diverso ambito di trasparenza. Il lavoro di automazione e di attestazione verificabile del 2024-2025 affronta il problema di adozione di lunga data.

## Il concetto

### Model Card (Mitchell et al. 2019)

Sezioni:
- Dettagli del modello.
- Uso previsto.
- Fattori (fattori demografici o ambientali rilevanti per la valutazione).
- Metriche.
- Dati di valutazione.
- Dati di addestramento.
- Analisi quantitative (disaggregate per fattori).
- Considerazioni etiche.
- Avvertenze e raccomandazioni.

Problema di adozione: l'audit di Oreamuno et al. 2023 sulle model card di Hugging Face ha rilevato che solo lo 0.3% documenta considerazioni etiche.

### Datasheets for Datasets (Gebru et al. 2018)

Analogia con i datasheet dell'elettronica. Sezioni:
- Motivazione (perché è stato creato il dataset).
- Composizione (che cosa contiene).
- Processo di raccolta (come è stato assemblato).
- Etichettatura (se applicabile).
- Usi (previsti, vietati, rischi).
- Distribuzione.
- Manutenzione.

Pubblicato su CACM 2021. Il datasheet è la documentazione a monte; la model card dipende dall'accuratezza del datasheet.

### Data Card (Pushkarna et al., Google 2022)

Dettaglio modulare a strati. Tre livelli di zoom:
- **Telescopico.** Riepilogo di alto livello per non esperti.
- **Periscopico.** Panoramica di livello intermedio per chi pratica il ML.
- **Microscopico.** Documentazione dettagliata a livello di feature per gli auditor.

Inquadramento come oggetto di confine: lettori diversi ricavano informazioni diverse dallo stesso documento.

### System Card

Ambito: sistema AI end-to-end, che include modello + stack di sicurezza + contesto di deployment. Le sezioni tipiche comprendono:
- Capacità di sicurezza.
- Protezione dalla prompt injection.
- Rilevamento dell'esfiltrazione di dati.
- Allineamento con i valori umani dichiarati.
- Risposta agli incidenti.

Sidhpurwala 2024 e il lavoro di Meta sulla trasparenza a livello di sistema. "Blueprints of Trust" (arXiv:2509.20394) formalizza la System Card come complemento a livello di deployment delle Model Card.

### Sviluppi 2024-2025

- **CardGen (Liu et al. 2024).** Generazione automatica di model card tramite LLM; riporta una maggiore oggettività di molte card scritte da umani sui campi standardizzati di Mitchell 2019.
- **Correlazione con i download (Liang et al. 2024).** Model card dettagliate sono correlate a tassi di download fino al 29% più alti su HF: la pressione all'adozione è ora guidata dal mercato, non solo dalla conformità.
- **Laminator (Duddu et al. 2024).** Attestazioni verificabili tramite TEE hardware / firme crittografiche: permette alla model card di portare una prova dell'affermazione, non solo l'affermazione.
- **Sostenibilità (Jouneaux et al. luglio 2025).** Aggiunte per impronta di carbonio, acqua ed energia di calcolo; standard ISO in arrivo.
- **Card normative.** Il capitolo Trasparenza del Codice di buone pratiche GPAI dell'EU AI Act (Lezione 24) richiede le model card come artefatto di conformità.

### Dove si colloca nella Phase 18

Le lezioni 24-25 sono gli strati normativo e dei CVE. La Lezione 26 è lo strato della documentazione. La Lezione 27 è la governance dei dati di addestramento, a monte del datasheet. La Lezione 28 è l'ecosistema di ricerca che produce le valutazioni citate nelle card.

```figure
an-card-scopes
```

## Usalo

`code/main.py` genera una model card, un datasheet e una system card minimi per un deployment giocattolo. Ognuno segue la struttura canonica delle sezioni. Puoi ispezionare il formato e confrontare i tre ambiti.

## Mettilo in produzione

Questa lezione produce `outputs/skill-card-audit.md`. Data una model card, un datasheet o una system card, ne verifica la copertura delle sezioni, la disaggregazione numerica e la presenza di attestazioni verificabili.

## Esercizi

1. Esegui `code/main.py`. Ispeziona le card generate. Individua le sezioni deboli (solo segnaposto) e specifica quali evidenze le rafforzerebbero.

2. Estendi la model card con un'analisi quantitativa disaggregata su due gruppi demografici (Lezione 20).

3. Leggi Oreamuno et al. 2023 sul tasso di adozione dello 0.3%. Proponi una modifica strutturale alla specifica della model card che aumenterebbe l'adozione delle considerazioni etiche.

4. Laminator (Duddu et al. 2024) usa i TEE per le attestazioni verificabili. Progetta un campo della model card che porti un'attestazione crittografica del risultato di una valutazione e descrivi il ruolo del verificatore.

5. Scrivi una System Card (System Card, non Model Card) per uno dei tuoi progetti passati o per un deployment ipotetico. Individua la sezione di maggior valore per gli auditor di terze parti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Model Card | "la card di Mitchell" | Documentazione standard di Mitchell et al. 2019 per i modelli ML |
| Datasheet | "il datasheet di Gebru" | Documentazione standard di Gebru et al. 2018 per i dataset |
| Data Card | "la card di Pushkarna" | Documentazione modulare a strati dei dati di Google 2022 |
| System Card | "la card del deployment" | Documentazione end-to-end del sistema AI, stack di sicurezza incluso |
| Oggetto di confine | "lettori diversi, un solo documento" | Inquadramento delle Data Card: lo stesso documento serve pubblici diversi |
| Attestazione verificabile | "l'attestazione di Laminator" | Prova crittografica o TEE allegata a un'affermazione della documentazione |
| Campo di sostenibilità | "impronta di carbonio / acqua" | Aggiunta emergente del 2025 per la contabilità ambientale |

## Letture consigliate

- [Mitchell et al. — Model Cards for Model Reporting (arXiv:1810.03993, FAT* 2019)](https://arxiv.org/abs/1810.03993) — la model card canonica
- [Gebru et al. — Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) — il paper sul datasheet
- [Pushkarna et al. — Data Cards (Google 2022)](https://arxiv.org/abs/2204.01075) — documentazione dei dati a strati
- [Sidhpurwala et al. — Blueprints of Trust (arXiv:2509.20394)](https://arxiv.org/abs/2509.20394) — formalizzazione della System Card
