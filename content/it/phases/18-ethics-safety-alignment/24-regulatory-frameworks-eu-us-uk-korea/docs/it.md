# Quadri normativi: UE, USA, Regno Unito, Corea

> Quattro regimi normativi principali definiscono il panorama della governance dell'AI nel 2026. EU AI Act (in vigore dal 1 agosto 2024): pratiche vietate e alfabetizzazione sull'AI dal 2 febbraio 2025; obblighi GPAI dal 2 agosto 2025; piena applicabilità e trasparenza dell'articolo 50 dal 2 agosto 2026; GPAI preesistenti e sistemi ad alto rischio integrati dal 2 agosto 2027; sanzioni fino a 15M EUR o al 3% del fatturato globale. Codice di buone pratiche GPAI (10 luglio 2025): tre capitoli (Trasparenza, Copyright, Sicurezza e protezione) e 12 impegni; l'applicazione inizia ad agosto 2026. UK AISI -> AI Security Institute (febbraio 2025): il cambio di nome segnala un ambito più ristretto. US AISI -> CAISI (giugno 2025): Center for AI Standards and Innovation presso il NIST; spostamento verso una linea a favore della crescita. Legge quadro coreana sull'AI (approvata a dicembre 2024, in vigore da gennaio 2026): l'articolo 12 istituisce l'AISI presso il MSIT; impone rappresentanti locali alle aziende AI straniere, valutazione del rischio e misure di sicurezza per l'AI ad alto impatto e generativa.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 · 18 (frontier frameworks), Phase 18 · 27 (data governance)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere i livelli di rischio dell'EU AI Act (vietato, alto rischio, uso generale, rischio limitato) e la cronologia agosto 2025 / agosto 2026 / agosto 2027.
- Descrivere i tre capitoli del Codice di buone pratiche GPAI e quali fornitori vincola ciascuno.
- Descrivere i cambi di nome del 2025: UK AISI -> AI Security Institute; US AISI -> CAISI; che cosa implica ciascuno sulla direzione della politica.
- Enunciare la disposizione centrale della legge quadro coreana sull'AI.

## Il problema

I framework dei laboratori (Lezione 18) sono volontari. I quadri normativi sono obbligatori. Il periodo 2024-2026 ha visto entrare in vigore la prima ondata di regolamentazione organica dell'AI. Chi fa il deploy deve mappare i controlli tecnici sugli obblighi normativi; la mappatura cambia da giurisdizione a giurisdizione.

## Il concetto

### EU AI Act

**In vigore dal 1 agosto 2024.** Struttura a livelli di rischio:

- **Pratiche vietate** (articolo 5). Social scoring, identificazione biometrica remota in tempo reale in pubblico (con eccezioni per le forze dell'ordine), manipolazione sfruttatrice di gruppi vulnerabili. Applicate dal 2 febbraio 2025.
- **Sistemi ad alto rischio** (allegato III). Lavoro, istruzione, credito, forze dell'ordine, giustizia, migrazione. Richiedono valutazione di conformità, gestione del rischio, logging, trasparenza.
- **Modelli AI per finalità generali (GPAI)**. Applicati dal 2 agosto 2025. Tutti i fornitori GPAI hanno obblighi; i GPAI a rischio sistemico (>1e25 FLOP di calcolo di addestramento) ne hanno di ulteriori.
- **Sistemi a rischio limitato**. Obblighi di trasparenza ai sensi dell'articolo 50 (etichettatura dei contenuti generati dall'AI). Applicati dal 2 agosto 2026.

Cronologia:
- 2 feb 2025: pratiche vietate + alfabetizzazione sull'AI.
- 2 ago 2025: GPAI + governance.
- 2 ago 2026: piena applicabilità + trasparenza dell'articolo 50 + sanzioni fino a 15M EUR / 3% del fatturato globale.
- 2 ago 2027: GPAI preesistenti + alto rischio integrato.

La Commissione ha proposto alla fine del 2025 di adeguare la cronologia dell'alto rischio a 16 mesi.

### Codice di buone pratiche GPAI

Pubblicato il 10 luglio 2025. Tre capitoli:

- **Trasparenza.** Tutti i fornitori GPAI.
- **Copyright.** Tutti i fornitori GPAI.
- **Sicurezza e protezione.** Fornitori GPAI a rischio sistemico (stimati 5-15 aziende).

12 impegni in totale. Una Signatory Taskforce presieduta dall'AI Office gestisce l'attuazione. L'applicazione inizia il 2 agosto 2026; fino ad allora è accettata la conformità in buona fede.

### Codice di trasparenza per l'articolo 50

Prima bozza il 17 dicembre 2025. Seconda bozza marzo 2026. Versione finale giugno 2026. Copre l'etichettatura dei contenuti generati dall'AI, deepfake inclusi: lo strato normativo che richiede la tecnologia di watermarking della Lezione 23.

### UK AI Security Institute (febbraio 2025)

Rinominato da AI Safety Institute. Il cambio di nome restringe l'ambito: abbandona le cornici di bias algoritmico e libertà di parola; si concentra sulla sicurezza delle capacità di frontiera. Ha reso open source lo strumento di valutazione Inspect (maggio 2024). Collabora con Redwood (Lezione 10) sui safety case di controllo.

### US CAISI (giugno 2025)

L'amministrazione Trump trasforma l'AI Safety Institute del NIST nel Center for AI Standards and Innovation. Spostamento verso "politiche AI a favore della crescita" secondo i commenti del VP Vance al Paris AI Action Summit. Minore enfasi sulla valutazione pre-deployment; enfasi su standard e sostegno all'innovazione. Contrappeso interno alla postura regolatoria dell'EU AI Act. Nel 2026 il NIST lo ha rinominato di nuovo in Center for Advancing Innovation and Standards for Super Intelligence (CAISSI).

### Legge quadro coreana sull'AI

Approvata a dicembre 2024. Promulgata a gennaio 2025. In vigore da gennaio 2026. Consolida 19 progetti di legge separati sull'AI.

L'articolo 12 istituisce un AISI presso il Ministero della Scienza e delle ICT (MSIT). Impone:
- Rappresentanti locali per le aziende AI straniere che operano in Corea.
- Valutazione del rischio per i sistemi AI "ad alto impatto".
- Misure di sicurezza per l'AI generativa e per l'AI ad alto impatto.

Prima giurisdizione asiatica con una regolamentazione orizzontale organica dell'AI.

### Dinamiche tra giurisdizioni

- UE: rigorosa, a livelli di rischio, sanzioni pesanti. Riferimento per la regolamentazione affine alla privacy.
- USA: favorevole all'innovazione, decentralizzata, gli stati (ad esempio California AB 2013, Lezione 27) colmano le lacune federali.
- Regno Unito: focus ristretto sulla sicurezza, forte infrastruttura di valutazione.
- Corea: guidata dal MSIT, focalizzata sui fornitori stranieri.

Filosofie regolatorie in competizione. Chi fa deploy in più giurisdizioni deve rispettare la più rigorosa, che nel 2026 è tipicamente l'EU AI Act.

### Dove si colloca nella Phase 18

La Lezione 18 è governance volontaria dei laboratori; la Lezione 24 è normativa; la Lezione 25 è una classe emergente di CVE per i sistemi AI; le lezioni 26-27 trattano la documentazione (card) e la governance dei dati di addestramento.

```figure
an-eu-act-timeline
```

## Usalo

Nessun codice. Leggi le fonti primarie dell'EU AI Act: il testo del regolamento, il Codice di buone pratiche GPAI, il framework Inspect dell'UK AISI. Mappa il tuo deployment sugli obblighi applicabili per ciascuna giurisdizione.

## Mettilo in produzione

Questa lezione produce `outputs/skill-regulatory-map.md`. Data la descrizione di un deployment, ne mappa le giurisdizioni applicabili, le classificazioni di livello in ciascuna, gli obblighi per giurisdizione e la struttura delle scadenze.

## Esercizi

1. Leggi l'EU AI Act (regolamento 2024/1689) e il Codice di buone pratiche GPAI (10 luglio 2025). Individua tre obblighi che si applicano a ogni fornitore GPAI e tre che si applicano solo ai GPAI a rischio sistemico.

2. Un deployment è realizzato da un'azienda statunitense, gira su infrastruttura UE e serve utenti coreani. Le regole di quali tre giurisdizioni si applicano, e quale regola vincola su ciascuna questione sostanziale?

3. Il cambio di nome dell'UK AI Security Institute restringe l'ambito. Argomenta a favore e contro l'inquadramento più ristretto. Individua l'ipotesi di policy da cui dipende ciascuna posizione.

4. L'inquadramento "a favore della crescita" del CAISI è una svolta rispetto al modello degli istituti per la sicurezza dell'AI del 2022-2024. Individua due cambiamenti di policy misurabili che ne seguirebbero.

5. La legge quadro coreana sull'AI richiede rappresentanti locali per i fornitori stranieri. Descrivi le implicazioni operative per un'azienda della Bay Area che serve utenti coreani.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| EU AI Act | "il regolamento" | Regolamentazione orizzontale dell'AI a livelli di rischio; in vigore da ago 2024 |
| GPAI | "AI per finalità generali" | Grandi foundation model; il sottoinsieme a rischio sistemico ha obblighi aggiuntivi |
| Articolo 50 | "obblighi di trasparenza" | Etichettatura dei contenuti generati dall'AI; si applica da ago 2026 |
| UK AISI | "AI Security Institute" | Rinominato a feb 2025; focus più ristretto sulla sicurezza di frontiera |
| CAISI | "centro USA per gli standard AI" | Rinominato a giu 2025 da AI Safety Institute; linea a favore della crescita; rinominato CAISSI nel 2026 |
| Legge quadro coreana sull'AI | "regolamentazione orizzontale MSIT" | Prima legge organica asiatica sull'AI; in vigore da gen 2026 |
| GPAI a rischio sistemico | "la soglia di 1e25 FLOP" | Livello con obblighi aggiuntivi; stimate 5-15 aziende vincolate |

## Letture consigliate

- [EU AI Act text (Regulation 2024/1689)](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) — il regolamento e la cronologia
- [GPAI Code of Practice (10 July 2025)](https://digital-strategy.ec.europa.eu/en/library/final-version-general-purpose-ai-code-practice) — codice in tre capitoli
- [UK AI Security Institute (renamed Feb 2025)](https://www.gov.uk/government/organisations/ai-security-institute) — pagina ufficiale
- [CSET — South Korea AI Framework Act Analysis (2025)](https://cset.georgetown.edu/publication/south-korea-ai-law-2025/) — analisi del quadro coreano
