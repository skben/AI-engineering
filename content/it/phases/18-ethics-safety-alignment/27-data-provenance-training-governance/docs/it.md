# Provenienza dei dati e governance dei dati di addestramento

> L'EU AI Act richiede standard di opt-out leggibili da macchina per i GPAI entro agosto 2025 (tramite l'eccezione TDM della Direttiva europea sul copyright). Il California AB 2013 (firmato nel 2024), sulla trasparenza dei dati di addestramento dell'AI generativa, impone agli sviluppatori di pubblicare un riepilogo dei dataset con 12 campi obbligatori. Allineamento delle DPA nel 2025 sul legittimo interesse: la DPC irlandese (21 maggio 2025) accetta, dopo il parere dell'EDPB, l'addestramento di LLM da parte di Meta sui contenuti pubblici di adulti UE/SEE di prima parte, con garanzie; il Tribunale regionale superiore di Colonia (23 maggio 2025) respinge l'ingiunzione; la DPA di Amburgo rinuncia alla procedura d'urgenza; l'ICO del Regno Unito (23 settembre 2025) emette una risposta regolatoria positiva sulle garanzie di LinkedIn per l'addestramento AI (trasparenza, opt-out semplificato, finestre di opposizione estese) e continua il monitoraggio, senza un'autorizzazione formale. L'ANPD brasiliana (2 luglio 2024) ha sospeso il trattamento dei dati da parte di Meta per insufficiente trasparenza informativa; la misura preventiva è stata revocata il 30 agosto 2024 dopo che Meta ha presentato un piano di conformità. Il problema chiave dell'irreversibilità: i framework di consenso ai cookie sono pensati per un tracciamento in tempo reale e reversibile; una volta che i dati sono nei pesi del modello, la cancellazione chirurgica è impossibile, e per le reti neurali addestrate non esiste un diritto alla cancellazione GDPR praticabile. La finestra di conformità è il momento della raccolta. La Data Provenance Initiative (dataprovenance.org, Longpre, Mahari, Lee et al., "Consent in Crisis", luglio 2024): un audit su larga scala mostra il rapido declino del patrimonio comune di dati per l'AI, perché gli editori aggiungono restrizioni robots.txt.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, 12-field California AB 2013 scaffolding generator)
**Prerequisites:** Phase 18 · 24 (regulatory), Phase 18 · 26 (cards)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere i 12 campi obbligatori del California AB 2013 per la trasparenza dei dati di addestramento dell'AI generativa.
- Illustrare la posizione delle DPA nel 2025 sull'addestramento di LLM basato sul legittimo interesse (DPC irlandese, ICO britannico, Amburgo, Colonia).
- Descrivere il problema dell'irreversibilità: perché il diritto alla cancellazione del GDPR non ha un equivalente pratico per le reti neurali addestrate.
- Enunciare il risultato di "Consent in Crisis" della Data Provenance Initiative.

## Il problema

La governance dei dati di addestramento sta a monte di ogni model card (Lezione 26) e di ogni obbligo normativo (Lezione 24). Nel 2024-2025 il quadro regolatorio si è consolidato su tre principi: infrastruttura di opt-out, divulgazione per singolo dataset e accomodamenti basati sul legittimo interesse per i dati pubblicamente disponibili. I provider che non si conformano al momento della raccolta non possono rimediare a valle.

## Il concetto

### California AB 2013

Firmato nel 2024. La documentazione deve essere pubblicata entro il 1° gennaio 2026 per i sistemi rilasciati a partire dal 1° gennaio 2022. La Sezione 3111(a) impone agli sviluppatori di pubblicare un riepilogo di alto livello dei dataset usati nell'addestramento, con 12 voci previste dalla legge:
1. Fonti o proprietari dei dataset.
2. Descrizione di come i dataset sostengono lo scopo previsto del sistema AI.
3. Numero di data point nei dataset (sono accettati intervalli generali; stime per i dataset dinamici).
4. Descrizione dei tipi di data point (tipi di etichetta per i dataset etichettati; caratteristiche generali per quelli non etichettati).
5. Se i dataset includono dati protetti da copyright, marchio o brevetto, oppure sono interamente di pubblico dominio.
6. Se i dataset sono stati acquistati o concessi in licenza.
7. Se i dataset includono informazioni personali (ai sensi del Cal. Civ. Code §1798.140(v)).
8. Se i dataset includono informazioni aggregate sui consumatori (ai sensi del Cal. Civ. Code §1798.140(b)).
9. Pulizia, elaborazione o altre modifiche da parte dello sviluppatore, con lo scopo previsto.
10. Periodo in cui i dati sono stati raccolti, con avviso se la raccolta è in corso.
11. Date in cui i dataset sono stati usati per la prima volta durante lo sviluppo.
12. Se il sistema usa, o usa in modo continuativo, la generazione di dati sintetici.

La voce 12 (dati sintetici) è nuova rispetto ai datasheet di Gebru et al. 2018. La voce 7 (informazioni personali) fa scattare gli obblighi del Privacy Rights Act (CPRA). La legge esenta i sistemi di sicurezza/integrità, di gestione degli aeromobili e di sicurezza nazionale solo federale (Sezione 3111(b)).

### EU AI Act (Lezione 24) e opt-out TDM

L'eccezione di text-and-data-mining della Direttiva europea sul copyright consente l'addestramento su contenuti pubblicamente disponibili, a meno che il titolare dei diritti non eserciti l'opt-out. Il capitolo sul copyright del Code of Practice GPAI dell'EU AI Act richiede ai provider GPAI di rispettare i segnali di opt-out leggibili da macchina (robots.txt, la dichiarazione C2PA "No AI Training", ecc.).

### Convergenza delle DPA nel 2025 sul legittimo interesse

DPC irlandese (21 maggio 2025): il piano di Meta di addestrare su contenuti pubblici di prima parte degli utenti adulti UE/SEE è accettato con garanzie, dopo il parere dell'EDPB. Il Tribunale regionale superiore di Colonia (23 maggio 2025) respinge l'ingiunzione contro Meta: l'opt-out è sufficiente. La DPA di Amburgo rinuncia alla procedura d'urgenza per coerenza a livello UE. L'ICO del Regno Unito (23 settembre 2025) ha emesso una risposta regolatoria positiva, non un'autorizzazione formale, sulla ripresa dell'addestramento AI da parte di LinkedIn con garanzie analoghe e monitoraggio continuo.

Il principio convergente: il legittimo interesse può giustificare l'addestramento su contenuti pubblici di prima parte con opt-out. Il consenso non è richiesto.

### L'ANPD brasiliana (luglio 2024)

Ha sospeso il trattamento dei dati degli utenti brasiliani da parte di Meta per l'addestramento AI, per insufficiente trasparenza informativa. Esito diverso da quello delle DPA UE: l'ANPD ha dato priorità alla trasparenza rispetto all'ammissibilità del legittimo interesse.

### Il problema dell'irreversibilità

Il consenso ai cookie è stato pensato per un tracciamento in tempo reale e reversibile. I dati di addestramento sono diversi: una volta entrati nei pesi del modello, la cancellazione chirurgica non è possibile. Riaddestrare da zero è l'unico rimedio completo, ed è proibitivamente costoso.

Rimedi parziali:
- **Unlearning.** Rimozione approssimata, misurata con la MIA (Lezione 22).
- **Localizzazione basata sulle influence function.** Individua i pesi più influenzati dai dati e li aggiorna in modo selettivo.
- **Soppressione tramite fine-tuning.** Addestra il modello a rifiutare output derivati dai dati.

Nessuno risolve del tutto il problema. La finestra di conformità è il momento della raccolta.

### Data Provenance Initiative

dataprovenance.org. Longpre, Mahari, Lee et al. "Consent in Crisis" (luglio 2024): audit su larga scala del patrimonio comune di dati di addestramento per l'AI. Risultato: gli editori aggiungono restrizioni robots.txt a un ritmo crescente. Il patrimonio comune apertamente utilizzabile per l'addestramento si sta restringendo rapidamente. Tra il 2023 e il 2024 circa il 25% delle principali fonti di addestramento ha aggiunto una qualche restrizione. Implicazione: la disponibilità futura dei dati di addestramento dipende da nuovi paradigmi di acquisizione (licenze, generazione sintetica, partecipazione incentivata).

### Dove si colloca nella Phase 18

La Lezione 26 riguarda la documentazione a livello di modello. La Lezione 27 riguarda la governance a livello di dataset. Insieme definiscono il livello di trasparenza. La Lezione 28 mappa l'ecosistema di ricerca che lavora su queste questioni.

```figure
an-provenance-oneway
```

## Usalo

`code/main.py` genera uno scheletro di riepilogo a 12 campi di un dataset giocattolo, conforme al California AB 2013. Puoi compilare i campi e osservare quali fanno scattare obblighi successivi in materia di privacy o copyright.

## Mettilo in produzione

Questa lezione produce `outputs/skill-provenance-check.md`. Dato un dataset usato nell'addestramento, verifica la copertura dei 12 campi dell'AB 2013, la conformità dell'infrastruttura di opt-out, l'allineamento con le DPA e la valutazione del rischio di irreversibilità.

## Esercizi

1. Esegui `code/main.py`. Produci un riepilogo a 12 campi per un dataset giocattolo e individua quali campi sono specificati in modo insufficiente.

2. L'opt-out TDM della Direttiva europea sul copyright è leggibile da macchina. Proponi un formato standard per il segnale di opt-out e confrontalo con robots.txt e con C2PA "No AI Training".

3. Leggi "Consent in Crisis" della Data Provenance Initiative (luglio 2024). Descrivi le tre categorie di contenuto che si restringono più in fretta e sostieni una conseguenza economica.

4. L'allineamento delle DPA nel 2025 accetta il legittimo interesse per l'addestramento su contenuti pubblici. Costruisci uno scenario in cui il legittimo interesse non basterebbe e individua la base giuridica di cui avrebbe bisogno un provider.

5. Abbozza un manifest di provenienza dei dati di addestramento che si componga con i campi dell'AB 2013 e con una catena di provenienza firmata C2PA per ogni dataset. Individua un ostacolo tecnico e uno giuridico.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| AB 2013 | "la legge californiana" | Trasparenza dei dati di addestramento dell'AI generativa; 12 campi obbligatori |
| Eccezione TDM | "text-and-data-mining" | Eccezione della Direttiva europea sul copyright per i dati di addestramento, con opt-out |
| Legittimo interesse | "la base UE" | Base giuridica dell'Articolo 6 GDPR che può giustificare l'addestramento su contenuti pubblici |
| Segnale di opt-out | "divieto di addestramento leggibile da macchina" | robots.txt, C2PA "No AI Training", TDM.Reservation |
| Irreversibilità | "non si può disaddestrare" | I dati nei pesi del modello non sono rimovibili in modo chirurgico |
| Unlearning | "rimozione approssimata" | Interventi post-addestramento per ridurre la dipendenza del modello da dati specifici |
| Consent in Crisis | "l'audit della DPI" | Risultato di luglio 2024: restrizioni robots.txt in accelerazione |

## Letture consigliate

- [California AB 2013](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202320240AB2013) — legge sulla trasparenza dei dati di addestramento dell'AI generativa
- [EU AI Act + GPAI Code of Practice (Lezione 24)](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) — capitolo sul copyright
- [Longpre, Mahari, Lee et al. — Consent in Crisis (dataprovenance.org, luglio 2024)](https://www.dataprovenance.org/consent-in-crisis-paper) — audit della DPI
- [IAPP — EU Digital Omnibus GDPR amendments (2025)](https://iapp.org/news/a/eu-digital-omnibus-amendments-to-gdpr-to-facilitate-ai-training-miss-the-mark) — contesto regolatorio
