# CAIS, CAISSI (già CAISI) e rischio su scala societaria

> CAISSI è il Center for Advancing Innovation and Standards for Super Intelligence, un centro del governo statunitense all'interno del NIST che gestisce accordi volontari con i laboratori di IA e valutazioni di capacità non classificate. Si chiamava CAISI, Center for AI Standards and Innovation, finché il NIST non l'ha rinominato nel 2026. Viene spesso confuso con CAIS, il Center for AI Safety, un'organizzazione non profit che studia il rischio dell'IA su scala societaria. Questa lezione separa i due e mappa che cosa fa ciascuno. Il Center for AI Safety (CAIS, San Francisco, fondato nel 2022 da Hendrycks e Zhang) pubblica il framework dei quattro rischi (uso malevolo, corse all'IA, rischi organizzativi, IA fuori controllo) e la dichiarazione di maggio 2023 sul rischio di estinzione firmata da centinaia di professori e dirigenti di aziende. Rilasci 2026 di CAIS: AI Dashboard per la valutazione dei modelli di frontiera, Remote Labor Index (con Scale AI), Superintelligence Strategy Paper, newsletter AI Frontiers. Un'entità distinta: il Center for Advancing Innovation and Standards for Super Intelligence (CAISSI, già CAISI) del NIST, con accordi volontari rivolti al governo USA e valutazioni di capacità non classificate focalizzate sui rischi cyber, biologici e di armi chimiche. CAIS indica il rischio organizzativo come uno dei quattro rischi di primo livello: cultura della sicurezza, audit rigorosi, difese a più livelli e sicurezza delle informazioni sono fondamentali ma vengono regolarmente sacrificati alla velocità di deployment. La SB-53 della California, se firmata, sarebbe la prima regolamentazione sul rischio catastrofico a livello di stato USA.

**Type:** Learn
**Languages:** Python (stdlib, four-risk inventory and mitigation matcher), TypeScript
**Prerequisites:** Phase 15 · 19 (RSP), Phase 15 · 20 (PF + FSF)
**Time:** ~45 minutes

## Il problema

Le Lezioni 19 e 20 hanno trattato le policy di scaling interne ai laboratori. La Lezione 21 ha trattato la valutazione indipendente delle capacità. Questa lezione tratta la terza prospettiva: le organizzazioni della società civile e del governo che plasmano il dibattito pubblico e la base normativa sul rischio catastrofico dell'IA.

Contano due entità distinte. CAIS è un'organizzazione di ricerca non profit che pubblica framework per ragionare sul rischio dell'IA e coordina dichiarazioni pubbliche. CAISSI è un centro del governo USA all'interno del NIST che gestisce accordi volontari con i laboratori e valutazioni di capacità non classificate. I nomi fanno rima; le missioni non si sovrappongono. Un professionista dovrebbe conoscerle entrambe.

Il contenuto pratico: il framework dei quattro rischi di CAIS è la tassonomia del rischio su scala societaria più citata in letteratura. La cultura della sicurezza e il rischio organizzativo sono uno di quei quattro, ed è quello più direttamente sotto il controllo di un professionista. La SB-53 (California) sarebbe la prima regolamentazione sul rischio catastrofico a livello di stato USA, se firmata; l'inquadramento del disegno di legge conta perché, nella politica tecnologica USA, la regolamentazione a livello statale ha storicamente anticipato l'azione federale.

## Il concetto

### CAIS — Center for AI Safety

- Fondato: 2022 a San Francisco, da Dan Hendrycks e Oliver Zhang. Hendrycks è Executive and Research Director; Zhang è Managing Director.
- Stato: organizzazione non profit 501(c)(3).
- Risultato notevole del 2023: dichiarazione sul rischio di estinzione, cofirmata da centinaia di ricercatori e CEO. Recita: "Mitigare il rischio di estinzione causato dall'IA dovrebbe essere una priorità globale insieme ad altri rischi su scala societaria come le pandemie e la guerra nucleare."
- Risultati 2026: AI Dashboard per la valutazione dei modelli di frontiera, Remote Labor Index (insieme a Scale AI), Superintelligence Strategy Paper, newsletter AI Frontiers.

### Il framework dei quattro rischi

Il framework di CAIS raggruppa il rischio catastrofico dell'IA in quattro categorie di primo livello:

1. **Uso malevolo**: un malintenzionato usa l'IA per causare danni (sintesi di armi biologiche, disinformazione, attacchi informatici).
2. **Corse all'IA**: la pressione competitiva tra laboratori, aziende o nazioni spinge il deployment oltre il punto in cui è sicuro.
3. **Rischi organizzativi**: le dinamiche interne di un laboratorio (fallimenti della cultura della sicurezza, audit insufficienti, sicurezza con poche risorse) producono un cattivo deployment.
4. **IA fuori controllo (rogue AI)**: un'IA sufficientemente capace persegue obiettivi in conflitto con il benessere umano.

Non è l'unica tassonomia; è la più citata. Le categorie non si escludono a vicenda: un'IA fuori controllo prodotta da un'organizzazione che ha sacrificato l'audit alla velocità in una corsa è tutte e quattro.

### Dove vive il rischio organizzativo

Delle quattro categorie, il rischio organizzativo è il più azionabile per i professionisti. La cultura della sicurezza di un laboratorio, il rigore degli audit, la stratificazione delle difese e la sicurezza delle informazioni decidono se il suo modello esce con i controlli delle Lezioni 10–18 davvero in atto, oppure se quei controlli sono voci di checklist che nessuno ha verificato.

Le leve concrete del rischio organizzativo:

- **Cultura della sicurezza**: i membri del team si sentono in grado di sollevare una preoccupazione senza costi per la carriera? I sondaggi di CAIS rilevano che è un forte predittore delle altre leve.
- **Audit rigorosi**: esterni e interni. Gli audit solo interni producono rapporti ottimistici.
- **Difese a più livelli**: nessun livello da solo è sufficiente (il tema ricorrente della Fase 15).
- **Sicurezza delle informazioni**: fughe dei pesi del modello, dei dati di valutazione, delle tecniche di elusione dei monitor. RAND SL-4 nella Lezione 19 è uno standard specifico.

### CAISSI — Center for Advancing Innovation and Standards for Super Intelligence

- Opera all'interno del NIST. Si chiamava Center for AI Standards and Innovation (CAISI) fino al 2026, quando il NIST ha adottato il termine "super intelligence" ai sensi dell'Executive Order 14434 (29 settembre 2026).
- Gestisce accordi volontari con i laboratori di frontiera.
- Pubblica valutazioni di capacità non classificate focalizzate sui rischi cyber, biologici e di armi chimiche.
- Distinto da CAIS; gli acronimi collidono; controlla l'URL (nist.gov) per confermare quale dei due stai leggendo.

Il ruolo di CAISSI è la controparte pubblica, rivolta al governo, degli ingaggi privati di METR con i laboratori (Lezione 21). I rapporti di CAISSI non sono classificati; quelli di METR sono spesso protetti da NDA. Un professionista che legge entrambi ottiene un quadro più completo.

### California SB-53

Il disegno di legge del Senato della California (sessione 2025–2026) affronta il rischio catastrofico dei modelli di frontiera. Disposizioni chiave nella bozza:

- Soglie di capacità specifiche che fanno scattare obblighi a livello statale.
- Tutele per i whistleblower dipendenti dei laboratori di IA.
- Obblighi di segnalazione degli incidenti per i fallimenti catastrofici.

Se firmata, sarebbe la prima regolamentazione sul rischio catastrofico a livello di stato USA. A prescindere dallo stato della firma, l'inquadramento del disegno di legge influenza il modo in cui le altre legislature statali affrontano il problema. I professionisti in California dovrebbero seguire lo stato del disegno di legge; quelli altrove dovrebbero leggerlo per capire come sarà probabilmente la regolamentazione a livello di stato USA.

### Il rischio su scala societaria non è un problema a livello singolo

Il tema ricorrente della Fase 15, la difesa in profondità, si applica anche al livello societario. Nessuna singola organizzazione, regolamentazione o framework chiude il rischio catastrofico. L'ecosistema funziona solo quando:

- I laboratori pubblicano policy di scaling (Lezioni 19, 20).
- I valutatori esterni producono misurazioni (Lezione 21).
- La società civile monitora e rende pubblico (CAIS).
- Il governo gestisce programmi volontari e regolamentazione di base (CAISSI, SB-53).
- I professionisti costruiscono controlli a più livelli (Lezioni 10–18).

È la sintesi finale della fase: ogni lezione precedente è un livello in uno stack la cui completezza conta più della forza di un singolo livello.

```figure
a5-four-risks
```

## Usalo

`code/main.py` implementa un piccolo strumento di inventario dei rischi. Dato un deployment proposto, lo etichetta rispetto alle quattro categorie di rischio e restituisce una checklist di mitigazione. È un ausilio alla lettura del framework, non un sostituto del giudizio umano.

## Mettilo in produzione

`outputs/skill-societal-risk-review.md` rivede un deployment per la sua postura rispetto al rischio su scala societaria: quali delle quattro categorie tocca, quali mitigazioni sono in atto, qual è l'esposizione al rischio organizzativo.

## Esercizi

1. Esegui `code/main.py`. Fornisci tre deployment sintetici a scale diverse. Conferma che le etichette dei quattro rischi corrispondano a ciò che ti aspetti; individua un caso in cui lo strumento etichetta in difetto o in eccesso.

2. Leggi per intero il paper CAIS sui quattro rischi. Scegli una categoria di rischio e scrivi due paragrafi su quello che ritieni il più importante sviluppo 2026 in quella categoria.

3. Leggi una bozza attuale della SB-53 della California. Individua una disposizione che ritieni rafforzi la postura sul rischio catastrofico e una che ritieni la indebolisca. Giustifica entrambe.

4. Scegli un deployment di IA in produzione che conosci (tuo o pubblicato). Valutalo rispetto alle sotto-leve del rischio organizzativo: cultura della sicurezza, rigore degli audit, difese a più livelli, sicurezza delle informazioni. Quale è la più debole? Quanto costerebbe portarla al livello delle altre?

5. Abbozza una versione 2028 del framework dei quattro rischi che rifletta un anno in più di capacità e un anno in più di esperienza di deployment. Che cosa aggiungeresti, toglieresti o raggrupperesti in modo diverso?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| CAIS | "Center for AI Safety" | Non profit; framework dei quattro rischi; dichiarazione sull'estinzione del 2023 |
| CAISSI | "Sicurezza dell'IA del governo USA" | Centro del NIST, chiamato CAISI fino al 2026; accordi volontari; valutazioni non classificate |
| Four-risk framework | "La tassonomia di CAIS" | uso malevolo, corse all'IA, rischi organizzativi, IA fuori controllo |
| Malicious use | "Un malintenzionato usa l'IA" | Armi biologiche, disinformazione, attacchi informatici |
| AI races | "Pressione competitiva" | Laboratori/aziende/nazioni spingono il deployment oltre la sicurezza |
| Organizational risk | "Fallimento interno del laboratorio" | Cultura della sicurezza, audit, difese, infosec |
| Rogue AI | "Agent disallineato" | IA capace che persegue obiettivi in conflitto con il benessere umano |
| California SB-53 | "Regolamentazione a livello statale" | Disegno di legge 2025–2026; prima regolamentazione USA statale sul rischio catastrofico se firmata |

## Letture consigliate

- [Center for AI Safety](https://safe.ai/) — sede istituzionale del framework dei quattro rischi.
- [CAIS — AI Risks that Could Lead to Catastrophe](https://safe.ai/ai-risk) — il paper sui quattro rischi.
- [CAIS — May 2023 statement on extinction risk](https://safe.ai/statement-on-ai-risk) — breve dichiarazione congiunta.
- [NIST CAISSI](https://www.nist.gov/caissi) — centro di standard e valutazione per la super intelligence rivolto al governo, già CAISI.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — collega gli impegni a livello di laboratorio all'inquadramento su scala societaria.
