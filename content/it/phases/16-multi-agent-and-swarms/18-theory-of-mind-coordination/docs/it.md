# Teoria della mente e coordinazione emergente

> Li et al. (arXiv:2310.10701) hanno mostrato che gli agent LLM in un gioco testuale cooperativo manifestano una **Theory of Mind** (ToM) **di ordine superiore emergente**, cioè ragionano su ciò che un agent crede delle convinzioni di un terzo agent, ma falliscono nella pianificazione a lungo orizzonte per via della gestione del contesto e delle allucinazioni. Riedl (arXiv:2510.05174) ha misurato la sinergia di ordine superiore su una popolazione e ha trovato che **solo** la condizione con prompt ToM produce differenziazione legata all'identità e complementarità orientata all'obiettivo; gli LLM di capacità inferiore mostrano solo un'emergenza spuria. Cioè, l'emergere della coordinazione dipende dal prompt e dal modello, non è gratis. Questa lezione implementa un agent minimale consapevole della ToM, esegue un task cooperativo con e senza prompt ToM e misura il delta di coordinazione secondo il protocollo di Riedl 2025.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 07 (Society of Mind and Debate), Phase 16 · 17 (Generative Agents)
**Time:** ~75 minutes

## Problema

La coordinazione multi-agent spesso sembra magica: gli agent si dividono il lavoro, si anticipano, evitano la ridondanza. Di solito questa "emergenza" è un artefatto del prompt engineering: qualcuno ha detto agli agent di "coordinarsi". Togli il prompt e togli la coordinazione.

Il risultato di Riedl del 2025 è più severo: in condizioni controllate, la coordinazione emerge solo quando gli agent sono sollecitati a ragionare sulle **menti degli altri agent** (ToM). Senza il prompt ToM, anche i modelli forti mostrano pattern di coordinazione che non sopravvivono ai controlli statistici. Questo conta in produzione: i team rilasciano funzionalità di "coordinazione multi-agent" che dipendono dal prompt e sono fragili.

Questa lezione tratta la ToM come una capacità specifica (ragionare su convinzioni su convinzioni), costruisce un agent minimale consapevole della ToM e misura che aspetto ha la coordinazione reale rispetto a quella vestita dal prompt.

## Concetto

### Cosa significa ToM

Psicologia dello sviluppo: un bambino di 3 anni pensa che il mondo interiore di chiunque coincida con il suo. Uno di 5 anni capisce che gli altri hanno convinzioni diverse. Uno di 7 anni ragiona su convinzioni su convinzioni ("lei pensa che io pensi che la palla sia sotto la tazza"). Sono la ToM di ordine zero, primo e secondo.

Per gli agent LLM gli ordini di ToM corrispondono a:

- **Ordine zero:** nessun modello degli altri. L'agent agisce solo in base alle proprie osservazioni.
- **Primo ordine:** l'agent ha un modello delle convinzioni di ogni altro agent. "Alice crede X."
- **Secondo ordine:** l'agent modella convinzioni ricorsive. "Alice crede che Bob creda X."

Li et al. 2023 hanno trovato che la ToM di primo e secondo ordine emerge negli agent LLM nei giochi cooperativi ma degrada con l'orizzonte lungo e con la comunicazione inaffidabile.

### Il test di Sally-Anne, in breve

Un test di falsa credenza del 1985: Sally mette una biglia nel cesto A ed esce. Anne la sposta nel cesto B. Dove cercherà Sally quando torna? Un bambino con ToM di primo ordine dice cesto A (la convinzione di Sally differisce dalla realtà). Un bambino senza dice cesto B.

Gli LLM dell'era GPT-4 superano test in stile Sally-Anne quando sono posti in modo semplice. Falliscono quando la narrazione è lunga, la scena cambia più volte o la domanda è formulata in modo indiretto. È lo stato pratico del 2026 della ToM negli LLM in produzione.

### La misura della coordinazione di Riedl

Riedl (arXiv:2510.05174) ha costruito un test su scala di popolazione: N agent, un obiettivo cooperativo, condizioni di prompt variabili. Misura:

1. **Differenziazione legata all'identità.** Gli agent sviluppano distinzioni di ruolo stabili nel tempo?
2. **Complementarità orientata all'obiettivo.** Le azioni degli agent si completano a vicenda (sotto-task diversi) invece di duplicarsi?
3. **Sinergia di ordine superiore.** Una misura statistica di se il gruppo ottiene ciò che nessun sottoinsieme potrebbe.

Risultato: solo con la condizione di prompt ToM tutte e tre le metriche producono un segnale sopra la baseline. Senza prompt ToM, le metriche restano vicine al caso per i modelli di capacità moderata. I modelli grandi mostrano una certa coordinazione anche senza prompt ToM esplicito, ma l'effetto è più piccolo che con il prompt esplicito.

### L'illusione della coordinazione

Senza controlli statistici, la "coordinazione emergente" nelle demo spesso riflette:

- Prompt engineering che incorpora la coordinazione (system prompt che dicono "lavorate insieme").
- Bias dell'osservatore (vediamo i pattern che ci aspettiamo).
- Selezione a posteriori delle esecuzioni riuscite.

I sistemi di produzione che pubblicizzano la "coordinazione emergente" senza un segnale misurabile vanno trattati come marketing. Misura prima di affermare.

### Un agent minimale consapevole della ToM

Struttura:

```
agent state:
  own_beliefs:    {facts the agent believes}
  other_models:   {other_agent_id -> {beliefs_the_agent_attributes_to_them}}
  actions_last_N: [history of others' actions]

observation update:
  - update own_beliefs from direct observation
  - update other_models[agent_id] from their action + prior beliefs

action selection:
  - enumerate candidate actions
  - for each, predict what each other agent will do next given their modeled beliefs
  - pick action that maximizes joint outcome under those predictions
```

L'attributo `other_models` è lo stato ToM. La ToM di primo ordine mantiene un solo livello. Il secondo ordine aggiunge `other_models[i][other_models_of_j]`: ciò che io penso che l'agent i pensi che l'agent j creda.

### Perché l'orizzonte lungo fa male

Li et al. documentano: i limiti di contesto fanno dimenticare agli agent quale convinzione appartiene a chi. L'allucinazione aggiunge convinzioni false ai modelli degli altri agent. Entrambi producono errori del tipo "pensavo che lui pensasse X" che si accumulano nel tempo.

Mitigazioni documentate nel paper e nei seguiti del 2024-2026:

- **Stato ToM esplicito nel prompt.** Formato strutturato: `{agent_id: belief_list}`. Costringe il recupero a preservare il legame identità-convinzione.
- **Catene di ragionamento più corte.** Meno aggiornamenti ToM per turno riducono l'allucinazione cumulativa.
- **Store ToM esterno.** Mantieni il modello fuori dal contesto dell'LLM; inietta solo le parti rilevanti a ogni turno.

### Dove la ToM fallisce in produzione

- **Contesti avversari.** Gli agent con una buona ToM sono più facili da manipolare (puoi modellare ciò che modellano di te, poi sfruttarlo).
- **Team eterogenei.** Quando i modelli sono diversi, il modello ToM che funziona per un avversario non si generalizza.
- **Task dipendenti dalla ground truth.** La ToM riguarda le convinzioni; se la correttezza dipende dai fatti, la ToM può essere una distrazione.

### La coordinazione che puoi davvero misurare

Tre segnali pratici che la coordinazione di un team è reale e non vestita dal prompt:

1. **Complementarità nel tempo.** In un task a più turni, le azioni degli agent coprono sotto-task disgiunti?
2. **Anticipazione.** L'azione dell'agent A al turno T+1 dipende da una previsione sull'azione di B al turno T+2 che si è rivelata corretta?
3. **Correzione.** Quando A interpreta male la convinzione di B al turno T, A corregge entro il turno T+2?

Sono misurabili in un sistema multi-agent con i log. Sono la versione sostanziale della narrazione sulla "coordinazione".

```figure
sw-theory-of-mind
```

## Costruiscilo

`code/main.py` implementa:

- `ToMAgent`: tiene traccia delle proprie convinzioni e dei modelli di convinzione per ogni altro agent.
- Un task cooperativo: tre agent devono raccogliere tre token da tre scatole; ogni scatola può contenere un token. Gli agent non possono comunicare; deducono le intenzioni dalle azioni altrui.
- Due configurazioni: `zeroth_order` (senza ToM) e `first_order` (ToM con modello di convinzione a un livello).
- Misura su 200 prove randomizzate: tasso di completamento, tasso di duplicazione (due agent che puntano alla stessa scatola), numero medio di turni per completare.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: gli agent di ordine zero duplicano lo sforzo con un tasso del ~35% e completano ~60% delle prove in 10 turni. Gli agent con ToM di primo ordine duplicano al ~5% e completano ~95%. Il delta è l'effetto di coordinazione misurabile.

## Usalo

`outputs/skill-tom-auditor.md` è una skill che verifica l'affermazione di "coordinazione emergente" di un sistema multi-agent. Controlla la presenza di prompt dressing, la significatività statistica rispetto a un controllo e la complementarità misurata.

## Mettilo in produzione

Checklist per le affermazioni sulla coordinazione:

- **Condizione di controllo.** Una versione del tuo sistema senza il prompt di coordinazione. Misura entrambe.
- **Test statistico.** La differenza tra sistema e controllo è significativa a `p < 0.05` sulla tua metrica?
- **Misura di complementarità.** Disgiunzione delle azioni nel tempo, non solo il successo finale.
- **Log dei casi di fallimento.** Quando gli agent si coordinano male, che aspetto ha lo stato ToM?
- **Dichiarazione della capacità del modello.** Se l'effetto svanisce sui modelli più piccoli, dillo.

## Esercizi

1. Esegui `code/main.py`. Conferma che la ToM di primo ordine riduce il tasso di duplicazione di ~7x. Il divario persiste quando scali a 5 agent e 5 scatole?
2. Implementa la ToM di secondo ordine (l'agent A modella ciò che B pensa di C). Migliora rispetto al primo ordine? Su quali task?
3. Inietta un'**allucinazione** nello stato ToM: inverti a caso una convinzione per turno. Di quanto degrada le prestazioni del primo ordine?
4. Leggi Li et al. (arXiv:2310.10701). Riproduci il risultato di "degradazione a lungo orizzonte": man mano che i turni passano da 10 a 30, come cambiano le prestazioni della tua ToM di primo ordine?
5. Leggi Riedl 2025 (arXiv:2510.05174). Implementa la statistica di sinergia di ordine superiore sui log della tua simulazione. L'effetto è presente senza la condizione di prompt ToM?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Theory of Mind | "Capire le menti altrui" | La capacità di modellare le convinzioni di un altro agent. Graduata per ordine (0, 1, 2+). |
| Sally-Anne test | "Il test di falsa credenza" | Psicologia dello sviluppo, 1985; gli LLM superano le versioni semplici, falliscono quelle complesse. |
| First-order ToM | "A crede X" | Modellare le convinzioni di un altro sui fatti. |
| Second-order ToM | "A crede che B creda X" | Modellazione ricorsiva un livello più in profondità. |
| Identity-linked differentiation | "Ruoli stabili nel tempo" | Metrica di Riedl: i ruoli persistono, non sono casuali. |
| Goal-directed complementarity | "Azioni disgiunte" | Gli agent puntano a sotto-task diversi, non allo stesso. |
| Higher-order synergy | "Il gruppo supera qualsiasi sottoinsieme" | Misura statistica di Riedl per la coordinazione reale. |
| Coordination illusion | "Sembra coordinato" | Apparenza di coordinazione vestita dal prompt, senza segnale misurabile. |

## Letture consigliate

- [Li et al. — Theory of Mind for Multi-Agent Collaboration via Large Language Models](https://arxiv.org/abs/2310.10701) — ToM emergente nei giochi cooperativi; modalità di fallimento a lungo orizzonte
- [Riedl — Emergent Coordination in Multi-Agent Language Models](https://arxiv.org/abs/2510.05174) — misura su scala di popolazione; il prompt ToM è la condizione portante
- [Premack & Woodruff — Does the chimpanzee have a theory of mind?](https://doi.org/10.1017/S0140525X00076512) — l'origine del concetto di ToM (1978)
- [Baron-Cohen, Leslie, Frith — Does the autistic child have a theory of mind?](https://doi.org/10.1016/0010-0277(85)90022-8) — il paper di Sally-Anne (1985)
