# Librerie di skill e apprendimento continuo (Voyager)

> Voyager (Wang et al., TMLR 2024) tratta il codice eseguibile come una skill. Le skill hanno un nome, si possono recuperare, si compongono tra loro e vengono raffinate grazie al feedback dell'ambiente. È l'architettura di riferimento per le skill del Claude Agent SDK, per skillkit e per il pattern della libreria di skill del 2026.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 07 (MemGPT), Phase 14 · 08 (Letta Blocks)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Nomina i tre componenti di Voyager (curriculum automatico, libreria di skill, prompting iterativo) e il ruolo di ciascuno.
- Spiega perché Voyager sceglie il codice, e non i comandi primitivi, come spazio delle azioni.
- Implementa una libreria di skill solo con la stdlib, con registrazione, recupero, composizione e raffinamento guidato dai fallimenti.
- Mappa il pattern di Voyager sulle skill del Claude Agent SDK del 2026 e sull'ecosistema skillkit.

## Il problema

Gli agent che ricostruiscono ogni capacità da zero a ogni sessione sbagliano in tre modi:

1. **Sprecano token.** Ogni task fa riemergere lo stesso ragionamento.
2. **Perdono i progressi.** Una correzione appresa nella sessione A non passa alla sessione B.
3. **Falliscono nella composizione a lungo orizzonte.** I task complessi richiedono gerarchie di capacità, e un prompt one-shot non le sa esprimere.

La risposta di Voyager: ogni capacità riutilizzabile è un blocco di codice con un nome, conservato in una libreria. Lo si recupera per similarità, lo si compone con altre skill e lo si raffina con il feedback dell'esecuzione.

## Il concetto

### Tre componenti

Voyager (arXiv:2305.16291) struttura un agent intorno a:

1. **Curriculum automatico.** Un proponente guidato dalla curiosità sceglie il task successivo in base alle skill attuali dell'agent e allo stato dell'ambiente. L'esplorazione procede dal basso verso l'alto.
2. **Libreria di skill.** Ogni skill è codice eseguibile. Le nuove skill vengono aggiunte quando un task riesce. Si recuperano confrontando la query con la descrizione.
3. **Meccanismo di prompting iterativo.** Quando fallisce, l'agent riceve gli errori di esecuzione, il feedback dell'ambiente e l'output dell'auto-verifica. Poi raffina la skill.

La valutazione in Minecraft (Wang et al., 2024): 3.3x più oggetti unici, strumenti di pietra 8.5x più veloci, strumenti di ferro 6.4x più veloci, attraversamento della mappa 2.3x più lungo rispetto ai baseline. I numeri valgono solo per Minecraft, ma il pattern si trasferisce.

### Spazio delle azioni = codice

La maggior parte degli agent emette comandi primitivi. Voyager emette funzioni JavaScript. Una skill è:

```
async function craftIronPickaxe(bot) {
  await mineIron(bot, 3);
  await mineStick(bot, 2);
  await placeCraftingTable(bot);
  await craft(bot, 'iron_pickaxe');
}
```

È composta da sotto-skill. Viene archiviata con la descrizione e l'embedding come chiave. Si recupera come programma, non come prompt.

Questa è la skill del Claude Agent SDK del 2026: un blocco di codice con un nome, che si recupera, più le istruzioni che l'agent carica quando servono.

### Recupero delle skill

Nuovo task: "fabbrica un piccone di diamante". L'agent:

1. Calcola l'embedding della descrizione del task.
2. Interroga la libreria di skill per le top-k skill più simili.
3. Recupera `craftIronPickaxe`, `mineDiamond`, `placeCraftingTable` e così via.
4. Compone la nuova skill con le primitive recuperate più la nuova logica.

È il pattern che implementano le risorse MCP (Phase 13) e le skill dell'Agent SDK: recupero su una superficie di conoscenza o di codice, limitato al task corrente.

### Raffinamento iterativo

Il ciclo di feedback di Voyager:

1. L'agent scrive una skill.
2. La skill viene eseguita nell'ambiente.
3. Torna uno di tre segnali: `success`, `error` (con stack trace), `self-verification failure`.
4. L'agent riscrive la skill usando il segnale come contesto.
5. Si ripete fino al successo o al numero massimo di round.

È Self-Refine (Lesson 05) applicato alla generazione di codice, con una verifica ancorata all'ambiente. CRITIC (Lesson 05) è lo stesso pattern, con strumenti esterni come verificatore.

### Curriculum ed esplorazione

Il modulo curriculum di Voyager propone task come "costruisci un rifugio vicino al lago", in base a ciò che l'agent ha e a ciò che non ha ancora fatto. Per scegliere un task appena sopra le capacità attuali, cioè il punto ideale per esplorare, il proponente usa lo stato dell'ambiente e l'inventario delle skill.

Per gli agent in produzione questo diventa un operatore "cosa manca": data la libreria di skill attuale e un dominio, quali skill non copriamo ancora? Di solito i team lo fanno a mano, come revisione del curriculum.

### Dove questo pattern va storto

- **Degrado della libreria di skill.** La stessa skill viene aggiunta 10 volte con descrizioni leggermente diverse. Aggiungi la deduplicazione in scrittura, così il recupero ne restituisce una sola.
- **Deriva delle skill composte.** La skill genitore dipende da una figlia che è stata raffinata. Versiona le skill: un genitore fissato alla v1 non passa magicamente alla v3.
- **Qualità del recupero.** Il recupero vettoriale sulle descrizioni delle skill peggiora quando la libreria supera qualche centinaio di voci. Affiancagli filtri per tag e vincoli rigidi ("solo skill con `category=tooling`").

```figure
voyager-skills
```

## Costruiscilo

`code/main.py` implementa una libreria di skill con la sola stdlib:

- `Skill`: nome, descrizione, codice (come stringa), versione, tag, dipendenze.
- `SkillLibrary`: registrazione, ricerca (sovrapposizione di token), composizione (ordinamento topologico delle dipendenze) e raffinamento (incremento di versione a ogni aggiornamento).
- Un agent guidato da uno script che registra tre skill primitive, ne compone una quarta, incontra un fallimento e la raffina.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra le scritture nella libreria, il recupero, la composizione, un'esecuzione fallita e un raffinamento a v2: il ciclo di Voyager dall'inizio alla fine.

## Usalo

- **Skill del Claude Agent SDK** (Anthropic): il riferimento del 2026. Ogni skill ha una descrizione, del codice e delle istruzioni, e viene caricata su richiesta durante una sessione dell'agent.
- **skillkit** (npm: skillkit): gestione delle skill tra agent diversi, per oltre 32 coding agent AI.
- **Librerie di skill personalizzate**: specifiche per dominio (skill SQL per gli agent sui dati, skill Terraform per gli agent di infrastruttura). Il pattern di Voyager funziona anche in piccolo.
- **`tools` dell'OpenAI Agents SDK**: all'estremo più semplice, dove ogni tool è una skill leggera.

## Mettilo in produzione

`outputs/skill-skill-library.md` genera una libreria di skill nello stile di Voyager, con registrazione, recupero, versionamento e raffinamento già collegati, per qualsiasi runtime di destinazione.

## Esercizi

1. Aggiungi a `compose()` un rilevatore di cicli di dipendenza. Che cosa succede quando la skill A dipende da B, che dipende da A? Errore o avviso?
2. Implementa il pinning di versione per skill. Quando una skill genitore compone la figlia `crafting@1`, un raffinamento a `crafting@2` non deve aggiornare il genitore in silenzio.
3. Sostituisci il recupero per sovrapposizione di token con gli embedding di sentence-transformers (o con una implementazione BM25 in stdlib). Misura retrieval@5 su una libreria giocattolo di 50 skill.
4. Aggiungi un agent "curriculum": data la libreria attuale e la descrizione di un dominio, propone 5 skill mancanti. Eseguilo ogni settimana.
5. Leggi la documentazione delle skill del Claude Agent SDK di Anthropic. Porta la libreria giocattolo nello schema delle skill dell'SDK. Che cosa cambia nella reperibilità?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Skill | "Capacità riutilizzabile" | Blocco di codice con nome e descrizione, recuperabile per similarità |
| Libreria di skill | "Memoria dell'agent su come si fanno le cose" | Archivio persistente di skill, ricercabili e componibili |
| Curriculum | "Proponente di task" | Generatore di obiettivi dal basso verso l'alto, guidato dal divario di capacità attuale |
| Composizione | "DAG di skill" | Skill che invocano altre skill, ordinate topologicamente in esecuzione |
| Raffinamento iterativo | "Ciclo di autocorrezione" | Feedback dell'ambiente, errori e auto-verifica confluiscono nella versione successiva |
| Spazio delle azioni come codice | "Azioni programmatiche" | Emettere funzioni, non comandi primitivi, per comportamenti estesi nel tempo |
| Deduplicazione in scrittura | "Collasso delle skill" | Le descrizioni quasi duplicate collassano in un'unica skill canonica |

## Letture consigliate

- [Wang et al., Voyager (arXiv:2305.16291)](https://arxiv.org/abs/2305.16291): il paper originale sulla libreria di skill
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview): le skill come prodotto nel 2026
- [Anthropic, Building agents with the Claude Agent SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk): skill e subagent in pratica
- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651): il ciclo di raffinamento alla base di Voyager
