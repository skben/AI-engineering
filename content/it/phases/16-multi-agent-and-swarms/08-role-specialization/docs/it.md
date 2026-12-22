# Specializzazione dei ruoli — Planner, Critic, Executor, Verifier

> La scomposizione multi-agent più comune nel 2026: un agent pianifica, uno esegue, uno critica o verifica. MetaGPT (arXiv:2308.00352) la formalizza come SOP codificate nei prompt dei ruoli — Product Manager, Architect, Project Manager, Engineer, QA Engineer — secondo `Code = SOP(Team)`. ChatDev (arXiv:2307.07924) concatena designer, programmer, reviewer, tester attraverso una "chat chain" con "communicative dehallucination" (gli agent chiedono esplicitamente i dettagli mancanti). Il verifier regge il peso: Cemri et al. (MAST, arXiv:2503.13657) mostrano che ogni fallimento multi-agent è riconducibile a una verifica mancante o rotta. PwC ha riportato un guadagno di accuratezza di 7× (10% → 70%) da cicli di validazione strutturati in CrewAI.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model), Phase 16 · 05 (Supervisor)
**Time:** ~60 minutes

## Problema

I sistemi multi-agent generici producono output generico. Tre programmatori in una group chat scrivono tre varianti dello stesso codice mediocre. Puoi aggiungere più agent, più round, e non superare comunque la soglia di qualità.

La soluzione non sono più agent — sono agent *diversi*. Assegna ruoli distinti. Dai al critic strumenti che il planner non ha. Dai al verifier una suite di test oggettiva. Ora il sistema ha un disaccordo interno con correzione ancorata ai fatti, non solo tentativi paralleli.

## Concetto

### I quattro ruoli canonici

**Planner.** Legge l'obiettivo, produce una lista di passi o una specifica. Strumenti: recupero di conoscenza, documentazione. Output: piano strutturato.

**Executor.** Legge un passo del piano alla volta, produce l'artifact. Strumenti: gli strumenti di lavoro veri e propri (compilatore, shell, client API). Output: l'artifact.

**Critic.** Legge l'output dell'executor rispetto all'intento del planner. Strumenti: accesso in sola lettura all'artifact, analisi statica. Output: accettazione/rifiuto con motivazioni.

**Verifier.** Legge l'artifact ed esegue un controllo deterministico. Strumenti: test runner, type checker, validatore di schema. Output: pass/fail con evidenza.

Il critic è soggettivo, con opinioni, spesso basato su LLM. Il verifier è oggettivo, deterministico, spesso basato su codice. Non sono lo stesso ruolo.

### Il pattern SOP di MetaGPT

MetaGPT (arXiv:2308.00352) codifica le SOP dell'ingegneria del software come prompt dei ruoli:

- Il **Product Manager** scrive il PRD.
- L'**Architect** produce il design del sistema.
- Il **Project Manager** suddivide i task.
- L'**Engineer** implementa.
- Il **QA Engineer** esegue i test.

Ogni ruolo ha uno schema di input/output rigido. Il prompt del ruolo dice cosa il ruolo *è* e cosa *deve produrre*. La formulazione `Code = SOP(Team)` — SOP deterministiche trasformano un team di LLM in una pipeline prevedibile.

### La communicative dehallucination di ChatDev

ChatDev aggiunge una mossa chiave: quando un executor ha bisogno di un dettaglio specifico che non era nel piano, lo chiede esplicitamente al designer prima di continuare. Questo previene il classico fallimento degli LLM di inventare in modo plausibile il dettaglio.

Implementazione: il prompt del ruolo include "quando ti serve un'informazione specifica che non ti è stata data, chiedila al ruolo competente, chiamandolo per nome, prima di produrre output."

### Perché il verifier conta di più

Cemri et al. (MAST) hanno tracciato 1642 fallimenti di esecuzione multi-agent. Il 21.3% erano lacune di verifica — il sistema ha consegnato una risposta che nessuno aveva controllato. Il restante 79% spesso risale a "c'era un controllo che è fallito in silenzio o non è mai stato eseguito." La verifica è il ruolo che regge il peso.

PwC ha riportato (deployment CrewAI, 2025) che aggiungere un ciclo di validazione strutturato ha portato l'accuratezza dal 10% al 70%. Guadagno di 7× da un solo ruolo.

### Critic contro verifier

- Un critic è un LLM che rivede un artifact per la qualità. Soggettivo. Può essere ingannato da una prosa plausibile.
- Un verifier è un programma deterministico eseguito sull'artifact. Oggettivo. Dà pass/fail con evidenza.

Usali entrambi. Il critic coglie problemi di gusto che il verifier non sa articolare. Il verifier coglie bug che il critic non può vedere perché emergono solo a runtime.

### L'anti-pattern

Ogni ruolo del sistema è un LLM e l'output di ogni ruolo è "a me sembra a posto." Classica modalità di fallimento MAST. Aggiungi almeno un verifier il cui pass/fail sia deciso dal codice, non da un LLM.

### Mappature sui framework

- **CrewAI** — `Agent(role, goal, backstory)` è la superficie di specializzazione da manuale.
- **LangGraph** — i nodi possono avere prompt specializzati; gli archi impongono la pipeline.
- **AutoGen** — ConversableAgent specifici per ruolo con nomi di una sola parola in un GroupChat.
- **OpenAI Agents SDK** — strumenti di handoff tra Agent specializzati per ruolo.

```figure
swarm-roles
```

## Costruiscilo

`code/main.py` implementa una pipeline a 4 ruoli che costruisce una semplice funzione Python:

- Il **Planner** produce una specifica.
- L'**Executor** genera una stringa di codice.
- Il **Critic** (simulato da LLM) segnala i problemi evidenti.
- Il **Verifier** esegue il codice generato in una sandbox (`exec`) contro un caso di test.

La demo gira due volte: una in cui l'executor produce codice corretto (critic e verifier passano entrambi), una in cui l'executor produce codice fuori specifica (il critic non vede il bug perché sembra plausibile, il verifier lo coglie perché il test fallisce).

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

## Usalo

`outputs/skill-role-designer.md` prende un compito e produce l'elenco dei ruoli (3-5 ruoli), lo schema di input/output per ruolo e il controllo del verifier. Usalo prima di collegare gli agent in un framework.

## Mettilo in produzione

Checklist:

- **Almeno un verifier deterministico.** Mai tutto-LLM.
- **Schema di I/O esplicito per ruolo.** Il planner restituisce una specifica, non prosa; l'executor legge quello schema.
- **Communicative dehallucination.** L'executor deve chiedere al planner quando mancano informazioni; mai inventarle.
- **Ordine critic/verifier.** Esegui prima il critic (economico, coglie problemi di design), poi il verifier (lento, coglie bug).
- **Budget di cicli.** Al massimo 2 round di revisione critic-executor prima di passare a un umano.

## Esercizi

1. Esegui `code/main.py` e osserva come il verifier coglie il bug che il critic ha mancato. Aggiungi un controllo di analisi statica (conta le occorrenze di `return`) come verifier aggiuntivo. Cosa coglie che il test a runtime non vede?
2. Aggiungi un quinto ruolo: "analista dei requisiti," che traduce il desiderio dell'utente in una specifica pronta per il planner. Quali richieste di communicative dehallucination dovrebbero risalire fino a lui?
3. Leggi la Sezione 3 ("Agents") di MetaGPT. Elenca lo schema di input/output di ciascuno dei 5 ruoli di MetaGPT.
4. Leggi il diagramma della chat chain di ChatDev (arXiv:2307.07924 Figure 3). Individua dove la communicative dehallucination spezza un loop che altrimenti sarebbe infinito.
5. Il guadagno di accuratezza di 7× di PwC è venuto dai cicli di verifica. Ipotizza tre compiti in cui aggiungere un verifier non aiuterebbe — dove il controllo deterministico della correttezza è impossibile o proibitivamente costoso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Specializzazione dei ruoli | "Agent diversi, lavori diversi" | System prompt distinti, tarati per i ruoli planner/executor/critic/verifier. |
| Pattern SOP | "Procedura operativa standard codificata" | L'impostazione di MetaGPT: schemi di I/O rigidi per ruolo trasformano un team in una pipeline. |
| Communicative dehallucination | "Chiedi prima di inventare" | Pattern di ChatDev: l'executor chiede al planner quando manca un dettaglio invece di inventarlo. |
| Critic | "Revisore LLM" | Revisore soggettivo e con opinioni. Coglie problemi di gusto. Può essere ingannato da una prosa plausibile. |
| Verifier | "Controllo deterministico" | Pass/fail basato su codice. Test runner, type checker, validatore di schema. Non si lascia ingannare. |
| Lacuna di verifica | "Nessuno ha controllato" | Il 21.3% dei fallimenti MAST. Risposta consegnata senza un controllo che avrebbe colto il bug. |
| Ciclo di revisione | "Il critic lo rimanda indietro" | Il rifiuto del critic fa rieseguire l'executor con il feedback. Serve un budget. |
| Anti-pattern tutto-LLM | "A me sembra a posto" | Ogni ruolo è un LLM, nessun controllo deterministico. Classico fallimento MAST. |

## Letture consigliate

- [Hong et al. — MetaGPT: Meta Programming for Multi-Agent Collaboration](https://arxiv.org/abs/2308.00352) — il paper di riferimento sulle SOP come prompt dei ruoli
- [Qian et al. — Communicative Agents for Software Development (ChatDev)](https://arxiv.org/abs/2307.07924) — chat chain + communicative dehallucination
- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — tassonomia MAST; le lacune di verifica sono il 21.3% dei fallimenti
- [CrewAI docs — Agent roles](https://docs.crewai.com/en/introduction) — superficie di specifica dei ruoli in produzione
