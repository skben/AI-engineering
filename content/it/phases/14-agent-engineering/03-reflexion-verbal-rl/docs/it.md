# Reflexion: apprendimento per rinforzo verbale

> L'RL basato sul gradiente richiede migliaia di prove e un cluster di GPU per correggere una modalità di fallimento. Reflexion (Shinn et al., NeurIPS 2023) lo fa in linguaggio naturale: dopo ogni prova fallita, l'agent scrive una riflessione, la salva nella memoria episodica e condiziona la prova successiva su quella memoria. È il pattern dietro il sleep-time compute di Letta, gli apprendimenti di CLAUDE.md in Claude Code e la learn-rule di pro-workflow.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 02 (ReWOO)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i tre componenti di Reflexion (Actor, Evaluator, Self-Reflector) e il ruolo della memoria episodica.
- Implementare con la sola libreria standard un loop Reflexion con valutatore binario, buffer di riflessioni e nuovi tentativi da zero.
- Scegliere tra fonti di feedback scalari, euristiche e auto-valutate per un dato task.
- Spiegare perché l'apprendimento per rinforzo verbale intercetta errori che l'RL basato sul gradiente richiederebbe migliaia di prove per correggere.

## Il problema

Un agent fallisce un task. Nell'RL standard eseguiresti migliaia di altre prove, calcoleresti i gradienti, aggiorneresti i pesi. Costoso, lento, e la maggior parte degli agent di produzione non ha un budget di addestramento per ogni fallimento.

Reflexion (Shinn et al., arXiv:2303.11366) pone una domanda diversa: e se l'agent si limitasse a pensare al motivo per cui ha fallito e riprovasse con quel pensiero nel prompt? Nessun aggiornamento dei pesi. Nessun gradiente. Solo linguaggio naturale conservato tra una prova e l'altra.

Il risultato: su ALFWorld batte ReAct e altre baseline senza fine-tuning. Su HotpotQA migliora rispetto a ReAct. Nella generazione di codice (HumanEval/MBPP) stabilisce lo stato dell'arte dell'epoca. Il tutto senza un singolo passo di gradiente.

## Il concetto

### I tre componenti

```
Actor         : generates a trajectory (ReAct-style loop)
Evaluator     : scores the trajectory — binary, heuristic, or self-eval
Self-Reflector: writes a natural-language reflection on the failure
```

Più una struttura dati:

```
Episodic memory: list of prior reflections, prepended to the next trial's prompt
```

Una prova esegue l'Actor. L'Evaluator la valuta. Se il punteggio è basso, il Self-Reflector produce una riflessione ("Ho scelto lo strumento sbagliato perché ho letto male la domanda: pensavo chiedesse di X mentre chiedeva di Y"). La riflessione va nella memoria episodica. La prova successiva riparte da zero ma vede la riflessione.

### Tre tipi di valutatore

1. **Scalare**: un segnale binario esterno. ALFWorld riesce o fallisce. I test di HumanEval passano o falliscono. Il più semplice, con il segnale più forte.
2. **Euristico**: firme di fallimento predefinite. "Se l'agent ha prodotto la stessa azione due volte di fila, segnalalo come bloccato." "Se la traiettoria supera i 50 passi, segnalala come inefficiente."
3. **Auto-valutato**: l'LLM valuta la propria traiettoria. Serve quando non c'è una ground truth disponibile. Segnale più debole; si abbina bene alla verifica ancorata agli strumenti (lezione 05, CRITIC).

Il default del 2026 è un mix: scalare quando disponibile, auto-valutazione quando no, euristiche come protezioni di sicurezza.

### Perché si generalizza

Reflexion è meno un nuovo algoritmo che un pattern con un nome. Quasi ogni agent "auto-riparante" di produzione ne esegue una variante:

- Il sleep-time compute di Letta (lezione 08): un agent separato riflette sulle conversazioni passate e scrive nei blocchi di memoria.
- Il pattern `CLAUDE.md` / "save memory" di Claude Code: riflessioni catturate come apprendimenti e anteposte alle sessioni future.
- Il comando `/learn-rule` di pro-workflow: correzioni catturate come regole esplicite.
- I nodi di riflessione di LangGraph: un nodo che valuta l'output e instrada verso il raffinamento se serve.

Tutti derivano dalla stessa intuizione: il linguaggio naturale è un mezzo abbastanza ricco da portare "ciò che ho imparato dal fallimento" da un'esecuzione all'altra.

### Quando funziona e quando no

Reflexion funziona quando:

- C'è un segnale di fallimento chiaro (test fallito, errore di strumento, risposta sbagliata).
- La classe di task è riproducibile (lo stesso tipo di domanda può essere posto di nuovo).
- La riflessione ha margine per migliorare la traiettoria (budget di azioni sufficiente).

Reflexion non aiuta quando:

- L'agent riesce già al primo tentativo.
- Il fallimento è esterno (rete giù, strumento rotto): riflettere su "la rete era giù" non aiuta le esecuzioni future.
- La riflessione diventa superstizione: si conserva una narrazione su un'esecuzione instabile e irripetibile.

Trappola del 2026: il memory rot. Le riflessioni si accumulano; alcune sono obsolete o sbagliate; le riesecuzioni rallentano man mano che il buffer episodico cresce. Mitigazione: compattazione periodica (lezione 06), TTL sulle riflessioni oppure un agent separato di pulizia sleep-time (Letta).

```figure
react-trace
```

## Costruiscilo

`code/main.py` implementa Reflexion su un puzzle giocattolo: produrre una lista di 3 elementi la cui somma raggiunga un obiettivo. L'Actor emette liste candidate; l'Evaluator controlla la somma; il Self-Reflector scrive una riga su cosa è andato storto. La riflessione va nella memoria episodica per la prova successiva.

Componenti:

- `Actor`: una policy a script che migliora quando vede le riflessioni.
- `Evaluator.binary()`: pass/fail sulla somma obiettivo.
- `SelfReflector`: genera una diagnosi di una riga del fallimento.
- `EpisodicMemory`: una lista limitata con semantica TTL.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra tre prove. La prova 1 fallisce, viene salvata una riflessione, la prova 2 vede la riflessione e migliora ma fallisce ancora, la prova 3 riesce. Confrontala con un'esecuzione di baseline (senza riflessione): resta bloccata sulla risposta della prova 1.

## Usalo

LangGraph include la riflessione come pattern a nodo. Il comando `/memory` di Claude Code e `/learn-rule` di pro-workflow esternalizzano il buffer episodico come file markdown. Il sleep-time compute di Letta esegue il Self-Reflector nei tempi morti, così l'agent principale resta vincolato alla latenza. OpenAI Agents SDK non include Reflexion direttamente; lo costruisci con un Guardrail personalizzato che rifiuta le traiettorie in base al punteggio e con una `Session` di memoria che sopravvive tra le esecuzioni.

## Mettilo in produzione

`outputs/skill-reflexion-buffer.md` crea e mantiene un buffer episodico con cattura delle riflessioni, TTL e deduplicazione. Data una classe di task e un fallimento, emette una riflessione che aiuta davvero la prova successiva (non un generico "sii più attento").

## Esercizi

1. Passa dal valutatore binario a uno scalare che restituisce una metrica di distanza (quanto si è lontani dall'obiettivo). Converge più in fretta?
2. Aggiungi un TTL di 10 prove alle riflessioni. Le riflessioni più vecchie danneggiano o aiutano dopo quel punto?
3. Implementa un valutatore euristico: segnala la prova come bloccata se la stessa azione si ripete. Come interagisce con il Self-Reflector?
4. Esegui Reflexion con un Actor avversario che ignora le riflessioni. Qual è il minimo di prompt engineering sulla riflessione che costringe l'Actor ad accorgersene?
5. Leggi la Sezione 4 del paper di Reflexion su AlfWorld. Riproduci concettualmente il miglioramento del 130% nel tasso di successo: qual è il delta chiave rispetto a ReAct puro?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Reflexion | "Auto-correzione" | Shinn et al. 2023: Actor, Evaluator, Self-Reflector più memoria episodica |
| Verbal reinforcement | "Imparare senza gradienti" | Riflessione in linguaggio naturale anteposta al prompt della prova successiva |
| Episodic memory | "Riflessioni per task" | Buffer limitato di riflessioni precedenti per una classe di task |
| Scalar evaluator | "Segnale di successo binario" | Punteggio pass/fail o numerico dalla ground truth |
| Heuristic evaluator | "Rilevatore a pattern" | Firme di fallimento predefinite (es. loop bloccato, troppi passi) |
| Self-evaluator | "LLM-as-judge sulla propria traccia" | Ripiego a segnale più debole quando manca la ground truth: abbinalo alla verifica ancorata agli strumenti |
| Memory rot | "Riflessioni obsolete" | Il buffer episodico si riempie di voci obsolete; si corregge con compattazione/TTL |
| Sleep-time reflection | "Auto-riflessione asincrona" | Eseguire il Self-Reflector fuori dal percorso critico così l'agent principale resta veloce |

## Letture consigliate

- [Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366): il paper canonico
- [Letta, Sleep-time Compute](https://www.letta.com/blog/sleep-time-compute): riflessione asincrona in produzione
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): gestire il buffer episodico come parte del contesto
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview): pattern del nodo di riflessione
