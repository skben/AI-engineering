# Generatore di ipotesi

> Un agent di ricerca che pone due volte la stessa domanda spreca token. Il trucco è costringere ogni bozza ad atterrare in un punto nuovo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 Track A lessons 20-29
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Guidare un sampler a partire da un prompt seme e trasformare i suoi output in record di ipotesi tipizzati.
- Far salire la temperature del sampler a ogni passata, in modo che ogni bozza si allontani di più dalla precedente.
- Filtrare i quasi duplicati con un piccolo modello di embedding e una soglia di distanza coseno.
- Ordinare le sopravvissute con una funzione di punteggio che combina novità, specificità e verificabilità.
- Mantenere deterministico ogni passo, così lo stesso seed produce sempre la stessa coda.

## Perché generare e poi filtrare

Un planner che interroga un modello una sola volta ottiene una sola ipotesi. Va bene per un esempio svolto. Per un ciclo di ricerca è la forma sbagliata. Il ciclo vuole una coda ordinata con profondità, così quando la prima ipotesi fallisce il runner ha già pronta la successiva senza pagare un altro passaggio completo di campionamento.

Due idee si combinano per produrre quella coda. La prima è la rampa di temperature: a ogni passata nel sampler la temperature sale di un gradino, così le bozze successive sono incoraggiate a vagare. La seconda è il filtro di novità: dopo ogni bozza, il generatore misura la distanza di embedding da ogni sopravvissuta precedente e scarta tutto ciò che cade dentro il cluster.

La lezione include un modello linguistico finto che restituisce sequenze di token predefinite per prompt fissi. Il finto basta per esercitare l'intero percorso: prompt seme in ingresso, rampa di temperature applicata, candidati analizzati, filtro di novità eseguito, coda ordinata in uscita.

## La forma di Hypothesis

```text
Hypothesis
  id             : int           (monotonic within a run)
  text           : str           (the claim)
  variables      : list[str]     (what changes between conditions)
  metric         : str           (what the runner will measure)
  baseline_ref   : str | None    (which paper or run the comparison cites)
  draft_pass     : int           (which sampler pass produced this)
  temperature    : float         (the sampler setting at draft time)
  novelty_score  : float         (distance from prior survivors, 0..1)
  rank_score     : float         (weighted sum used for ordering)
```

`variables` e `metric` non sono testo libero. Il parser le estrae da una risposta con tag. Il runner della lezione cinquantadue legge direttamente questi campi quando costruisce la configurazione dell'esperimento.

`baseline_ref` è opzionale ma raccomandato. Il valutatore della lezione cinquantatré ha bisogno di una baseline con cui confrontarsi. Se l'ipotesi ne omette una, il valutatore ripiega sulla run precedente con la stessa metrica.

```figure
cg-novelty-ramp
```

## Architettura

```mermaid
flowchart TD
    A[seed prompt] --> B[temperature ramp]
    B --> C[mock language model draft]
    C --> D[parse tagged response]
    D --> E{novelty filter}
    E -- duplicate --> F[discard]
    E -- novel --> G[append to survivors]
    G --> H{pass budget hit}
    H -- no --> B
    H -- yes --> I[rank survivors]
    I --> J[hypothesis queue]
```

Il ciclo è lineare. La parte interessante è che ogni riquadro ha un contratto rigido.

## Rampa di temperature

Parti da `t_min`, arrivi a `t_max`, con passo `(t_max - t_min) / (n_passes - 1)`. Ogni passata chiama il sampler alla temperature corrente, producendo `n_passes` valori equidistanti da `GeneratorConfig.schedule()`. Il modello finto rispetta la temperature passando tra un piccolo insieme di risposte predefinite indicizzate da `(prompt, temp_bucket)`. I bucket sono intervalli aperti, quindi una piccola variazione di temperature seleziona un bucket diverso e produce una bozza diversa. In produzione il sampler sarebbe un modello reale a cui viene passato `temperature=t`.

La schedule di default è di sei passate da `0.2` a `1.2`. Sei bastano a riempire la coda senza pagare campioni che il filtro di novità scarterebbe comunque. Sotto `0.2` il modello ripete a pappagallo il seme. Sopra `1.2` le risposte tendono a uscire dal tema e a non superare il parser.

## Filtro di novità

Dopo che ogni bozza è stata analizzata, il generatore ne calcola l'embedding e la confronta con ogni ipotesi accettata. L'embedding è un piccolo bag of words con hashing sui token di parola, normalizzato a lunghezza unitaria. La distanza coseno tra due vettori unitari è `1 - dot(a, b)`. Una bozza passa se la sua distanza minima da qualsiasi sopravvissuta precedente è superiore a `novelty_threshold`. Il default è `0.25`.

L'embedding con hashing non ha nulla di sofisticato. È deterministico, non ha dipendenze ed è sufficiente a cogliere il caso ovvio: due bozze che condividono la maggior parte dei sostantivi. Un deployment di produzione userebbe un piccolo modello di frasi. L'interfaccia resta la stessa.

## Punteggio di ranking

```text
rank_score = w_novelty * novelty_score
           + w_specificity * specificity_score
           + w_testability * testability_score
```

Tre sotto-punteggi. `novelty_score` è la distanza minima di embedding dalle sopravvissute precedenti. `specificity_score` è il numero di variabili concrete nell'ipotesi diviso per un numero target. `testability_score` vale uno se l'ipotesi specifica sia una metrica sia una baseline, un mezzo se ha solo una metrica, zero altrimenti.

I pesi di default sono `0.4`, `0.3`, `0.3`. I pesi vivono nella configurazione del generatore, così una lezione a valle può spostarli senza fare un fork del codice.

## Modello linguistico finto

```python
class MockLLM:
    def sample(self, prompt: str, temperature: float, seed: int) -> str:
        ...
```

Il sampler è deterministico data una tripla `(prompt, temperature, seed)`. Il finto mantiene una tabella di risposte predefinite indicizzata da `(prompt_signature, temperature_bucket)`. Se la tabella non ha una voce per una chiave, il sampler restituisce un ripiego che non supera il parser. Il percorso di ripiego è esercitato da uno dei test.

Il seed viene mescolato nella risposta, così la stessa coppia `(prompt, temperature)` con seed diversi produce bozze diverse. Nei test fissiamo il seed per mantenere i risultati riproducibili. In un deployment reale il seed verrebbe dall'orologio di sistema o da un contatore.

## Coda di output

L'output è una lista di record `Hypothesis` ordinati per `rank_score` decrescente. Il runner della lezione cinquantadue estrae la testa, esegue l'esperimento e il valutatore della lezione cinquantatré scrive indietro un verdetto. Se il verdetto dice che l'ipotesi era sbagliata, il runner estrae la successiva.

La coda è finita. Quando è vuota, l'orchestratore può allargare il prompt seme ed eseguire di nuovo il generatore, oppure fermarsi e riportare che il budget è esaurito.

## Come leggere il codice

`code/main.py` definisce `Hypothesis`, `MockLLM`, `HypothesisGenerator` e una demo deterministica. Il generatore espone un unico metodo `run(seed_prompt)` che restituisce una coda ordinata; il numero di passate viene letto da `GeneratorConfig.n_passes` anziché passato come argomento. L'embedding è un bag of tokens con hashing. Il filtro di novità è una sola funzione. Il punteggio di ranking è una sola funzione. Nulla dipende da `numpy`; la matematica degli embedding è pura stdlib, così la lezione resta portabile.

`code/tests/test_generator.py` copre il percorso lineare, il percorso di rifiuto dei duplicati, il percorso di fallimento del parser, i limiti della rampa di temperature e l'ordinamento del ranking.

## Dove si colloca

La lezione cinquanta produce la coda. La lezione cinquantuno prende la testa della coda ed esegue una ricerca bibliografica per confermarla o confutarla. La lezione cinquantadue prende la stessa testa ed esegue un esperimento vero. La lezione cinquantatré legge entrambi gli output e scrive un verdetto. Le quattro lezioni compongono un ciclo di ricerca senza esseri umani al suo interno; una persona può intervenire a qualsiasi confine.
