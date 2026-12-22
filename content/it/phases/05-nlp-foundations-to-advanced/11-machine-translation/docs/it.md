# Traduzione automatica

> La traduzione è il compito che ha finanziato la ricerca NLP per trent'anni e continua a farlo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 10 (Attention Mechanism), Phase 5 · 04 (GloVe, FastText, Subword)
**Time:** ~75 minutes

## Il problema

Un modello legge una frase in una lingua e produce una frase in un'altra. La lunghezza varia. L'ordine delle parole varia. Alcune parole sorgente corrispondono a più parole di destinazione e viceversa. Le espressioni idiomatiche rifiutano la corrispondenza uno a uno. "I miss you" in francese è "tu me manques" — letteralmente "tu mi manchi." Nessun allineamento a livello di parola sopravvive a questo.

La traduzione automatica è il compito che ha costretto l'NLP a inventare gli encoder-decoder, l'attenzione, i transformer e, alla fine, l'intero paradigma degli LLM. Ogni passo avanti è arrivato perché la qualità della traduzione era misurabile e il divario tra umano e macchina era ostinato.

Questa lezione salta la lezione di storia e insegna la pipeline funzionante del 2026: encoder-decoder multilingue pre-addestrato (NLLB-200 o mBART), tokenizzazione a sotto-parole, beam search, valutazione con BLEU e chrF e le poche modalità di fallimento che ancora arrivano in produzione senza essere notate.

## Il concetto

![Pipeline MT: tokenizza → codifica → decodifica con attenzione → detokenizza](../assets/mt-pipeline.svg)

La MT moderna è un encoder-decoder transformer addestrato su testo parallelo. L'encoder legge la sorgente con la tokenizzazione della sua lingua. Il decoder genera la destinazione, una sotto-parola alla volta, usando l'output dell'encoder tramite cross-attention (lezione 10). La decodifica usa la beam search per evitare la trappola della decodifica greedy. L'output viene detokenizzato, de-truecased e confrontato con un riferimento.

Tre scelte operative guidano la qualità della MT nel mondo reale.

- **Tokenizer.** SentencePiece BPE addestrato su un corpus multilingua misto. Il vocabolario condiviso tra le lingue è ciò che abilita le coppie zero-shot in NLLB.
- **Dimensione del modello.** NLLB-200 distilled 600M sta su un portatile. NLLB-200 3.3B è il default di produzione pubblicato. 54.5B è il tetto della ricerca.
- **Decodifica.** Ampiezza del beam 4-5 per i contenuti generali. Penalità di lunghezza per evitare output troppo corti. Decodifica vincolata quando serve coerenza terminologica.

```figure
seq2seq-alignment
```

## Costruiscilo

### Passo 1: una chiamata MT con un modello pre-addestrato

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

src = "The cats are running."
inputs = tok(src, return_tensors="pt")

out = model.generate(
    **inputs,
    forced_bos_token_id=tok.convert_tokens_to_ids("fra_Latn"),
    num_beams=5,
    length_penalty=1.0,
    max_new_tokens=64,
)
print(tok.batch_decode(out, skip_special_tokens=True)[0])
```

```text
Les chats courent.
```

Qui contano tre cose. `src_lang` dice al tokenizer quale script e quale segmentazione applicare. `forced_bos_token_id` dice al decoder quale lingua generare. Entrambi sono trucchi specifici di NLLB; mBART e M2M-100 usano convenzioni proprie e non sono intercambiabili.

### Passo 2: BLEU e chrF

BLEU misura la sovrapposizione di n-grammi tra output e riferimento. Quattro dimensioni di n-grammi di riferimento (1-4), media geometrica delle precisioni, penalità di brevità per output troppo corti. Il punteggio sta in [0, 100]. Molto usato. Frustrante da interpretare: 30 BLEU è "utilizzabile"; 40 è "buono"; 50 è "eccezionale"; differenze sotto 1 BLEU sono rumore.

chrF misura l'F-score a livello di carattere. Più sensibile nelle lingue morfologicamente ricche, dove BLEU sottostima le corrispondenze. Spesso riportato insieme a BLEU.

```python
import sacrebleu

hypotheses = ["Les chats courent."]
references = [["Les chats courent."]]

bleu = sacrebleu.corpus_bleu(hypotheses, references)
chrf = sacrebleu.corpus_chrf(hypotheses, references)
print(f"BLEU: {bleu.score:.1f}  chrF: {chrf.score:.1f}")
```

Usa sempre `sacrebleu`. Normalizza la tokenizzazione, così i punteggi sono confrontabili tra paper diversi. Calcolarti il BLEU da solo è il modo in cui nascono benchmark fuorvianti.

### La gerarchia di valutazione a tre livelli (2026)

La valutazione MT moderna usa tre famiglie di metriche complementari. Distribuisci con almeno due.

- **Euristiche** (BLEU, chrF). Veloci, basate sul riferimento, interpretabili, insensibili alla parafrasi. Usale per il confronto con il passato e il rilevamento di regressioni.
- **Apprese** (COMET, BLEURT, BERTScore). Modelli neurali addestrati sul giudizio umano; confrontano la similarità semantica della traduzione con sorgente e riferimento. COMET ha la più alta associazione con la ricerca MT dal 2023 ed è il default di produzione 2026 quando la qualità conta.
- **LLM-as-judge** (senza riferimento). Chiedi a un modello grande di valutare le traduzioni per fluidità, adeguatezza, tono, appropriatezza culturale. GPT-4-as-judge concorda con gli umani circa l'80% delle volte quando la rubrica è ben progettata. Usalo per contenuti aperti in cui non esiste un riferimento.

Stack pratico 2026: `sacrebleu` per BLEU e chrF, `unbabel-comet` per COMET e un LLM con prompt per il segnale finale rivolto agli umani. Calibra ogni metrica su 50-100 esempi etichettati da umani prima di fidartene sui dati di produzione.

Le metriche senza riferimento (COMET-QE, BLEURT-QE, LLM-as-judge) permettono di valutare le traduzioni senza un riferimento, cosa che conta per le coppie di lingue di coda lunga in cui non esistono traduzioni di riferimento.

### Passo 3: cosa si rompe in produzione

La pipeline funzionante qui sopra tradurrà in modo fluido l'80% delle volte e fallirà in silenzio nel restante 20%. Le modalità di fallimento con un nome:

- **Allucinazione.** Il modello inventa contenuto che non era nella sorgente. Comune con vocabolario di dominio poco familiare. Sintomo: l'output è fluido ma afferma fatti che la sorgente non diceva. Mitigazione: decodifica vincolata sui termini di dominio, revisione umana sui contenuti regolamentati, monitoraggio degli output molto più lunghi dell'input.
- **Generazione off-target.** Il modello traduce nella lingua sbagliata. NLLB è sorprendentemente incline a questo con coppie di lingue rare. Mitigazione: verifica `forced_bos_token_id` e decodifica sempre con un controllo di language-ID sull'output.
- **Deriva terminologica.** "Sign up" diventa "s'inscrire" nel documento 1 e "créer un compte" nel documento 2. Per il testo dell'interfaccia e le stringhe rivolte all'utente, la coerenza conta più della qualità grezza. Mitigazione: decodifica vincolata da glossario o dizionario di post-editing.
- **Disallineamento di formalità.** Il "tu" contro il "vous" francese, i livelli di cortesia del giapponese. Il modello sceglie la forma più comune nell'addestramento. Per i contenuti rivolti ai clienti, di solito è sbagliata. Mitigazione: prefisso del prompt con un token di formalità se il modello lo supporta, oppure fine-tuning di un piccolo modello su corpus solo formali.
- **Esplosione di lunghezza su input brevi.** Frasi di input molto brevi spesso producono traduzioni troppo lunghe, perché la penalità di lunghezza crolla sotto circa 5 token sorgente. Mitigazione: limite rigido di lunghezza massima proporzionale alla lunghezza della sorgente.

### Passo 4: fine-tuning per un dominio

I modelli pre-addestrati sono generalisti. La traduzione legale, medica o di dialoghi di videogiochi beneficia in modo misurabile del fine-tuning su dati paralleli di dominio. La ricetta non è esotica:

```python
from transformers import Trainer, TrainingArguments
from datasets import Dataset

pairs = [
    {"src": "The defendant pleaded guilty.", "tgt": "L'accusé a plaidé coupable."},
]

ds = Dataset.from_list(pairs)


def preprocess(ex):
    return tok(
        ex["src"],
        text_target=ex["tgt"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


ds = ds.map(preprocess, remove_columns=["src", "tgt"])

args = TrainingArguments(output_dir="out", per_device_train_batch_size=4, num_train_epochs=3, learning_rate=3e-5)
Trainer(model=model, args=args, train_dataset=ds).train()
```

Poche migliaia di esempi paralleli di alta qualità battono qualche centinaio di migliaia di esempi rumorosi raccolti dal web. La qualità dei dati di addestramento è la leva di produzione più grande.

## Usalo

Lo stack di produzione 2026 per la MT:

| Use case | Recommended starting point |
|---------|---------------------------|
| Da qualsiasi lingua a qualsiasi lingua, 200 lingue | `facebook/nllb-200-distilled-600M` (portatile) o `nllb-200-3.3B` (produzione) |
| Centrato sull'inglese, alta qualità, 50 lingue | `facebook/mbart-large-50-many-to-many-mmt` |
| Esecuzioni brevi, inferenza economica, inglese-francese/tedesco/spagnolo | Modelli Helsinki-NLP / Marian |
| Latenza critica, lato browser | Marian quantizzato ONNX (~50 MB) |
| Massima qualità, disposti a pagare | GPT-4 / Claude / Gemini con prompt di traduzione |

Nel 2026 gli LLM superano i modelli MT specializzati su diverse coppie di lingue, in particolare sui contenuti idiomatici e sul contesto lungo. Il compromesso sono il costo per token e la latenza. Scegli un LLM quando la lunghezza del contesto, la coerenza stilistica o l'adattamento al dominio tramite prompt contano più del throughput.

## Mettilo in produzione

Salva come `outputs/skill-mt-evaluator.md`:

```markdown
---
name: mt-evaluator
description: Evaluate a machine translation output for shipping.
version: 1.0.0
phase: 5
lesson: 11
tags: [nlp, translation, evaluation]
---

Given a source text and a candidate translation, output:

1. Automatic score estimate. BLEU and chrF ranges you would expect. State whether a reference is available.
2. Five-point human-verifiable check list: (a) content preservation (no hallucinations), (b) correct language, (c) register / formality match, (d) terminology consistency with glossary if provided, (e) no truncation or length explosion.
3. One domain-specific issue to probe. E.g., for legal: named entities and statute citations. For medical: drug names and dosages. For UI: placeholder variables `{name}`.
4. Confidence flag. "Ship" / "Ship with review" / "Do not ship". Tie to the severity of issues found in step 2.

Refuse to ship a translation without a language-ID check on output. Refuse to evaluate without a reference unless the user explicitly opts in to reference-free scoring (COMET-QE, BLEURT-QE). Flag any content over 1000 tokens as likely needing chunked translation.
```

## Esercizi

1. **Facile.** Traduci un paragrafo inglese di 5 frasi in francese e poi di nuovo in inglese usando `nllb-200-distilled-600M`. Misura quanto il giro completo si avvicina all'originale. Dovresti vedere una conservazione semantica con deriva nella scelta delle parole.
2. **Medio.** Implementa un controllo di language-ID sugli output di traduzione usando `fasttext lid.176` o `langdetect`. Integralo nella chiamata MT in modo che le generazioni off-target vengano intercettate prima di restituire il risultato.
3. **Difficile.** Fai fine-tuning di `nllb-200-distilled-600M` su un corpus di dominio di 5.000 coppie a tua scelta. Misura il BLEU su un set di test prima e dopo il fine-tuning. Riporta quali tipi di frasi sono migliorati e quali sono peggiorati.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| BLEU | Punteggio di traduzione | Precisione di n-grammi con penalità di brevità. [0, 100]. |
| chrF | F-score sui caratteri | F-score a livello di carattere. Più sensibile per le lingue morfologicamente ricche. |
| NMT | MT neurale | Encoder-decoder transformer addestrato su testo parallelo. Il default dal 2017 in poi. |
| NLLB | No Language Left Behind | La famiglia di modelli MT di Meta per 200 lingue. |
| Constrained decoding | Output controllato | Forza la presenza / assenza di token o n-grammi specifici nell'output. |
| Hallucination | Contenuto inventato | Output del modello non supportato dalla sorgente. |

## Letture consigliate

- [Costa-jussà et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672) — il paper NLLB.
- [Post (2018). A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) — perché `sacrebleu` è l'unico modo corretto di riportare il BLEU.
- [Popović (2015). chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/) — il paper chrF.
- [Hugging Face MT guide](https://huggingface.co/docs/transformers/tasks/translation) — guida pratica al fine-tuning.
