# Interfacce demo per i modelli — Da una funzione a un'app condivisibile

> Una demo di un modello ha un solo contratto: un input, una chiamata al modello e un output. Metti un limite a ciascuna parte prima di condividere il link.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 11 · 13 (Building a Production LLM Application), Phase 17 · 08 (Inference Metrics), Phase 17 · 19 (AI Gateways)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scrivi il contratto di una demo (input, chiamata al modello e output), con un limite per ciascuna parte.
- Costruisci un'app HTTP con la sola libreria standard, con una pagina HTML, un endpoint JSON e un endpoint Server-Sent Events.
- Valida l'input in ordine di costo e restituisci errori JSON che indicano all'utente l'azione successiva.
- Proteggi una demo pubblica con un token bucket per client, un tetto di utilizzo giornaliero e un token di accesso opzionale.
- Scrivi log delle richieste che non conservano né il testo dell'input né l'indirizzo del client.
- Confronta la demo con la libreria standard con due versioni basate su framework e individua i segnali che indicano che una demo deve diventare un prodotto.

## Il problema

Il tuo modello funziona in un notebook. Ora un revisore vuole provare dieci input e un cliente vuole vedere un risultato su un telefono. Nessuno dei due aprirà il tuo notebook.

Una cella di notebook non ha limiti sull'input e non mostra alcun avanzamento. I suoi errori sono stack trace che solo tu sai leggere. Inoltre gira con le tue credenziali e il tuo budget. Se metti la cella dietro un URL pubblico senza modifiche, puoi aspettarti fallimenti come questi:

- Un utente incolla un documento di 40.000 caratteri. La chiamata al modello va avanti per un minuto e poi fallisce con uno stack trace.
- Uno script invia 500 richieste in un minuto. Ogni richiesta è una chiamata al modello a pagamento.
- La pagina non mostra nulla per otto secondi, così l'utente clicca il pulsante altre quattro volte.
- Il log del server conserva ogni input, compreso quello con il numero di conto di un cliente.

Un'interfaccia demo previene questi fallimenti con poco codice. Questa lezione ne costruisce una con la libreria standard di Python, così puoi vedere ogni parte. Poi costruisce la stessa demo con due framework popolari e confronta che cosa fa ciascuno per default.

## Il concetto

### Una demo è un contratto

Ogni demo ha tre parti. L'input è ciò che l'utente può inviare. La chiamata al modello trasforma l'input in un output. L'output è ciò che l'utente vede, e include gli errori.

Scrivi il contratto prima di scrivere la pagina:

| Parte | Domanda a cui rispondere | Risposta in questa lezione |
|------|--------------------|-----------------------|
| Input | Che tipo, che dimensione, quali caratteri? | Una stringa da 1 a 500 caratteri, senza caratteri di controllo |
| Chiamata al modello | Quanto dura una chiamata e quanto costa? | Un modello giocattolo basato su parole chiave, che gira in meno di un millisecondo senza costi |
| Output | Che cosa vede l'utente in caso di successo e di errore? | Un'etichetta, un punteggio e una risposta, oppure un errore JSON con un suggerimento |

Un notebook non ha limiti su nessuna delle tre parti. Una demo imposta un limite per ciascuna parte, e il server applica i limiti a ogni client.

```mermaid
flowchart LR
  Page[HTML form] --> Size[Body size check]
  Size --> Token[Access token check]
  Token --> Bucket[Token bucket per client]
  Bucket --> Valid[Input validation]
  Valid --> Cap[Daily usage cap]
  Cap --> Model[Model call]
  Model --> Reply[JSON reply or token events]
  Size -.->|413| Err[JSON error with a hint]
  Token -.->|401| Err
  Bucket -.->|429| Err
  Valid -.->|422| Err
  Cap -.->|503| Err
```

I controlli girano in ordine di costo. Una richiesta errata si ferma al primo controllo che non supera, quindi costa al server quasi nulla. La chiamata al modello viene per ultima, perché è l'unico passaggio che costa denaro.

### Valida prima che giri il modello

Il browser può controllare l'input prima di inviare qualsiasi cosa. Gli attributi `maxlength` e `required` su una text area danno un riscontro all'utente senza chiamate di rete. Questi controlli aiutano solo gli utenti onesti. Qualsiasi client può inviare una richiesta senza passare dalla pagina, quindi il server ripete ogni controllo.

Metti i controlli del server in ordine di costo:

1. Leggi l'header `Content-Length`. Rifiuta un body oltre il limite prima di leggerlo.
2. Fai il parsing del body JSON. Rifiuta un body che non è un oggetto JSON.
3. Controlla i campi. Rifiuta testo vuoto, testo oltre il limite e caratteri di controllo.
4. Spendi una chiamata al modello solo per una richiesta che ha superato tutti i controlli.

| Controllo fallito | Stato HTTP | Codice di errore |
|--------------|-------------|------------|
| Nessun header `Content-Length` | 411 Length Required | `length_required` |
| `Content-Length` non è un numero | 400 Bad Request | `bad_length` |
| Body oltre 4.096 byte | 413 Content Too Large | `body_too_large` |
| Il body si interrompe prima che arrivino `Content-Length` byte | 408 Request Timeout | `request_timeout` |
| Il content type non è JSON | 415 Unsupported Media Type | `unsupported_media_type` |
| Il body non è un oggetto JSON | 400 Bad Request | `bad_json` |
| Il testo manca, è vuoto, è troppo lungo o contiene caratteri di controllo | 422 Unprocessable Content | `missing_text`, `empty_text`, `text_too_long`, `control_characters` |

L'RFC 9110 definisce questi codici di stato e i loro nomi.

Gli esempi fanno parte del design dell'input. Un esempio mostra all'utente che aspetto ha un buon input. Dà anche al revisore un test con un clic. Scegli un esempio per ogni classe di output. Questa demo ha un esempio positivo, uno negativo e uno neutro.

### Mostra che il modello sta lavorando

Una chiamata al modello può durare diversi secondi. Senza riscontro, l'utente non sa distinguere un modello lento da una pagina rotta. Un utente che non vede cambiamenti può cliccare di nuovo, e allora il server riceve una seconda richiesta a pagamento.

La pagina di questa lezione offre quattro tipi di riscontro:

- Disabilita il pulsante di invio mentre una richiesta è in corso.
- Mostra il tempo trascorso e lo aggiorna ogni 100 millisecondi.
- Mostra il time to first token quando arriva il primo token.
- Mostra il tempo totale quando la richiesta termina.

Quando hai studiato le [metriche di inferenza](../../08-inference-metrics-goodput/), il time to first token (TTFT) era una metrica del server. La pagina demo mostra lo stesso numero all'utente, misurato nel browser.

### Invia l'output come stream

Un modello linguistico produce la risposta un token alla volta. Se il server aspetta l'ultimo token, l'utente aspetta l'intera generazione. Se il server invia ogni token appena è pronto, l'utente inizia a leggere dopo il primo token.

Server-Sent Events (SSE) è il formato standard per questo scopo. La risposta ha il content type `text/event-stream`. Ogni evento è un gruppo di righe `event:` e `data:`, e una riga vuota chiude l'evento. Lo standard WHATWG HTML definisce il formato.

```text
event: token
data: {"index":0,"text":"Label:"}

event: token
data: {"index":1,"text":" positive."}

event: done
data: {"label":"positive","score":1.0,"tokens":11}
```

Il browser ha un'interfaccia `EventSource` per SSE, ma invia solo richieste GET. Una richiesta GET mette l'input nell'URL, e web server e proxy scrivono gli URL nei loro access log. Questa demo invece invia una richiesta POST con un body JSON. La pagina legge la risposta con `fetch()` e `response.body.getReader()`, e fa da sé il parsing del formato degli eventi.

Uno stream ha un problema che una singola risposta JSON non ha. Il server invia lo stato 200 prima del primo token. Se il modello fallisce dopo, il server non può cambiare lo stato. Quindi il server invia un evento `error` nello stream, e la pagina lo mostra come errore.

Quando hai costruito l'[applicazione LLM di produzione](../../../11-llm-engineering/13-production-app/), un framework inviava i token via SSE al posto tuo. Questa lezione scrive a mano lo stesso protocollo, così puoi vedere ogni riga che il server invia.

### Scrivi errori su cui l'utente può agire

Un messaggio di errore ha due compiti. Dice all'utente che cosa è successo e che cosa fare dopo. Uno stack trace non assolve nessuno dei due compiti per un estraneo.

Ogni errore di questa demo ha la stessa forma JSON:

```json
{
  "error": {
    "code": "text_too_long",
    "message": "The text has 812 characters. The limit is 500.",
    "hint": "Shorten the text to 500 characters or fewer.",
    "request_id": "a8f3c2b435e3"
  }
}
```

- `code` è un nome stabile. Il codice client e i test lo confrontano.
- `message` enuncia il fatto, con i numeri di cui l'utente ha bisogno.
- `hint` dà all'utente un'azione.
- `request_id` collega la segnalazione di un utente a un singolo record di log.

L'RFC 9457 definisce un formato di errore standard per le API HTTP, chiamato problem details. Questa demo usa una forma più piccola per lo stesso scopo. Usa l'RFC 9457 quando altri team chiamano la tua API.

### Condividi una demo pubblica in sicurezza

Un link pubblico cambia chi può inviare richieste. Pianifica un controllo per ogni rischio:

| Rischio | Controllo in questa demo | Controllo per un pubblico più ampio |
|------|----------------------|-------------------------------|
| Un client invia troppe richieste | Un token bucket per client, con 429 e `Retry-After` | Limiti per utente dopo l'accesso |
| Degli estranei trovano il link | Un token di accesso opzionale nell'header `Authorization` | Single sign-on con un identity provider |
| Il costo totale cresce senza limite | Un tetto di utilizzo giornaliero, con 503 e `Retry-After` | Limiti di spesa e alert presso il provider del modello |
| Input molto grande o insolito | Limite di dimensione del body, limite di lunghezza del testo, controllo dei caratteri di controllo | Moderazione dei contenuti su input e output |
| I log conservano input privato | Record con la lunghezza dell'input e un hash con chiave del client | Un periodo di conservazione e il controllo degli accessi sui log |

Un token bucket usa due numeri. La capacità è il burst più grande che un client può inviare. Il tasso di ricarica è la frequenza di richieste a lungo termine. Ogni richiesta prende un token, e il bucket si ricarica in modo continuo fino alla sua capacità:

```text
tokens = min(capacity, tokens + refill_rate * seconds_since_last_request)
accept the request if tokens >= 1, then subtract 1
```

Quando il bucket è vuoto, il server risponde `429 Too Many Requests`. L'RFC 6585 definisce lo stato 429 e permette al server di aggiungere un header `Retry-After`. Questa demo aggiunge sempre l'header, con il numero di secondi fino al token successivo. La pagina legge l'header e disabilita il pulsante per quel tempo.

La demo usa l'indirizzo IP del client come chiave del bucket. Dietro un reverse proxy, ogni richiesta arriva dall'indirizzo del proxy, quindi tutti gli utenti condividono un solo bucket. In quel caso, leggi l'indirizzo del client da un header impostato dal tuo proxy. Non fidarti di quell'header se arriva da qualsiasi altra fonte, perché un client può inserirvi qualsiasi valore.

Quando hai studiato gli [AI gateway](../../19-ai-gateways/), il gateway applicava i rate limit per tenant. Una demo ha bisogno dello stesso controllo su scala più piccola. Un rate limit controlla ogni client, ma non il totale. Cento client che restano ciascuno sotto il limite possono comunque consumare l'intero budget. Un tetto di utilizzo conta tutte le chiamate al modello in un giorno e rifiuta le chiamate dopo un numero fisso.

I log richiedono la stessa attenzione dell'input. L'handler predefinito di `http.server` scrive l'indirizzo IP del client e la riga di richiesta su standard error. Se l'input è nell'URL, l'input finisce nel log. Questa demo sostituisce quella riga di log. Ogni richiesta scrive un record con la route, lo stato, il codice di errore, la latenza e la lunghezza dell'input. L'indirizzo del client diventa un hash con chiave, così puoi contare le richieste per client senza memorizzare l'indirizzo.

Di' agli utenti che cosa conservi. La pagina demo dice che il server conserva la lunghezza del testo e mai il testo stesso.

### Quando una demo diventa un prodotto

Una demo serve persone note in sessioni brevi da un solo processo. Questi segnali ti dicono che la demo è ormai un prodotto:

- Persone esterne al tuo team la usano ogni settimana.
- Qualcuno chiede un obiettivo di uptime, o segnala un'interruzione.
- Gli utenti chiedono di accedere, salvare i risultati o vedere la cronologia.
- Il costo settimanale del modello è una voce di budget.
- L'input include dati coperti da un contratto o da una legge.

| Proprietà | Demo | Prodotto |
|----------|------|---------|
| Utenti | Persone note, sessioni brevi | Persone sconosciute, uso quotidiano |
| Stato | Nessuno | Account, cronologia, risultati salvati |
| Disponibilità | Best effort, un processo | Un obiettivo scritto, repliche, un responsabile reperibile |
| Controllo dei costi | Un tetto di utilizzo giornaliero | Quote per utente e fatturazione |
| Observability | Un record di log per richiesta | Trace, metriche e alert |

Quando vedi questi segnali, sposta la demo sullo stack di produzione della lezione sull'applicazione LLM di produzione. Quello stack aggiunge autenticazione vera, modelli di fallback, tracing e tracciamento dei costi per utente.

```figure
demo-token-bucket
```

## Costruiscilo

Il codice è un unico file, `code/main.py`, senza dipendenze oltre la libreria standard. Esegui prima l'autotest:

```bash
python3 code/main.py
npx tsx code/main.ts
```

L'autotest controlla il validatore, il token bucket, il formato dello stream e un vero round trip HTTP. Avvia il server su una porta libera, invia tre richieste, ferma il server ed esce. Avvia il server per un browser solo quando ti serve:

```bash
python3 code/main.py --serve
npx tsx code/main.ts --serve
```

Apri `http://127.0.0.1:8000` in un browser. Premi Ctrl+C per fermare il server.

### Passo 1: La chiamata al modello

Il modello è un contatore giocattolo di parole chiave. Etichetta il testo come positivo, negativo o neutro. Produce anche una breve risposta, un token alla volta.

```python
def classify(text):
    words = WORD_RE.findall(text.lower())
    positive = sum(1 for word in words if word in POSITIVE)
    negative = sum(1 for word in words if word in NEGATIVE)
    score = (positive - negative) / max(1, positive + negative)
    if score > 0:
        label = "positive"
    elif score < 0:
        label = "negative"
    else:
        label = "neutral"
    return {"label": label, "score": round(score, 3), "positive_cues": positive,
            "negative_cues": negative, "words": len(words)}


def generate(text):
    result = classify(text)
    reply = (
        f"Label: {result['label']}. Positive cues: {result['positive_cues']}. "
        f"Negative cues: {result['negative_cues']}. Words read: {result['words']}."
    )
    parts = reply.split(" ")
    yield parts[0]
    for part in parts[1:]:
        yield " " + part
```

Un modello reale sostituisce `generate` e nient'altro. Metti al suo interno una chiamata API o un modello locale. Mantieni la firma: entra una stringa, escono dei token. Il validatore, i limiti e la pagina restano invariati.

### Passo 2: Validazione e risposte di errore

Una sola classe di eccezione porta ogni errore. Contiene lo stato HTTP, un codice stabile, un messaggio, un suggerimento ed eventuali header di risposta.

```python
class DemoError(Exception):
    def __init__(self, status, code, message, hint, headers=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.hint = hint
        self.headers = dict(headers or {})


def validate_text(payload, max_chars=MAX_CHARS):
    if "text" not in payload:
        raise DemoError(422, "missing_text", 'The field "text" is missing.', 'Add a "text" field with your input.')
    text = payload["text"]
    if not isinstance(text, str):
        raise DemoError(422, "text_not_string", 'The field "text" is not a string.', "Send the input as a string.")
    text = text.strip()
    if not text:
        raise DemoError(422, "empty_text", "The text is empty.", "Type a sentence or pick an example.")
    if len(text) > max_chars:
        raise DemoError(422, "text_too_long", f"The text has {len(text)} characters. The limit is {max_chars}.",
                        f"Shorten the text to {max_chars} characters or fewer.")
    if CONTROL_RE.search(text):
        raise DemoError(422, "control_characters", "The text contains control characters.",
                        "Remove the hidden characters, then send the text again.")
    return text
```

Il validatore rimuove prima gli spazi iniziali e finali. Un testo di soli spazi fallisce quindi come vuoto, e il suggerimento dice all'utente che cosa scrivere. `check_body_size` e `parse_json_body` usano lo stesso schema per i casi 411, 413, 415 e 400. `error_body` trasforma qualsiasi `DemoError` nella forma JSON della sezione sul concetto.

### Passo 3: Il token bucket

```python
class TokenBucket:
    def __init__(self, capacity, refill_per_second, now):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be positive")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self.tokens = float(capacity)
        self.updated = now

    def take(self, now, cost=1.0):
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
        self.updated = now
        if self.tokens >= cost:
            self.tokens -= cost
            return 0.0
        return (cost - self.tokens) / self.refill_per_second
```

`take` restituisce 0.0 quando accetta la richiesta. Altrimenti restituisce i secondi che mancano perché il bucket abbia abbastanza token. Il server arrotonda quel valore per eccesso e lo invia in `Retry-After`.

`RateLimiter` tiene un bucket per client in un `OrderedDict`. Un lock protegge il dizionario, perché `ThreadingHTTPServer` gestisce ogni richiesta in un thread proprio. Quando il dizionario ha più di `max_clients` voci, il limiter rimuove il client con la richiesta più vecchia. Un client rimosso ottiene un bucket pieno alla richiesta successiva. Imposta `max_clients` sopra il numero di client attivi che ti aspetti.

Il limiter prende un argomento `clock`. I test passano un `FakeClock`, così un test può far avanzare il tempo di dieci secondi senza attesa. `UsageCap` usa lo stesso schema di clock per il totale giornaliero. Conta le chiamate in finestre fisse di 86.400 secondi e, quando il conteggio è pieno, restituisce i secondi fino alla finestra successiva.

### Passo 4: Lo stream

```python
def sse_event(event, data):
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


def stream_events(text, generate_fn=generate, delay=0.0, sleep=time.sleep):
    count = 0
    try:
        for token in generate_fn(text):
            yield sse_event("token", {"index": count, "text": token})
            count += 1
            if delay:
                sleep(delay)
    except Exception:
        yield sse_event("error", MODEL_ERROR)
        return
    result = classify(text)
    yield sse_event("done", {"label": result["label"], "score": result["score"], "tokens": count})
```

`json.dumps` scrive un a capo dentro una stringa come i due caratteri `\n`. Ogni evento ha quindi una sola riga di dati senza a capo grezzi. Un a capo grezzo nei dati romperebbe il formato dell'evento.

Il generatore intercetta un errore del modello e invia un evento `error`, perché il server ha già inviato la riga di stato. Gli argomenti `delay` e `sleep` rallentano lo stream per un browser e mantengono veloci i test.

### Passo 5: L'handler delle richieste

`DemoHandler` estende `BaseHTTPRequestHandler`. L'handler POST esegue i controlli nell'ordine della sezione sul concetto:

```python
def do_POST(self):
    app = self.server.app
    request_id = uuid.uuid4().hex[:12]
    client_id = self.client_address[0]
    started = time.perf_counter()
    route = self.path if self.path in self.routes else "other"
    status, code, chars = 200, None, 0
    try:
        declared = self.headers.get("Content-Length")
        try:
            if route == "other":
                raise DemoError(404, "not_found", "This endpoint does not exist.",
                                "Send requests to /api/predict or /api/stream.")
            size = check_body_size(declared, app.config.max_body_bytes)
        except DemoError:
            self.drain(int(declared) if declared and declared.isdigit() else 0)
            raise
        try:
            body = self.rfile.read(size)
        except TimeoutError:
            self.close_connection = True
            raise DemoError(408, "request_timeout", "The request body did not arrive in time.",
                            "Send the request again with the full body.") from None
        app.admit(client_id, self.headers.get("Authorization"))
        text = app.read_text(self.headers.get("Content-Type"), body)
        chars = len(text)
        app.charge()
        if route == "/api/predict":
            self.send_json(200, predict(text), request_id)
        else:
            code = self.send_stream(text, request_id)
    except DemoError as err:
        status, code = err.status, err.code
        self.send_error_json(err, request_id)
    except TimeoutError:
        status, code = 408, "request_timeout"
        self.close_connection = True
    except Exception:
        status, code = 500, "internal_error"
        self.send_error_json(DemoError(500, "internal_error", "The server failed on this request.",
                                       "Try again. Quote the request id if you report the problem."), request_id)
    finally:
        latency_ms = (time.perf_counter() - started) * 1000
        app.log.record(request_id, route, client_id, status, chars, latency_ms, code)
```

`admit` controlla il token di accesso e il token bucket. `charge` controlla il tetto giornaliero. Gira per ultimo, così solo le richieste valide contano contro il tetto. Ogni richiesta scrive un record di log nel blocco `finally`, comprese quelle rifiutate. Il record conserva `route`, mai il path grezzo, perché un path può portare una query string con il testo dell'utente.

Quattro dettagli prevengono fallimenti facili da non vedere:

- `timeout = 10` sulla classe dell'handler chiude una connessione quando il client smette di inviare. Senza di esso, un client che dichiara 100 byte e ne invia 10 tiene occupato un thread del server per sempre. L'handler invia un errore JSON 408 con l'id della richiesta e chiude la connessione. Un timeout dopo l'inizio dello stream chiude soltanto la connessione, perché la riga di stato è già stata inviata.
- `log_message` ritorna senza output. Questo elimina la riga di log predefinita con l'indirizzo del client e la riga di richiesta.
- `drain` legge e scarta fino a 64 KiB di un body rifiutato. L'RFC 1122 dice che TCP invia un reset quando un host chiude una connessione con dati non letti. Il client può allora perdere la risposta 413.
- `send_stream` intercetta `BrokenPipeError` e chiude il generatore. Quando l'utente chiude la scheda, il modello si ferma e la richiesta non costa più nulla.

`BaseHTTPRequestHandler` usa HTTP/1.0 per default. La fine di un body in streaming è allora il momento in cui il server chiude la connessione. Un server che usa HTTP/1.1 invia il body con la chunked transfer coding per lo stesso scopo.

### Passo 6: La pagina

`render_page` restituisce un unico documento HTML con uno stile inline e uno script inline. La pagina non carica script, font o immagini esterni. Lo script legge lo stream così:

```javascript
const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";
while (true) {
  const chunk = await reader.read();
  if (chunk.done) { break; }
  buffer += decoder.decode(chunk.value, { stream: true });
  let cut = buffer.indexOf("\n\n");
  while (cut >= 0) {
    const frame = parseFrame(buffer.slice(0, cut));
    buffer = buffer.slice(cut + 2);
    cut = buffer.indexOf("\n\n");
    if (frame.event === "token") { output.textContent += frame.data.text; }
  }
}
```

Un chunk di rete può terminare a metà di un evento. Il reader tiene la parte incompleta in `buffer` finché non arriva la riga vuota.

La pagina scrive l'output del modello con `textContent` e mai con `innerHTML`. L'output del modello è testo non fidato. Supponi che la pagina inserisca una risposta come HTML e che la risposta contenga un elemento con un attributo `onerror`. Quell'attributo può allora eseguire codice nel browser dell'utente.

Il server invia anche un header `Content-Security-Policy` con `default-src 'none'`. La policy consente uno script inline e uno stile inline, identificati dai loro hash SHA-256. Il browser rifiuta ogni altro script, compreso uno script che un attaccante inietta nella pagina.

```python
def csp_hash(source):
    digest = hashlib.sha256(source.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"
```

### Passo 7: Eseguilo e prova a romperlo

Avvia il server, poi usa `curl` da un secondo terminale. Invia sette richieste di fila a un server appena avviato. Il bucket contiene cinque token e ne riceve uno nuovo ogni due secondi:

```bash
for i in 1 2 3 4 5 6 7; do
  curl -s -o /dev/null -w '%{http_code} ' -X POST http://127.0.0.1:8000/api/predict \
    -H 'Content-Type: application/json' -d '{"text": "ok"}'
done
```

```text
200 200 200 200 200 429 429
```

Aspetta dieci secondi, poi invia un testo vuoto:

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: application/json' -d '{"text": ""}'
```

```json
{"error": {"code": "empty_text", "message": "The text is empty.", "hint": "Type a sentence or pick an example.", "request_id": "e3e3599feaea"}}
```

Osserva lo stream di eventi con `curl -N`, che disattiva il buffering dell'output:

```bash
curl -N -X POST http://127.0.0.1:8000/api/stream \
  -H 'Content-Type: application/json' -d '{"text": "The screen is bright."}'
```

Per richiedere un token di accesso, imposta `DEMO_ACCESS_TOKEN` prima di avviare il server. La pagina mostra allora un campo per il token.

```bash
export DEMO_ACCESS_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
echo "$DEMO_ACCESS_TOKEN"
python3 code/main.py --serve
npx tsx code/main.ts --serve
```

Esegui i test:

```bash
python3 -m unittest discover -s code/tests -v
```

I test HTTP avviano il server sulla porta 0, così il sistema operativo sceglie una porta libera. `tearDown` ferma il server e verifica che il suo thread sia terminato.

## Usalo

Due framework Python costruiscono lo stesso tipo di demo con meno codice: Gradio e Streamlit. Entrambi gli esempi qui sotto importano il contratto da `main.py`, quindi il validatore e il modello restano gli stessi. Non ti serve nessuno dei due framework per eseguire `main.py` o i test.

### Componenti attorno a una funzione

Gradio mette un'interfaccia web attorno a una funzione Python. I componenti di input e output descrivono il contratto, e una funzione generatore invia l'output parziale.

```python
import os

import gradio as gr

from main import EXAMPLES, MAX_CHARS, DemoError, classify, generate, validate_text


def label_text(text):
    try:
        clean = validate_text({"text": text})
    except DemoError as err:
        raise gr.Error(f"{err.message} {err.hint}")
    label = classify(clean)["label"]
    reply = ""
    for token in generate(clean):
        reply += token
        yield reply, label


demo = gr.Interface(
    fn=label_text,
    inputs=gr.Textbox(label="Text to label", lines=5, max_length=MAX_CHARS),
    outputs=[gr.Textbox(label="Reply"), gr.Textbox(label="Label")],
    examples=list(EXAMPLES),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.queue(max_size=20).launch(auth=("demo", os.environ["DEMO_PASSWORD"]))
```

Ogni `yield` sostituisce l'intero valore dell'output. La funzione quindi produce a ogni passo la risposta completa fino a quel momento.

Imposta `flagging_mode` in modo consapevole prima di condividere un link. La modalità predefinita mostra un pulsante di segnalazione. Quando un utente lo preme, Gradio scrive input e output in un file CSV sul server. Il valore `"never"` rimuove il pulsante.

`queue(max_size=20)` limita il numero di richieste in attesa. Il limite di concorrenza predefinito è una chiamata in esecuzione per evento. Un modello lento serve quindi un utente alla volta finché non alzi il limite. Gradio crea anche endpoint API all'avvio dell'app, così gli script possono chiamare la demo senza la pagina. Il tuo rate limit deve valere anche per quegli endpoint.

### Uno script che riparte a ogni input

Streamlit esegue l'intero script dall'alto in basso ogni volta che l'utente cambia un widget. Un form raccoglie i valori dei suoi widget e li invia in un unico batch quando l'utente preme il pulsante di invio.

```python
import streamlit as st

from main import EXAMPLES, MAX_CHARS, DemoError, classify, generate, validate_text

st.title("Toy sentiment demo")
st.caption("Do not paste private data.")

example = st.selectbox("Start from an example", ["", *EXAMPLES])
with st.form("demo"):
    text = st.text_area("Text to label", value=example, max_chars=MAX_CHARS)
    submitted = st.form_submit_button("Run model")

if submitted:
    try:
        clean = validate_text({"text": text})
    except DemoError as err:
        st.error(f"{err.message} {err.hint}")
    else:
        st.write_stream(generate(clean))
        st.write(f"Label: {classify(clean)['label']}")
```

`st.write_stream` prende direttamente il generatore e scrive ogni chunk appena arriva. Carica un modello reale con `@st.cache_resource`, perché lo script gira di nuovo a ogni invio. Il decoratore mantiene una sola copia del modello per tutte le sessioni.

### Che cosa fa ciascuna opzione per default

| Esigenza | Libreria standard (questa lezione) | Gradio | Streamlit |
|------|--------------------------------|--------|-----------|
| Form, esempi, area del risultato | Scrivi tu l'HTML | `Interface` li costruisce dai componenti e da `examples` | Widget come `st.text_area` e `st.selectbox` |
| Limite di lunghezza dell'input | `maxlength` sulla pagina e un controllo sul server | `max_length` su `Textbox` | `max_chars` su `st.text_area` |
| Output parziale | Scrivi tu SSE e il lettore dello stream | Una funzione generatore, in cui ogni `yield` sostituisce l'output | `st.write_stream` con un generatore di chunk |
| Visualizzazione dell'avanzamento | Scrivi tu il timer | Un indicatore di avanzamento sull'area di output, impostato da `show_progress` | `st.write_stream` mostra ogni chunk appena arriva |
| Errori per l'utente | JSON con `code`, `message`, `hint`, `request_id` | `raise gr.Error(...)` mostra il messaggio | `st.error(...)` mostra il messaggio |
| Concorrenza | Un thread per richiesta, nessun limite | Una coda, con una chiamata in esecuzione per evento per default | Ogni interazione riesegue lo script per quella sessione |
| Link pubblico | Gestisci tu il server e il dominio | `launch(share=True)` dà un link che scade dopo una settimana | Fai il deploy dell'app su un server |
| Accesso | Un controllo del bearer token | `launch(auth=...)` con nomi utente e password | `st.login()` con un provider OpenID Connect |
| Rate limit e tetto di costo | Token bucket e tetto giornaliero | Il tuo codice, con l'indirizzo del client preso dalla richiesta | Il tuo codice |
| Input che lo strumento scrive su disco | Solo la lunghezza dell'input, nel log | Campioni segnalati in un file CSV, a meno di `flagging_mode="never"` | Decide il tuo codice |

I framework fanno risparmiare più lavoro sulla pagina: il form, gli esempi, la visualizzazione dell'avanzamento e l'output parziale. Ne fanno risparmiare meno sui rischi di un link pubblico. In tutte e tre le versioni, il rate limit, il tetto di costo e la privacy dei log sono compito tuo. La versione con la libreria standard mostra ciascuna di queste parti, così sai che cosa controllare in un framework.

## Mettilo in produzione

Questa lezione produce `outputs/skill-demo-interface-checklist.md`. Dagli la descrizione di una demo di un modello o il suo codice. Restituisce una revisione con esito positivo o negativo del contratto, del riscontro, degli errori e dei controlli per un link pubblico. A ogni fallimento è associata una correzione.

## Esercizi

1. Imposta `BUCKET_CAPACITY` a 2 e `REFILL_PER_SECOND` a 1. Prevedi l'output del ciclo di sette richieste. Poi eseguilo e confronta.
2. Aggiungi un campo `language` al body della richiesta. Accetta solo `"en"`. Restituisci un errore 422 con un suggerimento per qualsiasi altro valore e aggiungi due test.
3. Trova una frase che il modello giocattolo etichetta in modo sbagliato, come "The screen is not good." Aggiungila come quarto esempio, con una nota sulla pagina che spieghi il limite.
4. Metti la demo dietro un reverse proxy sulla tua macchina. Aggiungi un'opzione `trust_proxy` che legge `X-Forwarded-For` solo dall'indirizzo del proxy. Scrivi un test che dimostri che un client non può scegliere la propria chiave di bucket.
5. Sostituisci `generate` con una chiamata a un'API di un modello che restituisce i token come stream. Mantieni il validatore, i limiti e il formato degli eventi. Confronta il time to first token nella pagina con la latenza nel log del server.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Contratto della demo | "L'interfaccia" | I limiti dell'input, la chiamata al modello e la forma dell'output, errori compresi |
| Token bucket | "Un rate limiter" | Un contatore per client che si ricarica a un tasso fisso fino a una capacità. Ogni richiesta usa un token |
| Retry-After | "Riprova più tardi" | Un header di risposta con il numero di secondi, o una data, dopo cui il client può riprovare |
| Server-Sent Events | "Lo streaming" | Una risposta `text/event-stream` di righe `event:` e `data:`, con una riga vuota dopo ogni evento |
| Time to first token | "La latenza" | Il tempo dalla richiesta al primo token sullo schermo dell'utente |
| Tetto di utilizzo | "Il budget" | Un limite al numero totale di chiamate al modello in una finestra di tempo, per tutti i client insieme |
| Hash con chiave | "Un ID anonimo" | Un HMAC dell'indirizzo del client con un salt segreto. È uno pseudonimo: chiunque abbia il salt può verificare un indirizzo noto |
| Content Security Policy | "CSP" | Un header di risposta che dice al browser quali script, stili e connessioni la pagina può usare |

## Letture consigliate

- [Python `http.server` documentation](https://docs.python.org/3/library/http.server.html): le classi del server, il default HTTP/1.0, la riga di log predefinita e l'avvertenza che il modulo non è per la produzione.
- [WHATWG HTML Standard, server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html): il formato dello stream di eventi e l'interfaccia `EventSource`.
- [MDN, Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events): esempi del formato degli eventi e dell'API del browser.
- [MDN, Using readable streams](https://developer.mozilla.org/en-US/docs/Web/API/Streams_API/Using_readable_streams): come leggere il body di una risposta `fetch()` chunk per chunk.
- [MDN, Using the Fetch API](https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch): richieste con body JSON e gestione delle risposte.
- [MDN, 429 Too Many Requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/429) e [MDN, Retry-After](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Retry-After): lo stato del rate limit e il suo header.
- [MDN, Content Security Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CSP): hash per gli script inline e la direttiva `default-src`.
- [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.html): codici di stato HTTP aggiuntivi, tra cui 429.
- [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html): semantica HTTP, tra cui 413, 415 e 422.
- [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457.html): problem details, un formato di errore JSON standard per le API HTTP.
- [RFC 1122](https://www.rfc-editor.org/rfc/rfc1122.html): requisiti degli host, incluso il reset TCP alla chiusura con dati non letti (sezione 4.2.2.13).
- [Gradio, Sharing your app](https://gradio.app/guides/sharing-your-app): link di condivisione, autenticazione, la pagina delle API e i rate limit.
- [Gradio, Streaming outputs](https://gradio.app/guides/streaming-outputs): le funzioni generatore come output parziale.
- [Gradio, Interface](https://gradio.app/docs/gradio/interface): `examples`, `flagging_mode` e `concurrency_limit`.
- [Gradio, Using flagging](https://gradio.app/guides/using-flagging): dove finiscono su disco i campioni segnalati.
- [Streamlit, Basic concepts](https://docs.streamlit.io/get-started/fundamentals/main-concepts): il flusso di dati a ogni rerun.
- [Streamlit, st.write_stream](https://docs.streamlit.io/develop/api-reference/write-magic/st.write_stream) e [Streamlit, Caching](https://docs.streamlit.io/develop/concepts/architecture/caching): output parziale e un modello che si carica una sola volta.
- [Streamlit, st.login](https://docs.streamlit.io/develop/api-reference/user/st.login): accesso con un provider OpenID Connect.
