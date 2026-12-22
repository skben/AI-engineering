# Sicurezza — segreti, rotazione delle chiavi API, audit log, guardrail

> Elimina la proliferazione dei segreti con vault centralizzati (HashiCorp Vault, AWS Secrets Manager, Azure Key Vault). Non memorizzare mai credenziali in file di configurazione, file env nel VCS, fogli di calcolo. Usa ruoli IAM al posto delle chiavi statiche; OIDC per la CI/CD. Il pattern dell'AI gateway è la soluzione del 2026: app → gateway → provider di modelli, con il gateway che recupera le credenziali dal vault a runtime. Ruoti nel vault e tutte le app le recepiscono in pochi minuti: niente redeploy, niente messaggi Slack "chi ha la nuova chiave". Policy di rotazione ≤90 giorni; scansiona con TruffleHog / GitGuardian / Gitleaks a ogni commit. Zero-trust: MFA, SSO, RBAC/ABAC, token a breve durata, postura del dispositivo. Lo scrubbing delle PII usa il riconoscimento di entità per mascherare PHI/PII prima dell'inoltro; la tokenizzazione coerente (approccio Mesh) mappa i valori sensibili su segnaposto stabili, così l'LLM preserva la semantica di codice/relazioni. Egress di rete: i servizi LLM in una subnet VPC/VNet dedicata che consente solo `api.openai.com`, `api.anthropic.com` ecc.; blocca tutto il resto in uscita. L'incidente del 2026 che ha guidato il tema: l'attacco alla supply chain di Vercel, in cui credenziali CI/CD compromesse hanno esfiltrato variabili d'ambiente da migliaia di deployment dei clienti.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy PII-scrubber + audit-log writer)
**Prerequisites:** Phase 17 · 19 (AI Gateways), Phase 17 · 13 (Observability)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Elencare i quattro anti-pattern della gestione dei segreti (file di configurazione nel VCS, env hardcoded, fogli di calcolo, chiavi statiche) e indicare le alternative.
- Spiegare il pattern dell'AI gateway che recupera dal vault come standard di produzione del 2026.
- Implementare uno scrubber di PII con tokenizzazione coerente (stesso valore → stesso segnaposto) in modo che la semantica sopravviva.
- Nominare l'incidente di supply chain di Vercel del 2026 e cosa ha insegnato sull'igiene delle credenziali CI/CD.

## Il problema

Uno stagista fa il commit di `.env` con le chiavi API. Lo cancella subito. Le chiavi sono già nella cronologia di git: la scansione di GitGuardian le intercetta, e il tuo processo di rotazione è "scrivi al team su Slack, aggiorna 40 file di configurazione, rilascia di nuovo tutti i servizi." 8 ore dopo, metà dei tuoi servizi è live e metà aspetta le finestre di deploy.

Separatamente, i prompt degli utenti includono "My SSN is 123-45-6789." Il prompt va a OpenAI. Hai un BAA ma la tua policy interna prevede di mascherare le PII prima dell'inoltro. Non l'hai fatto.

Separatamente, il pod LLM del tuo cluster EKS può raggiungere qualsiasi host su internet. Qualcuno esfiltra dati tramite una query DNS verso un dominio controllato da un attaccante. Niente l'ha bloccato.

La sicurezza dei servizi LLM deve coprire tutti e tre i vettori e poi dimostrarlo. Credenziali basate su vault. Scrubbing delle PII. Filtraggio dell'egress di rete. Audit log come traccia delle prove.

## Il concetto

### Vault centralizzato + recupero tramite ruolo IAM

**Vault**: HashiCorp Vault, AWS Secrets Manager, Azure Key Vault, GCP Secret Manager. Un'unica fonte di verità.

**Ruolo IAM**: l'app/gateway si autentica con la propria identità IAM, non con una chiave statica. Il vault restituisce il segreto per la durata del token.

**Il pattern dell'AI gateway**: il gateway recupera `OPENAI_API_KEY` dal vault al momento della richiesta. Ruoti nel vault; la richiesta successiva ottiene la nuova chiave. Nessun redeploy.

### Policy di rotazione ≤ 90 giorni

Tutte le chiavi API, i token root del vault, le credenziali CI/CD. Rotazione automatizzata dove possibile. Rotazione manuale registrata e tracciata.

### Scansione dei segreti

- **TruffleHog** — regex + entropia sui commit.
- **GitGuardian** — commerciale, alta accuratezza.
- **Gitleaks** — OSS, gira in CI.

Eseguili a ogni commit. Blocca la PR se viene rilevato un nuovo segreto.

### Postura zero-trust

- MFA obbligatoria su tutti gli account.
- SSO via SAML/OIDC.
- RBAC (basato sui ruoli) o ABAC (basato sugli attributi) per un accesso a grana fine.
- Token a breve durata (ore, non giorni).
- Postura del dispositivo — solo dispositivi aziendali con cifratura del disco.

### Scrubbing di PII / PHI

Prima che il prompt lasci la tua infrastruttura:

1. Riconoscimento di entità (spaCy NER, Presidio, commerciali).
2. Maschera le entità trovate: `"My SSN is 123-45-6789"` → `"My SSN is [SSN_TOKEN_A3F]"`.
3. Tokenizzazione coerente (approccio Mesh): lo stesso valore corrisponde allo stesso segnaposto, così l'LLM preserva le relazioni.
4. Mappatura inversa opzionale per la risposta dell'LLM.

I filtri regex statici catturano i pattern di base; il NER ne cattura di più. Usali entrambi.

### Guardrail di input + output

Input: blocca jailbreak noti, argomenti vietati; rate limit per utente.

Output: scrub con regex per segreti trapelati (pattern di chiavi API, pattern di email in contesti di rifiuto), classificatore per le violazioni di policy.

### Whitelist dell'egress di rete

Servizi LLM in una subnet dedicata:
- Whitelist: `api.openai.com`, `api.anthropic.com`, endpoint del database vettoriale, endpoint del vault.
- Tutto il resto: scarta.
- DNS tramite un resolver con sola allowlist (evita l'esfiltrazione con DNS tunneling).

### Audit log

Log immutabile di ogni chiamata LLM con:
- Timestamp.
- Utente / tenant.
- Hash del prompt (non il prompt grezzo, per la privacy).
- Modello + versione.
- Conteggio dei token.
- Costo.
- Hash della risposta.
- Eventuali scatti dei guardrail.

Conserva secondo il requisito normativo (SOC 2 1 anno, HIPAA 6 anni).

### L'incidente Vercel del 2026

Attacco alla supply chain: credenziali CI/CD compromesse hanno esfiltrato variabili d'ambiente da migliaia di deployment dei clienti. Lezione: le credenziali CI/CD equivalgono a quelle di produzione. Conservale nel vault. Limitane lo scope. Ruotale con decisione.

### Numeri da ricordare

- Policy di rotazione: ≤ 90 giorni.
- Scansione a ogni commit: TruffleHog / GitGuardian / Gitleaks.
- Vercel 2026: credenziali CI/CD compromesse → migliaia di variabili d'ambiente dei clienti trapelate.
- Retention degli audit log: SOC 2 = 1 anno, HIPAA = 6 anni.

```figure
i4-vault-rotation
```

## Usalo

`code/main.py` implementa un semplice scrubber di PII con tokenizzazione coerente e un audit log append-only.

## Mettilo in produzione

Questa lezione produce `outputs/skill-llm-security-plan.md`. Dati ambito normativo e stato attuale, pianifica la migrazione al vault, lo scrubber, l'egress, l'audit log.

## Esercizi

1. Esegui `code/main.py`. Invia due prompt che citano lo stesso SSN. Conferma che entrambi ricevano lo stesso segnaposto.
2. Progetta la policy di egress di rete per un deployment vLLM-su-EKS che chiama OpenAI + Anthropic + Weaviate.
3. Scopri una chiave nella cronologia di git (vecchia di 2 anni). Qual è la risposta corretta: ruotare la chiave, ripulire la cronologia o entrambe? Giustifica.
4. Il tuo audit log cresce di 10 GB/giorno. Progetta i livelli di retention (hot 30 giorni, warm 12 mesi, cold 6 anni).
5. Argomenta se la tokenizzazione inversa (riscrivere i valori reali nella risposta dell'LLM) valga la complessità rispetto a lasciare visibili i segnaposto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Vault | "secrets store" | Servizio centralizzato di gestione delle credenziali |
| IAM role | "identity-based auth" | Ruolo assunto dall'app; restituisce credenziali a breve durata |
| OIDC for CI/CD | "cloud-issued tokens" | Nessuna chiave statica in CI — identità via OIDC |
| TruffleHog / GitGuardian / Gitleaks | "secret scanners" | Rilevamento dei segreti al momento del commit |
| RBAC / ABAC | "access control" | Basato sui ruoli vs basato sugli attributi |
| PII scrubbing | "data masking" | Rimuovere o tokenizzare le entità sensibili |
| Consistent tokenization | "stable placeholders" | Stesso valore → stesso token ogni volta |
| Mesh approach | "Mesh tokenization" | Pattern di tokenizzazione che preserva la semantica |
| Egress whitelist | "outbound allowlist" | Solo i domini consentiti sono raggiungibili |
| Audit log | "immutable history" | Registro append-only per la compliance |

## Letture consigliate

- [Doppler — Advanced LLM Security](https://www.doppler.com/blog/advanced-llm-security)
- [Portkey — Manage LLM API keys with secret references](https://portkey.ai/blog/secret-references-ai-api-key-management/)
- [Datadog — LLM Guardrails Best Practices](https://www.datadoghq.com/blog/llm-guardrails-best-practices/)
- [JumpServer — Secrets Management Best Practices 2026](https://www.jumpserver.com/blog/secret-management-best-practices-2026)
- [Microsoft Presidio](https://github.com/microsoft/presidio) — rilevamento e anonimizzazione delle PII.
- [HashiCorp Vault docs](https://developer.hashicorp.com/vault/docs)
