# Changelog

## 1.0.0 (2026-12-12)

First release.

- `detect()` / `is_injection()` with a 0 to 1 score, verdict (safe / suspicious / injection), categories and readable reasons
- 47 rules for instruction override, jailbreak personas, system prompt extraction, data exfiltration (including markdown image leaks), tool abuse, fake chat delimiters and authority claims
- detection of hidden Unicode (zero-width, bidi, tag characters), leetspeak, dotted words, and base64 / hex / ROT13 / reversed payloads
- concept features with typo-tolerant matching so reworded attacks are caught
- logistic regression written from scratch, trained on 583 bundled examples (English plus some Roman Urdu, French, Spanish, German)
- `sanitize()` and `wrap_untrusted()` for safer prompts
- CLI: `scan`, `batch` (CSV/JSONL), `eval` (cross validation, held-out set, own data), `sanitize`, `serve`
- HTTP API with `/v1/scan` and `/v1/sanitize`
- held-out results: precision 1.000, recall 0.740 on 100 unseen examples
