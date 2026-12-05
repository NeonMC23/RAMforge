# Quality Guarantees

R5 reuses R3.1 quality evidence and evaluation; it does not invent semantic
validation.

## Execution quality check

`execution apply --quality-expected TEXT` builds a manual scenario from the
actual prompt/output budget and evaluates the generated output with the R3.1
scenario evaluator (normalised contains check + length/determinism rules).

- quality `passed` → promotion may proceed;
- quality `failed` → promotion Rejected even if throughput is excellent;
- quality `unknown/not-requested` → recorded as unknown; if `--require-quality`
  is used, strict preflight/promotion refuse.

## Observed safeguard

Prompt: "The capital of France is"; expected "Berlin"; model output included
Paris.

- session quality: `failed`;
- promotion: Rejected ("quality status failed does not satisfy the promotion
  policy");
- performance record count unchanged.

## Limits

- Contains/exact checks are lexical.
- A pass is scoped to the one prompt/config; it is not a general certification.
- No semantic judge is used.
- No quality suite is run automatically unless the user asks for a quality
  check.
- Quality evidence and performance evidence remain separate domains.
