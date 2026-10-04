# Security

This folder tracks FedXAI's security issues from the day they are found to the day they are fixed.

| File | What it is |
| --- | --- |
| `REGISTER.md` | The register: every issue, its severity, status, where it is in the code, the fix and how to check it. The source of truth. |
| `SECURITY_REGISTER.pdf` | The same register as a PDF, for sharing. Regenerate it after every change. |

## Workflow

1. **New issue found:** add a row to the summary table and a section with Where / Risk / Fix / Check, status `Open`, today's date.
2. **If it can be detected in code:** add a detector to `scripts/security_check.py` so the check below reports it.
3. **Fixed:** set the status to `Fixed` and fill in the Fixed date; add a line to the change log; add a test where possible.
4. **Check and publish:**

```bash
python -m scripts.security_check
python scripts/generate_pdf.py docs/security/REGISTER.md docs/security/SECURITY_REGISTER.pdf
```

`security_check` lists every issue it can detect and whether the code still has it. It also warns
when the register says `Fixed` but the code still has the issue, or the other way round.
`tests/test_security_register.py` runs as part of the test suite: it keeps SQL injection out of the
code and keeps the register and the checker in step.

Rule: no deployment outside a developer laptop while any Critical or High issue is `Open`.
