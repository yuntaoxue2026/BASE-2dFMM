# Pinned comparator source

The paired GCV comparison uses the fixed-effect step of the two-dimensional
functional mixed-effects framework of Cao et al., specifically the `fbps`
smoother with its GCV default from the author code:

- Repository: <https://github.com/Cheng-0621/2dFMM>
- Pinned commit: `63e8f38a2c04e2231765c60a5078ddab62f3c822`
- File: `2DFMM.R`
- SHA-256: `8fd04ac0089699155e1a45ecc18303464cd429d708d82fac0bf2295a5596e4f2`

The third-party source file is not redistributed here. Fetch and verify it with

```bash
python3 scripts/fetch_cao_source.py
```

or pass a local copy with `--source PATH`; the same checksum is enforced. The
script writes `vendor/2DFMM.R` (ignored by git).

`fbps_installed.txt` records the signature of the installed `refund` 0.1-40
function used for the reported results (`selection = "GCV"`).
