# Vendored MIST implementation

`Alloo2024_EvolvingDevolving.py` is the authors' reference implementation
for

> S. J. Alloo, K. S. Morgan, D. M. Paganin, K. M. Pavlov, *Separating edges
> from microstructure in X-ray dark-field imaging: evolving and devolving
> perspectives via the X-ray Fokker–Planck equation*, Opt. Express 33, 3577
> (2025).

Source: [samanthaalloo/EvVSDev_SBXIFokkerPlanck](https://github.com/samanthaalloo/EvVSDev_SBXIFokkerPlanck),
under the MIT licence (copyright (c) 2026 samanthaalloo), included here as
[LICENSE](LICENSE). It covers both script files in this directory.

`Alloo2024_EvolvingDevolving.published.py` is the file exactly as published.
Nothing imports it; it is kept to check the patch against and to diff a new
release against.

## The patch

Three constants that were local variables are keyword arguments, defaulting
to the published values:

| argument | default | what it does | in |
|---|---|---|---|
| `cutoff` | 10 | Low/mid-pass boundary that recombines the dark-field solution | `Multiple_Evolving`, `Multiple_Devolving` |
| `alpha_divisor` | 10000 | Tikhonov parameter is `std(A) / alpha_divisor` | `Multiple_Evolving`, `Multiple_Devolving` |
| `regkr2` | 0.0001 | Regularisation of the inverse Laplacian, in rad^2 um^-2 | `invLaplacian`, and every algorithm that calls it |

The change is confined to signatures, the removal of the three assignments,
and passing `regkr2` through four call sites. No arithmetic changed.
`tests/unit/test_mist.py::test_the_patch_changes_nothing_at_the_published_values`
runs both files on the same data and checks that the results are identical.

Outside this directory, mobato negates the `phase` channel to match UMPA's
sign (`builtin/mist.py`); the script's own `Phase_*.tif` is unchanged.

## Updating to a new release

1. Replace `Alloo2024_EvolvingDevolving.published.py` with the new file.
2. Copy it over `Alloo2024_EvolvingDevolving.py` and re-apply the patch (the
   table above is the whole of it).
3. Run the test suite; the equivalence test fails if the patch drifted.

The file is stored with its original CRLF line endings; a `.gitattributes`
rule keeps git from normalising them.
