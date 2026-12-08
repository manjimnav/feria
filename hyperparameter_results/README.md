# Validation-selected hyperparameters

The generated appendix replaces the historical single-configuration tables with
the configurations used by the revised rolling experiment. It contains nine
multi-page tables: one for each of the eight local stations and one for the
global experiment. Each table reports all 17 methods and the four test years,
including ExtraTrees and the separately tuned TSL variants.

There are **544 local configurations** (8 stations × 17 methods × 4 folds) and
**68 global configurations** (17 methods × 4 folds). Selection uses minimum
validation RMSE separately within each station/model/selection/year group.
There is no selection of a favourable test year, averaging of configurations,
or new model training. The repeated fits reuse the selected hyperparameters;
H1--H3 are outputs of the same model, rather than separately tuned predictors.

From the repository root:

```shell
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/feria-matplotlib \
  notebookvenv/bin/python paper/export_hyperparameters.py --update-paper
```

Without `--update-paper`, the script refreshes the generated section, tables
and audit data only. With that option, it replaces the old hyperparameter
appendix with `\input{hyperparameter_configuration.tex}`. Later appendix
sections and all other manuscript text are preserved. Repeated integration
leaves this inclusion unchanged.

The manuscript now references **Supplementary Material S1** instead of embedding
the nine hyperparameter tables. The supplement marker makes `--update-paper`
leave that decision unchanged. Generate the standalone PDF with:

```shell
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/feria-matplotlib \
  notebookvenv/bin/python paper/export_hyperparameter_pdf.py
```

The PDF is `paper/supplementary/hyperparameter_configurations.pdf`: one title
and notation page followed by nine landscape table pages (S1--S9). It reads the
verified JSON, checks its hash, and checks rendered text bounds in every table
cell. Its own manifest records all 612 configuration identities and the PDF
hash. The original LaTeX export remains available separately.

Sources are the raw tuning results, the exact selected-run identifiers exported
for the performance tables, and fitted-run metadata. The exporter independently
reselects validation winners and rejects discrepancies with the manuscript's
selected fits. It checks every local parameter dictionary against its run-code
hash and every global reference fit against its selected tuning parameters.
The original eight station table labels are retained, and `tab:hyp_global`
identifies the additional global table.

`configurations.json` preserves the full saved parameter dictionaries, numerical
precision, validation errors and run identifiers. `configurations.csv` provides
the same information in a flat, searchable form, including JSON columns for
model, selection and complete parameters. `manifest.json` records source,
exporter and output SHA-256 hashes. Tables are in `../tables/hyperparameters/`;
the complete LaTeX section is `../hyperparameter_configuration.tex`. This section
embeds all nine table bodies and can be copied as a self-contained block; the
individual table files provide convenient station-specific exports.

Each table has one row per model and four test-year columns (2019--2022).
Parameter names are listed once below the model name; each annual cell gives
the corresponding ordered tuple, starting with lookback M. This replaces four
rows per model while preserving all 612 annual configurations. The nine tables
contain 153 model rows. CSV and JSON exports retain one record per annual fit.

The tables show four significant digits for continuous values. Ridge's saved
`log10_alpha` coordinate is converted to the fitted penalty alpha. The TSL
lambda is reported before its output-dependent normalization. Internal framework
and reshape flags are omitted from the table, while the full JSON preserves
them. Shared neural limits (100 epochs and early-stopping patience 10) and the
predefined Weather Ridge input subset are described once in the section.
Unknown model hyperparameters produce an error rather than being silently
dropped. Longtable column widths fit within the manuscript text width, and
headers repeat when a table continues on another page.
