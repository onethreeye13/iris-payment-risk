# Data card

Gaurav Bajaj (2026), *SynSEPA: A Synthetic SEPA Instant Payment Dataset for APP Fraud Detection Research*, SEPAGen, [source and upstream methodology](https://huggingface.co/datasets/EpiphanyTech/SynSEPA), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a simulation of authorised push payment fraud. The released labels reflect generated scenarios.

## Acquisition and transformations

Run `python train.py`. The URL in data.py pins revision bf1496693743159874b53e051c657b3e5dd20393 and file data/synsep_full_dataset.csv. SHA-256 is ebf1a76e105ec869da276708fef916cc50080c7f956be191ba782dfd93cd5ff5. If interrupted, remove the partial raw.csv before retrying. Keep raw.csv outside version control.

The CSV has 1,839,560 rows including 7,112 fraud labels. We read selected columns in chunks and retain ACC_000000 through ACC_001999 for a lightweight benchmark. This deterministic prefix preserves whole account histories but could introduce ordering bias. Exact duplicates are removed. Missing required values and conflicting transaction keys fail validation. Accounts without a strictly earlier payment are excluded at that instant. This leaves 368,489 observations with 1,464 fraud labels.

| Simulator input | Source and encoding |
|---|---|
| Amount | EUR, log(1 + amount) |
| Prior mean | Historical mean EUR for the sender, log(1 + mean) |
| Relative spend | Computed automatically as log(amount / prior mean) |
| First payment | No earlier transfer by that sender to that beneficiary |
| Cross-border | EU and non-EU routes pooled versus domestic |
| Hour | Integer 0–23 from the original simulation clock |
| Weekend | Saturday or Sunday from the timestamp |

EUR controls allow 0.01 through 100,000. Extreme or unrealistic combinations can extrapolate beyond the sample. Earlier test events may update history for later ones without using their labels. Equal timestamps share the same prior history. Display IDs are assigned after time sorting.

## Leakage audit and EDA

Original IDs distinguish FRD and TXN prefixes. They never reach the estimator. Excluded fields include fraud type, raw text, persona, recipient and sender identifiers, provider novelty flag and remittance categories. The provider flags every fraud payment as new, even for some repeated recipients. Recipient identifiers are used only to reconstruct prior contact. The non-EU category alone contains 1,922 positives and no negatives in the full source, motivating the broader geographic feature. Geographic shortcuts can persist even after grouping.

[Amounts](amounts.csv) show a pooled median of €349.77 for legitimate transfers versus approximately €715 for fraud, with considerable overlap and skew. Log transforms compress the long tail. [Monthly counts](monthly.csv) show sharp prevalence changes. These full-period diagnostics are descriptive. Source inspection included Q4, so this is a temporal benchmark with known generator quirks, not a blind external study. No raw identifiers or free text are in the published extract.
