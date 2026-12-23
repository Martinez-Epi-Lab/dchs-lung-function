# Preparing the study data

## Import and linkage

The import routines retain source rows, numeric Stata codes and value labels. Before linking records they check identifiers for missing values, ambiguity and collisions, and check dates against the expected formats. They also check CSV column counts, encoding, required fields and uniqueness where the source specifies one row per child.

If a companion wheeze CSV is supplied, the program matches rows by identifier and compares the substantive fields with the Stata file. Numeric comparisons allow for export precision. Categories, dates, event names and missing values must agree.

The analysis uses first and recurrent TB histories to classify measurements relative to TB diagnosis. Measurements on the diagnosis date count as post-TB. Each record retains its source codes alongside standardised visit labels.

## Reference scores and covariates

The code calculates pre- and post-bronchodilator GLI scores, South African oscillometry reference scores and paired measurements from the study extracts. It leaves scores missing for nonpositive measurements or values outside the applicable reference range.

The GLI Global lookup table, `GLIgl_lookup`, comes from version 0.5 of the R package rspiro. Supply the lookup separately. The program checks its checksum and reads it with Python’s `rdata` package. The rspiro DESCRIPTION file lists GPL (>= 2) for the package.

The baseline and pulmonary function test (PFT) files encode sex differently. The preparation code recodes each separately. Standardisation of baseline covariates uses the baseline sample. Birthweight in the respiratory analyses uses the respiratory cohort.

## Cohorts and Table 1

The joint models include children represented in the PFT extract. The descriptive cohort combines the eligible outcome samples after applying the timing rules for each outcome. A child can contribute to one outcome without contributing to another.

Table 1 reports parity as the median and quartiles. The binary indicators for sex, site, ethnicity, prematurity, HIV exposure, child HIV and low birthweight compare each source value with the specified positive code. For these indicators a missing value falls in the reference category. The private audit records the original values and the number assigned to the reference category because of missingness. Smoking and alcohol indicators preserve missing values.

Child records provide counts of children, live births and multiple births. Four counts require earlier recruitment records that are absent from the extracts. These are antenatal enrolment, antenatal loss to follow-up, pregnancy loss and total antenatal exclusions. The core analysis marks them as `not_reconstructable_from_supplied_inputs`. The final Figure S1 uses the manuscript counts. Figure S2 summarises valid measurements by modality and scheduled visit.

## Lung function

The 75 PFT input specifications cover continuous spirometry, binary patterns, trajectories, individual mechanics, sensitivity analyses, paired and unpaired MMEF, change in MMEF, X6 and 17 pre-TB Cox outcomes. Each specifies the dates, age limits, pairing rules, covariates, scale, follow-up and child weights. Scheduled visits and exact-age windows are applied separately.

The primary analysis estimates background trends by visit, height and sex using observations before TB or from children without TB. Shared-factor estimates use posterior draws from the primary models. In the [Cox analyses](PRETB_MODELS.md), follow-up for a measurement ends at the earliest of the next eligible measurement, two years, first TB or censoring.

## Wheeze and FeNO

Respiratory follow-up in the descriptive cohort ends at the earliest of age 10 years 6 months, study exit or the administrative end date. Measurements must precede censoring and occur before exact age 10.5 years.

[Wheeze models](WHEEZE_MODELS.md) distinguish scheduled visits from participant-initiated episodes. Consecutive qualifying contacts at most 30 days apart form one episode. Risk time splits at age boundaries and at TB diagnosis, with no lag. The primary and adjusted models each use their own complete cases.

The main [FeNO analysis](FENO_MODELS.md) allows early attendance at the nominal 12-month visit. For children diagnosed with TB in infancy, measurements before diagnosis cannot enter that comparison. Other main visits use exact-age and censoring rules. The supplementary analysis distinguishes future, previous and no TB and has its own eligibility criteria. Age and height are standardised before complete-case selection in the supplementary analysis and after selection in the main analysis. Dedicated FeNO visit labels take priority on duplicate dates. If there is no exposure contrast, the analysis records that the coefficient cannot be estimated.
