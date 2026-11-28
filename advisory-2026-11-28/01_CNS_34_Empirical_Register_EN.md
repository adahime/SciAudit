# Flagship Journal Computational & Source-Data Defect Register: 34 Verified Cases Across *Nature*, *Science*, and *Cell* (2016–2026)

- **Prepared by:** Xingyu Zhang · Independent Researcher · ORCID: 0009-0005-6181-7465
- **Release Date:** 28 November 2026 (`v1.0`)
- **Master Empirical Archive:** https://doi.org/10.5281/zenodo.24581040
- **Public Code & Verification Repository:** https://github.com/adahime/SciAudit

## 1. Scope & Disclosure Boundary

This register documents **34** reproducible code or publisher Source-Data defects verified exclusively in flagship main-journal articles from *Nature* (23), *Science* (6), and *Cell* (5) between 2016 and 2026 (zero sister or sub-brand journals). Every entry passed deterministic static screening (Python standard library + NumPy, zero untrusted execution) followed by manual line-by-line inspection against the published Methods text, exact commit SHA, or publisher-hosted spreadsheet.

- **Neutrality Statement:** This file contains factual empirical records only (policy proposals are published separately). Every defect is recorded strictly as a verifiable software, statistical, or tabular implementation error, with no inference of intent or research misconduct.
- **COPE Escrow Policy:** 3 open reproducible benchmarks (`CNS-01` to `CNS-03`) are disclosed transparently with exact commit anchors; 31 active cases (`CNS-04` to `CNS-34`) are redacted behind 256-bit salted SHA-256 commitments for confidential editorial disclosure.

| Flagship Main Journal | Cases | Tier 1 | Tier 2 | Tier 3 | OpenAlex Citations | Crossref Citations | Prior Defect Notices |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Nature* (main journal) | 23 | 10 | 11 | 2 | 5,502 | 4,494 | 0 / 23 |
| *Science* (main journal) | 6 | 2 | 3 | 1 | 4,452 | 3,472 | 0 / 6 |
| *Cell* (main journal) | 5 | 3 | 0 | 2 | 2,716 | 2,428 | 0 / 5 |
| **Total Flagship Cohort** | **34** | **15** | **14** | **5** | **12,670** | **10,394** | **0 / 34** |

## 2. Part A — Open Reproducible Benchmarks (`CNS-01` to `CNS-03`)

Reproduce locally with `python reproduce_3_exemplars.py --case CNS-01|CNS-02|CNS-03 --repo <clone_dir>`.

### CNS-01 · *Science* (2020) · `10.1126/science.abb4218` (`PMC7146642`)
- **Citations:** 3,294 OpenAlex / 2,445 Crossref · **Tier:** Tier 1 · **Rules:** `GEO-001 / OMICS-003`
- **Repository & Commit:** `emergent-epidemics/covid19_npi_china` @ `b5d593773f3e6a1990f1cd095b08a8946a72fc5e`
- **Mechanism:** `code/fit_mobility_models.R` (L80–L82) passes `order(..., decreasing=TRUE)` (permutation indices) into `cor.test(..., method="spearman")` instead of `rank()`, producing `mean |Δρ| = 0.5007` and `max |Δρ| = 1.1164` across 31 valid dates (2020-01-20 flips `+0.8893 -> -0.2271`). In `code/model_selection.R`, L102 double-indexes `out$`Pois-BIC`[ord.plot][ord.plot][1]`, L120 runs full-panel `cv.glmnet`, L124 fits with `lambda = lambda0 + 1`, and L136–L137 applies `dpois()` to Negative Binomial predictions truncated at `-1000`.

```r
# code/fit_mobility_models.R
>> L080:   ord.case.i <- order(data.i$cumulative, decreasing = TRUE)
>> L081:   ord.mob.i <- order(data.i$mob, decreasing = TRUE)
>> L082:   rho.i <- try(cor.test(ord.case.i, ord.mob.i, method = "spearman"))

# code/model_selection.R
>> L101: ord.plot <- order(out$`Pois-BIC`, decreasing = FALSE)
>> L102: barplot(out$`Pois-BIC`[ord.plot] - out$`Pois-BIC`[ord.plot][ord.plot][1], names = row.names(out)[ord.plot], horiz = T, las = 2)
    ...
   L120: mycv <- cv.glmnet(D, Y_cv, nfolds=length(Y_cv), parallel=TRUE, family='poisson', alpha=alpha, keep=TRUE, standardize=TRUE)
   L121: lambda0 <- mycv$lambda.min
    ...
>> L124: glm.pois <- glmnet(D, Y_cv, family='poisson', lambda = lambda0 + 1, alpha=alpha,  maxit=1000000, standardize=TRUE)
    ...
>> L136: sum(dpois(Y_cv, pred_loo_negbinom, log=TRUE)) #ll nb
>> L137: sum(dpois(Y_cv, pred_loo_negbinom, log=TRUE)[which(dpois(Y_cv, pred_loo_negbinom, log=TRUE) > -1000)]) #ll nb with outliers removed
   L138: sum(dpois(Y_cv, exp(mycv$fit.preval[,which.min(mycv$cvm)]), log=TRUE)) #ll pois
```

### CNS-02 · *Cell* (2020) · `10.1016/j.cell.2020.05.032` (`PMC7254001`)
- **Citations:** 1,638 OpenAlex / 1,444 Crossref · **Tier:** Tier 1 · **Rules:** `OMICS-002 / OMICS-004`
- **Repository & Commit:** `guomics-lab/cvdsba` @ `ad9a83147008307c0d59ccf7463b2d7776a54451`
- **Mechanism:** `RF_roc_fortest19_20200425.Rmd` L120 runs row-wise `scale()` directly across the 19-patient held-out test matrix (`da.va`) before ROC evaluation; L128–L147 pre-filters 29 biomarkers using full-cohort volcano lists and full-train RF importance; L244–L270 sweeps 1,000 random seeds (`runif(1000,1,1000)`) over 3-fold CV accuracy before hardcoding `set.seed(42.349741)` (silently truncated by R to integer `42L`) and `fold = folds[[3]]` (L270; ROC at L289).

```r
# RF_roc_fortest19_20200425.Rmd
   L117: df3 <- t(apply(df3, 1, scale)) %>% as.data.frame()
    ...
>> L120: da.va <- t(apply(da.va, 1, scale)) %>% as.data.frame()
    ...
>> L128: prot.up <- read.csv("../../proteome_delect5/ZX_PT_up_volcano.csv")$X
>> L129: prot.dw <- read.csv("../../proteome_delect5/ZX_PT_dw_volcano.csv")$X
    ...
>> L244: for (i in runif(1000,1,1000)) {
   L245:     accu <- c()
>> L246:     set.seed(i)
>> L247:     folds <- createFolds(tmp$label,3)
    ...
>> L268:     set.seed(42.349741)
>> L269:     folds <- createFolds(tmp$label,3)
>> L270:     	   fold=folds[[3]]
    ...
   L288: predicts$observed <- label.va
>> L289: ROC <- roc(predicts$observed, as.numeric(predicts$ZX))
```

### CNS-03 · *Nature* (2023) · `10.1038/s41586-023-06344-6` (`PMC10511311`)
- **Citations:** 424 OpenAlex / 327 Crossref · **Tier:** Tier 1 · **Rules:** `GEO-001`
- **Repository & Commit:** `rocher-ros/rivermethaneflux` @ `cee67ffaa48743636090a8dab6fd6fc983032295`
- **Mechanism:** `code/main analysis/3_CH4_model_tuning.R` (L225, L268–L282) runs ungrouped random `initial_split(df, prop = .8)` across overlapping 3-month rolling windows and L302 computes plotted RMSE (Extended Data Fig. 2) as `exp(sqrt(mean((Log_CH4mean - .pred)^2))) - 0.1` (`0.9000` at zero error). `4_CH4_model_predict.R` L203 computes `se = exp(preds_mod$se) - .1` (`0.9000` at `se = 0`). `5_CH4_upscaling.R` (L92–L93) subtracts constant equilibrium `get_Ch4eq(...)` from monthly SDs (`SD(X - c) = SD(X)`), while L554–L566 omits flux multiplication in `*_ch4F_sd` and divides by flux in `*_ch4F_cv`, feeding `6_CH4_upscaling_uncertainty.R` (L784, L813) Monte Carlo `rnorm()`.

```r
# code/main analysis/3_CH4_model_tuning.R
>> L225:   split <- initial_split(df, prop = .8)
   L226:   train_df <- training(split)
   L227:   test_df <- testing(split)
    ...
   L268: monthly_models <- lst(
>> L269:   jan = . %>% filter(month %in% c(12,1,2)),
   L270:   feb = . %>% filter(month %in% 1:3),
    ...
   L301:   group_by(labels) %>% 
>> L302:   summarise(rmse = exp(sqrt(mean((Log_CH4mean - .pred)^2))) - 0.1 ) %>% 
   L303:   mutate(rms_label = paste("RMSE=", round(rmse, 2) ))

# code/main analysis/4_CH4_model_predict.R
   L201:     preds_1 <- tibble(COMID = df_predictors$COMID,
   L202:                       mean = exp(preds_mod$predictions) - .1,
>> L203:                       se = exp(preds_mod$se) - .1) %>% 

# code/main analysis/5_CH4_upscaling.R
   L091:          Dec_ch4ex = Dec_ch4 - get_Ch4eq(Dec_Tw + 273.15, elev),
>> L092:          Jan_ch4_sd = Jan_ch4_sd - get_Ch4eq(Jan_Tw + 273.15, elev),
>> L093:          Feb_ch4_sd = Feb_ch4_sd - get_Ch4eq(Feb_Tw + 273.15, elev),
    ...
   L553:          Dec_ch4F = Dec_ch4ex*Dec_k*12/1000*(DecWidth >= 0.3),
>> L554:          Jan_ch4F_sd = sqrt((2*Jan_ch4_sd/Jan_ch4ex)^2 + (2*Jan_k_sd/Jan_k)^2) *12/1000*(JanWidth >= 0.3),
   L555:          Feb_ch4F_sd = sqrt((2*Feb_ch4_sd/Feb_ch4ex)^2 + (2*Feb_k_sd/Feb_k)^2) *12/1000*(FebWidth >= 0.3),
    ...
>> L566:          Jan_ch4F_cv = sqrt((Jan_ch4_sd/Jan_ch4ex)^2 + (Jan_k_sd/Jan_k)^2)/(Jan_ch4ex*Jan_k)*100,
   L567:          Feb_ch4F_cv = sqrt((Feb_ch4_sd/Feb_ch4ex)^2 + (Feb_k_sd/Feb_k)^2)/(Feb_ch4ex*Feb_k)*100,

# code/main analysis/6_CH4_upscaling_uncertainty.R
   L783: variance_function <- function(mean_a, sd_a, mean_b, sd_b, mean_c, sd_c, n){
>> L784:   mc_a <- rnorm(n, mean_a, sd_a)
   L785:   mc_b <- rnorm(n, mean_b, sd_b)
    ...
   L812:   mutate(
>> L813:     Jan_var = variance_function(Jan_ch4ex, Jan_ch4_sd, Jan_k, Jan_k_sd, JanWidth, JanWidth*JanQcv, n = 1000 ), 
   L814:     Feb_var = variance_function(Feb_ch4ex, Feb_ch4_sd, Feb_k, Feb_k_sd, FebWidth, FebWidth*FebQcv, n = 1000 ),
```

## 3. Part B — COPE-Escrowed Salted SHA-256 Commitments (`CNS-04` to `CNS-34`)

Formula: `SHA-256(Unified_ID | doi_lowercase | Artifact_Hash | Rule_Family | Salt_256bit_Hex)`  
Verify batch reveal JSON against CSV: `python verify_salted_commitment.py --reveal-json <reveal.json> --public-csv 01_CNS_34_Empirical_Register.csv`

| Unified_ID | Tier | Venue (Year) | Citations | Layer | Rule_Family | Salted_SHA256_Commitment_64Hex |
|---|---|---|---|---|---|---|
| CNS-04 | Tier 1 | Science (2018) | ≥100 | Code / Repo | `CLIN-001 / OMICS-001` | `4c61d8f62664769a0dfd43e4618238682ae0b215cd75aedeb889683200f39a66` |
| CNS-05 | Tier 1 | Nature (2021) | ≥100 | Code / Repo | `OMICS-003` | `a058ce3f3aa4846c921dd6ab416f0d20d7aafadc1b29774cc3dff238ceb0504b` |
| CNS-06 | Tier 1 | Nature (2021) | ≥100 | Code / Repo | `CORE-TAINT-001 / CORE-TAINT-002` | `015bcd9d254e23aba97be5f31e45c35649dbcc4756537ea860f60dcf3f777621` |
| CNS-07 | Tier 1 | Cell (2022) | ≥100 | Code / Repo | `CLIN-002` | `d718e47f55b02ff6f3e1e018bf8017b04a77499975c5b3d5313ac800aca67d34` |
| CNS-08 | Tier 1 | Nature (2022) | ≥100 | Code / Repo | `GEO-001 / CORE-TAINT-001` | `d0bee87bb1e08a62c761a518b63b164c589986f6bf9d051beb2e28b3a56c9295` |
| CNS-09 | Tier 1 | Nature (2023) | ≥100 | Code / Repo | `CORE-TAINT-003` | `e996ef7a843b90370cdc23a074616bdc9d41bfad1d0de312ace6662613823cfd` |
| CNS-10 | Tier 1 | Nature (2023) | 50–99 | Code / Repo | `CORE-TAINT-003 / AICV-002` | `3a45729c71166a08277ffc43ec4a8fa749ad5c21fe52cbfee37f33fe14c503ac` |
| CNS-11 | Tier 1 | Nature (2024) | ≥100 | Code / Repo | `CORE-STAT-001 / CORE-STAT-003` | `9cf472425fa84ae817124ff1dcd4384dbd21cb82e59d51f7f7ffb2f93f9abbfb` |
| CNS-12 | Tier 1 | Nature (2025) | 10–49 | Code / Repo | `AICV-002 / CORE-TAINT-003` | `eae95048a23ec9c3c6a625c00a3bd7b63134a9ea9d1876b79f975a9c2d010b48` |
| CNS-13 | Tier 1 | Cell (2026) | 10–49 | Code / Repo | `CORE-TAINT-003 / AICV-002` | `43cc96a4b6f5bc0a8d2739c685e9b761603c3ce1408a35d87d972a5d8df43e5e` |
| CNS-14 | Tier 1 | Nature (2026) | 10–49 | Code / Repo | `AICV-002 / CORE-TAINT-003` | `83821ec631a0f69df2eebb892445f406e6a0ad278a75b776254293d0a85f112c` |
| CNS-15 | Tier 1 | Nature (2026) | 1–9 | Code / Repo | `CORE-STAT-005 / CORE-TAINT-001` | `30bbb71e5d74d56caad15550406926a98706b1ba7508617886abbf1e8ed07f69` |
| CNS-16 | Tier 2 | Science (2016) | ≥100 | Code / Repo | `GEO-002 / CORE-TAINT-001` | `57174a5f7ecc045e2de80c794a4a5349361e716fd6f030c3f5b5f74f4d6e864e` |
| CNS-17 | Tier 2 | Nature (2019) | ≥100 | Code / Repo | `CORE-TAINT-001 / OMICS-002` | `2ba3e378389f780b2dda68bff552c9994aee97a20e8052b8b95d807babc1f9a5` |
| CNS-18 | Tier 2 | Nature (2022) | ≥100 | Code / Repo | `OMICS-003 / OMICS-001` | `b4c036970cb7723fe0e9591a6e051a83f32bdba1bb99bc6b8a07ee1777fe503b` |
| CNS-19 | Tier 2 | Science (2022) | ≥100 | Code / Repo | `GEO-002 / CORE-TAINT-001` | `77c6b7253113ab38fe938e754960b8d7b526a68b6007559d08586f98f12f84d1` |
| CNS-20 | Tier 2 | Nature (2023) | ≥100 | Code / Repo | `CORE-TAINT-002 / GEO-002` | `6b1f31d268d0aa48e7459e9afdc20d3e8d65a2642b55c830ce6aa5aa66ab86b3` |
| CNS-21 | Tier 2 | Nature (2023) | 50–99 | Code / Repo | `CORE-TAINT-001 / OMICS-002` | `1879bbfe0bb89ce394d2b0f40aa60f3df58b02f9cc50ba25e620e848f003c5c2` |
| CNS-22 | Tier 2 | Nature (2023) | ≥100 | Code / Repo | `AICV-002 / AICV-003` | `7526f5ba439df516305fbb5fd0b65e1555e6c0e2365db75510c669f8cafae949` |
| CNS-23 | Tier 2 | Nature (2025) | 50–99 | Code / Repo | `CORE-TAINT-001 / AICV-002` | `7cc4a2850d99619303137284cf4499f5c3301581fefd82f02396102d1d65688e` |
| CNS-24 | Tier 2 | Nature (2025) | 50–99 | Code / Repo | `GEO-002 / NPE-002` | `6c9453f0195a88ade7778333c04506410689624e27019f49f4af0da7ac4b7154` |
| CNS-25 | Tier 2 | Science (2025) | 50–99 | Code / Repo | `CORE-TAINT-001 / MAT-002` | `3a848857c1ed66b342060663ada6a78325aa17b292a0fca0d377985ad1f21dea` |
| CNS-26 | Tier 2 | Nature (2026) | 10–49 | Publisher .xlsx | `STAT-006` | `595cd651a3b30065ecfbd2d5c436d793f4eb8b748dac61032ad437a5ca8f9ecd` |
| CNS-27 | Tier 2 | Nature (2026) | 10–49 | Code / Repo | `CORE-TAINT-001 / CORE-TAINT-002` | `3005c640a8f7a53c2a45f81cfbd9d345e055b4c11a110e0fa53f5e950b5f15a0` |
| CNS-28 | Tier 2 | Nature (2026) | 10–49 | Code / Repo | `GEO-002 / NPE-002` | `862d59a3f5f9f79cf9a3e723d28daf528bf8c9d396379c4e6215341805d949a9` |
| CNS-29 | Tier 2 | Nature (2026) | 10–49 | Publisher .csv | `CORE-STAT-001 / CORE-STAT-003` | `56fd95028969d3ae114b578d91a2b9945bcae1780407fab37b8253e8f5e06ecb` |
| CNS-30 | Tier 3 | Cell (2023) | ≥100 | Code / Repo | `OMICS-001` | `64f66fd699754a6d7b99c554420bb96738c9246565e6ee1f478186dfa5903432` |
| CNS-31 | Tier 3 | Science (2023) | 50–99 | Code / Repo | `CORE-TAINT-003` | `bbc33bf8c6e98618bd2219c2187f1508aff07048b432754b1ced75d19884e9da` |
| CNS-32 | Tier 3 | Nature (2025) | 10–49 | Code / Repo | `CORE-TAINT-001 / AICV-001` | `d732f15a51fa47e74d075792a0e3ce70653ac16995503f793b2a2bccd4357c6b` |
| CNS-33 | Tier 3 | Nature (2025) | 10–49 | Code / Repo | `GEO-002 / NPE-001` | `3984912fbac477466582f2335931ec3c72f931f6b63fd20ee0446b5dc45cb6fe` |
| CNS-34 | Tier 3 | Cell (2026) | 10–49 | Code / Repo | `GEO-001 / GEO-002` | `0d1f0a331d286dbfb009b967bd0b4f35982bec2c18bc0adf6f0bee6e380c3923` |
