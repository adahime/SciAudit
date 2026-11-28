# 三大顶刊正刊计算与源数据缺陷实证台账：*Nature*、*Science*、*Cell* 34 例可复现记录（2016–2026）

- **整理与核验：** Xingyu Zhang（独立研究者 · ORCID: 0009-0005-6181-7465）
- **发布日期：** 2026 年 11 月 28 日（`v1.0`）
- **总实证档案库：** https://doi.org/10.5281/zenodo.24581040
- **公开代码与验真仓库：** https://github.com/adahime/SciAudit

## 1. 统计口径与披露边界

本台账仅记录在三大顶刊正刊（*Nature* 23 例、*Science* 6 例、*Cell* 5 例，2016–2026 年，不含任何子刊）中核实的 **34** 例可复现计算或 Source Data 表格缺陷。全部条目均经纯 Python 标准库 + NumPy 确定性静态扫描后，对照论文 Methods 原文、固定 Commit 哈希或出版商工作簿逐行人工复核。

- **中立声明：** 本文件仅记录客观技术事实，不含政策主张（相关技术倡议独立发布）。所有条目仅描述可复现的代码、公式或表格错误，不对作者主观意图作推断。
- **COPE 托管机制：** `CNS-01` 至 `CNS-03` 为公开复现基准；`CNS-04` 至 `CNS-34`（31 例在审案例）通过 256 位随机盐值 SHA-256 承诺脱敏封存，用于向期刊科研诚信部门定向保密披露。

| 顶刊正刊名称 | 核实总数 | Tier 1 | Tier 2 | Tier 3 | OpenAlex 被引 | Crossref 被引 | 既有纠错通告 |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Nature*（正刊） | 23 | 10 | 11 | 2 | 5,502 | 4,494 | 0 / 23 |
| *Science*（正刊） | 6 | 2 | 3 | 1 | 4,452 | 3,472 | 0 / 6 |
| *Cell*（正刊） | 5 | 3 | 0 | 2 | 2,716 | 2,428 | 0 / 5 |
| **三大顶刊正刊合计** | **34** | **15** | **14** | **5** | **12,670** | **10,394** | **0 / 34** |

## 2. A 部分 — 公开可复现技术基准（`CNS-01` 至 `CNS-03`）

运行本地复现：`python reproduce_3_exemplars.py --case CNS-01|CNS-02|CNS-03 --repo <本地仓库目录>`。

### CNS-01 · *Science* (2020) · `10.1126/science.abb4218`（`PMC7146642`）
- **被引：** OpenAlex 3,294 / Crossref 2,445 · **等级：** Tier 1 · **规则族：** `GEO-001 / OMICS-003`
- **仓库与 Commit：** `emergent-epidemics/covid19_npi_china` @ `b5d593773f3e6a1990f1cd095b08a8946a72fc5e`
- **机制：** `code/fit_mobility_models.R`（L80–L82）将返回排列索引的 `order(..., decreasing=TRUE)` 替代 `rank()` 传入 Spearman 相关检验，31 个有效日期平均偏差 `|Δρ| = 0.5007`、最大偏差 `1.1164`（2020-01-20 由 `+0.8893` 翻转为 `−0.2271`）；`code/model_selection.R` L102 双重索引 `[ord.plot][ord.plot][1]`、L120 全量面板 `cv.glmnet`、L124 `lambda = lambda0 + 1` 以及 L136–L137 对负二项预测调用 `dpois()` 并截断于 `-1000`。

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

### CNS-02 · *Cell* (2020) · `10.1016/j.cell.2020.05.032`（`PMC7254001`）
- **被引：** OpenAlex 1,638 / Crossref 1,444 · **等级：** Tier 1 · **规则族：** `OMICS-002 / OMICS-004`
- **仓库与 Commit：** `guomics-lab/cvdsba` @ `ad9a83147008307c0d59ccf7463b2d7776a54451`
- **机制：** `RF_roc_fortest19_20200425.Rmd` L120 在 ROC 评估前直接对 19 例留出测试队列（`da.va`）逐行 `scale()`；L128–L147 基于全队列火山图与全训练集重要性预筛 29 个特征；L244–L270 遍历 1,000 个随机种子择优后硬编码 `set.seed(42.349741)`（R 内部静默截断为整数 `42L`）与单折 `folds[[3]]`（L270；ROC 位于 L289）。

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

### CNS-03 · *Nature* (2023) · `10.1038/s41586-023-06344-6`（`PMC10511311`）
- **被引：** OpenAlex 424 / Crossref 327 · **等级：** Tier 1 · **规则族：** `GEO-001`
- **仓库与 Commit：** `rocher-ros/rivermethaneflux` @ `cee67ffaa48743636090a8dab6fd6fc983032295`
- **机制：** `3_CH4_model_tuning.R`（L225、L268–L282）对重叠 3 个月滚动观测执行无河段分组随机划分，L302 以 `exp(sqrt(mean((Log_CH4mean - .pred)^2))) - 0.1` 标注 Extended Data Fig. 2 RMSE（零误差处恒得 `0.9000`）；`4_CH4_model_predict.R` L203 回算标准误 `exp(preds_mod$se) - .1` 在 `se = 0` 处恒得 `0.9000`；`5_CH4_upscaling.R`（L92–L93）从标准差中减去平衡常数（违背 `SD(X - c) = SD(X)`），L554–L566 在 `*_ch4F_sd` 漏乘通量并在 `*_ch4F_cv` 除以通量，流入 `6_CH4_upscaling_uncertainty.R`（L784、L813）蒙特卡洛抽样。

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

## 3. B 部分 — COPE 托管加盐 SHA-256 承诺表（`CNS-04` 至 `CNS-34`）

承诺公式：`SHA-256(Unified_ID | doi_lowercase | Artifact_Hash | Rule_Family | Salt_256bit_Hex)`  
验真命令：`python verify_salted_commitment.py --reveal-json <私密揭示JSON> --public-csv 01_CNS_34_Empirical_Register.csv`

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
