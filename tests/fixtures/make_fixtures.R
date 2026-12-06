# Reference values from the R package gosset for the Python tests.
#
# Each block reproduces a test, an example or a vignette chunk of gosset
# and stores the values the Python tests compare. Run from the repository
# root with R and the packages gosset, PlackettLuce, climatrends, gnm,
# BradleyTerry2 and jsonlite installed:
#   Rscript tests/fixtures/make_fixtures.R path/to/gosset
#
# The argument is a clone of https://github.com/AgrDataSci/gosset, for the
# CHIRPS data of vignette 1 (vignettes/nicabean_chirps.rda). Install gosset
# from that clone so the reference matches its commit, recorded in `meta`.

suppressPackageStartupMessages({
  library(gosset)
  library(PlackettLuce)
  library(climatrends)
  library(gnm)
  library(jsonlite)
})

out = list()
df = function(x) {
  x = as.data.frame(x)
  for (n in names(x)) if (is.factor(x[[n]])) x[[n]] = as.character(x[[n]])
  rownames(x) = NULL
  x
}

# vignette 1: trait prioritization and crop performance ---------------------
data("nicabean", package = "gosset")
dat = nicabean$trial
covar = nicabean$covar
traits = unique(dat$trait)
R = vector(mode = "list", length = length(traits))
for (i in seq_along(traits)) {
  dat_i = subset(dat, dat$trait == traits[i])
  R[[i]] = rank_tricot2(data = dat_i, items = "item", input = "rank", id = "id")
}
baseline = which(grepl("OverallAppreciation", traits))
kendall = lapply(R[-baseline], function(X) kendallTau(x = X, y = R[[baseline]]))
kendall = do.call("rbind", kendall)
kendall$trait = traits[-baseline]
out$v1_kendall = df(kendall)
mod = lapply(R, PlackettLuce)
out$v1_coef = lapply(mod, function(m) unname(coef(m)))
gosset_src = commandArgs(trailingOnly = TRUE)[1]
if (is.na(gosset_src)) gosset_src = "../gosset"
load(file.path(gosset_src, "vignettes", "nicabean_chirps.rda"))
newnames = dimnames(chirps)[[2]]
newnames = gsub("chirps-v2.0.", "", newnames)
newnames = gsub("[.]", "-", newnames)
dimnames(chirps)[[2]] = newnames
rain = rainfall(chirps, day.one = covar$planting_date, span = 45)
out$v1_rain = df(rain)
yield = which(grepl("Yield", traits))
G = group(R[[yield]], index = 1:length(R[[yield]]))
pldG = cbind(G, rain)
tree = pltree(G ~ Rtotal, data = pldG, alpha = 0.1)
out$v1_tree_coef = unname(as.matrix(coef(tree)))
out$v1_node_labels = node_labels(tree)
out$v1_node_rules = df(node_rules(tree))
out$v1_top_items = df(top_items(tree, top = 3))
out$v1_reliability = df(reliability(tree, ref = "Amadeus 77"))
out$v1_pseudoR2 = df(pseudoR2(tree))
Overall = PlackettLuce(R[[baseline]])
Yield = PlackettLuce(R[[yield]])
out$v1_anova = df(anova(Overall))[, 2:5]

# vignette 2: gari-eba consumer testing -------------------------------------
data("cassava", package = "gosset")
pack = c("option_a", "option_b", "option_c")
check = "Obasanjo-2"
markets = c("Nigeria", "Cameroon")
traits2 = list(); R2 = list()
for (m in markets) {
  dat_m = cassava[cassava$country == m, ]
  tr = sub("_pos$", "", grep("_pos$", names(dat_m), value = TRUE))
  tr = tr[colSums(!is.na(dat_m[paste0(tr, "_pos")])) > 0]
  traits2[[m]] = tr
  R2[[m]] = lapply(tr, function(t) {
    suppressWarnings(rank_tricot(dat_m, items = pack, input = paste0(t, c("_pos", "_neg")),
                                 validate.rankings = TRUE))
  })
  names(R2[[m]]) = tr
}
out$v2_traits = traits2
mod2 = lapply(R2, function(r) lapply(r, PlackettLuce))
out$v2_rankings_nigeria_overall = unname(unclass(R2$Nigeria$overall))
out$v2_items_nigeria = colnames(unclass(R2$Nigeria$overall))
out$v2_coef = lapply(mod2, function(m) lapply(m, function(x) unname(coef(x))))
rel = lapply(markets, function(m) {
  r = reliability(mod2[[m]][["overall"]], ref = check)
  r$market = m
  r
})
out$v2_reliability = df(do.call("rbind", rel))
kd = lapply(markets, function(m) {
  tr = setdiff(traits2[[m]], "overall")
  k = do.call("rbind", lapply(tr, function(t) kendallTau(R2[[m]][[t]], R2[[m]][["overall"]])))
  k$trait = tr
  k$market = m
  k
})
out$v2_kendall = df(do.call("rbind", kd))
nga = cassava$country == "Nigeria"
G2 = suppressWarnings(rank_tricot(cassava[nga, ], items = pack,
                                  input = c("overall_pos", "overall_neg"),
                                  group = TRUE, validate.rankings = TRUE))
covar2 = cassava[nga, c("gender", "age", "marital_status", "occupation")]
covar2$gender = factor(covar2$gender)
covar2$marital_status = factor(covar2$marital_status)
covar2$occupation = factor(covar2$occupation)
pld = cbind(G2, covar2)
tree2 = pltree(G2 ~ gender + age + marital_status + occupation, data = pld,
               alpha = 0.05, minsize = 50)
out$v2_tree_coef = unname(coef(tree2))
out$v2_tree_loglik = as.numeric(logLik(tree2))
out$v2_tree_pvalues = unname(partykit::info_node(partykit::node_party(tree2))$test["p.value", ])

# beans with rank_tricot and the local check ---------------------------------
data("beans", package = "PlackettLuce")
Gb = rank_tricot(data = beans, items = c(1:3), input = c(4:5),
                 additional.rank = beans[c(6:8)], group = TRUE)
out$beans_items = colnames(unclass(attr(Gb, "rankings")))
out$beans_rankings_head = unname(unclass(attr(Gb, "rankings"))[1:10, ])
out$beans_index_head = attr(Gb, "index")[1:10]
db = cbind(Gb, beans)
folds = as.integer(as.factor(db$season))
cv = suppressMessages(crossvalidation(Gb ~ maxTN, data = db, k = max(folds),
                                      folds = folds, minsize = 100))
out$cv_beans = df(cv$raw$estimators)
out$cv_beans_coeffs = df(cv$coeffs)

# gnm cross-validation (test-crossvalidation) -------------------------------
d = airquality[stats::complete.cases(airquality), ]
idx = rep(1:3, length.out = nrow(d))
cvg = suppressMessages(crossvalidation(Temp ~ Wind, data = d, k = 3, folds = idx,
                                       family = poisson()))
write.csv(airquality, "tests/fixtures/airquality.csv", row.names = FALSE)
out$cv_gnm = df(cvg$raw$estimators)
out$cv_gnm_coeffs = df(cvg$coeffs)

# Held-out estimators computed independently of gosset, as a check that
# does not take gosset as ground truth: the model fitted on the training
# folds is evaluated on the test fold with glm() and dpois(), and the null
# log-likelihood of trees is that of the test fold. gosset 2.0.1 refitted
# GLMs on the test fold and took the null log-likelihood of trees from the
# training data (AgrDataSci/gosset#48, fixed in #49).
heldout = function(LL, LLNull, df, n) {
  cbind(data.frame(AIC = -2 * LL + 2 * df, deviance = -2 * LL),
        gosset:::.getpseudoR2(LLNull, LL, n))
}
out$cv_gnm_fixed = df(do.call(rbind, lapply(1:3, function(i) {
  train = d[idx != i, ]
  test = d[idx == i, ]
  m = glm(Temp ~ Wind, family = poisson(), data = train)
  m0 = glm(Temp ~ 1, family = poisson(), data = train)
  LL = sum(dpois(test$Temp, predict(m, newdata = test, type = "response"), log = TRUE))
  LL0 = sum(dpois(test$Temp, predict(m0, newdata = test, type = "response"), log = TRUE))
  heldout(LL, LL0, attr(logLik(m), "df"), nrow(test))
})))
out$cv_beans_fixed = df(do.call(rbind, lapply(seq_len(max(folds)), function(i) {
  train = db[folds != i, ]
  test = db[folds == i, ]
  tree = pltree(Gb ~ maxTN, data = train, minsize = 100)
  df_tree = attr(logLik(tree), "df")
  LL = -(AIC(tree, newdata = test) - 2 * df_tree) / 2
  LL0 = suppressWarnings(PlackettLuce(test$Gb, npseudo = 0, maxit = 0))$null.loglik
  heldout(LL, LL0, df_tree, nrow(test))
})))

# small examples ---------------------------------------------------------------
Rlr = as.rankings(matrix(c(1, 2, 3, 2, 1, 3, 1, 3, 2, 3, 1, 2, 2, 3, 1, 1, 2, 3, 3, 2, 1,
                           2, 1, 3), ncol = 3, byrow = TRUE,
                         dimnames = list(NULL, c("A", "B", "C"))))
out$likelihood_ratio = df(likelihood_ratio(Rlr, split = rep(c("g1", "g2"), each = 4)))[, 1:3]
triads = matrix(c(1, 2, 3, 0, 3, 1, 2, 0, 0, 1, 3, 2, 2, 0, 1, 3, 1, 3, 0, 2, 2, 3, 1, 0),
                nrow = 6, byrow = TRUE, dimnames = list(NULL, c("A", "B", "C", "D")))
out$preference_index = df(preference_index(as.rankings(triads)))
Rp = as.rankings(matrix(c(1,2,3,0, 2,1,0,3, 1,0,2,3, 3,1,2,0), 4, byrow = TRUE,
                        dimnames = list(NULL, c("A","B","C","D"))))
out$binomialfreq = df(set_binomialfreq(Rp))
out$binomialfreq_dis = df(set_binomialfreq(Rp, disaggregate = TRUE))
mp = PlackettLuce(Rp)
out$pairwise_probs = unname(pairwise_probs(coef(mp, log = FALSE)))
out$pairwise_names = rownames(pairwise_probs(coef(mp, log = FALSE)))
out$akaike = df(akaike_weights(c(100, 102, 98.5, 110)))
out$pseudoR2_beans = df(pseudoR2(pltree(Gb ~ maxTN, data = db, minsize = 100)))

# btpermute: deviances of the first step ------------------------------------
# Computed with BradleyTerry2::BTm directly, with the item effects indexed
# by the factor levels as gosset does since #49 (gosset 2.0.1 built them
# from unique(contests$Item1) and dropped contests).
suppressPackageStartupMessages(library(BradleyTerry2))
data("kenyachoice", package = "gosset")
co = kenyachoice$contests
names(co) = c("ObsID", "Item1", "Item2", "Win1", "Win2")
pr = kenyachoice$predictors
names(pr) = paste0("Var", seq_len(ncol(pr)))
lv = levels(co$Item1)
items = factor(lv, levels = lv)
dat = list(co, pr)
out$btpermute_dev1 = vapply(seq_len(ncol(pr)), function(i) {
  f = stats::as.formula(paste0("~ .. + Var", i, "[ObsID] * items[..]"))
  deviance(suppressWarnings(BTm(outcome = cbind(Win1, Win2), player1 = Item1,
                                player2 = Item2, formula = f, refcat = lv[1], data = dat)))
}, numeric(1))
m0 = BTm(outcome = cbind(Win1, Win2), player1 = Item1, player2 = Item2, formula = ~ ..,
         refcat = lv[1], data = dat)
out$bt_items_only = list(coef = unname(coef(m0)), deviance = deviance(m0), aic = AIC(m0),
                         null = m0$null.deviance)


# random draws with a seed: R's generator, reproduced in pygosset/_rrng.py --
seeded = list()
Rps = matrix(c(1, 2, 0, 0, 4, 1, 0, 3, 2, 1, 0, 3, 1, 2, 0, 0, 2, 1, 0, 0, 1, 0, 0, 2),
             nrow = 6, byrow = TRUE, dimnames = list(NULL, c("apple", "banana", "orange", "pear")))
P = pseudo_rank(Rps)
seeded$pseudo_rank = list(matrix = unname(unclass(P)[, ]),
                          coef = unname(coef(PlackettLuce(P))))
data("breadwheat", package = "gosset")
xb = rank_tricot(breadwheat, items = paste0("variety_", letters[1:3]),
                 input = c("yield_best", "yield_worst"), validate.rankings = TRUE)
yb = rank_tricot(breadwheat, items = paste0("variety_", letters[1:3]),
                 input = c("overall_best", "overall_worst"), validate.rankings = TRUE)
seeded$kendall_bootstrap = kendallTau_bootstrap(xb, yb, nboot = 25, seed = 77)
set.seed(42)
xk = round(rnorm(60), 6)
yk = round(rnorm(60), 6)
sk = rep(c("Group1", "Group2", "Group3"), length.out = 60)
set.seed(7)
seeded$kendall_permute = list(x = xk, y = yk, split = sk,
                              result = df(kendallTau_permute(xk, yk, sk, n.permutations = 40)))
mod_bw = PlackettLuce(rank_tricot(breadwheat, items = c("variety_a", "variety_b", "variety_c"),
                                  input = c("overall_best", "overall_worst"), group = FALSE))
seeded$resample = df(resample(mod_bw, log = FALSE, seed = 1526))
cv_seed = suppressMessages(crossvalidation(Gb ~ maxTN, data = db, k = 3, seed = 1,
                                           minsize = 100))
seeded$cv_folds = cv_seed$raw$folds
seeded$cv_estimators = df(cv_seed$raw$estimators)
data("kenyachoice", package = "gosset")
bt = suppressMessages(suppressWarnings(btpermute(kenyachoice$contests, kenyachoice$predictors,
                                                 n.iterations = 3, seed = 1)))
seeded$btpermute = list(selected = bt$selected, formula = deparse(bt$formula, width.cutoff = 500),
                        coef = unname(coef(bt$model)))
set.seed(7)
noise = data.frame(n1 = round(runif(nrow(kenyachoice$predictors)), 4),
                   n2 = round(runif(nrow(kenyachoice$predictors)), 4))
bt0 = suppressMessages(suppressWarnings(btpermute(kenyachoice$contests, noise, n.iterations = 5,
                                                  seed = 2)))
seeded$btpermute_noise = list(noise = noise, selected = as.character(bt0$selected),
                              formula = deparse(bt0$formula), coef = unname(coef(bt0$model)))
out$seeded = seeded

# regret of a tree without bootstrap (errored in gosset 2.0.1, fixed in #49)
tree_b = pltree(Gb ~ maxTN, data = db, minsize = 100)
out$regret_nobootstrap = df(regret(tree_b, bootstrap = FALSE))

sha = tryCatch(system2("git", c("-C", gosset_src, "rev-parse", "HEAD"), stdout = TRUE),
               error = function(e) NA_character_)
out$meta = list(gosset = as.character(packageVersion("gosset")), gosset_commit = sha,
                PlackettLuce = as.character(packageVersion("PlackettLuce")),
                R = paste(R.version$major, R.version$minor, sep = "."))

writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
           "tests/fixtures/r_reference.json")
cat("gosset", as.character(packageVersion("gosset")), "\n")
