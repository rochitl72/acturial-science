# Motor claim pricing

An insurer has to charge each driver before knowing who will claim. The expected yearly cost of a policy is

> claim frequency × average claim size

This project models the two parts separately on 677,991 French motor policies with 26,444 claim records (freMTPL2), then asks whether machine learning improves the frequency part.

## Method

1. **Clean.** Exposure (the fraction of a year insured) is capped at 1 for 1,224 policies. Claim counts are capped at 4 for 8 policies that look like recording errors.
2. **Split.** 20% of policies are held out. 257,910 rows share all their rating factors with another row and may be the same customer, so matching rows always stay on the same side of the split.
3. **Frequency GLM.** A Poisson regression with a log link. `log(exposure)` enters as an offset, so half a year of cover means half the expected claims.
4. **Boosted trees.** Gradient boosting with a Poisson loss. Settings are chosen by three-fold cross-validation inside the training data.
5. **Severity GLM.** A gamma regression for average claim size. Single claims are capped at €100,000 and the cost above the cap is spread over all policies as a loading of 13.3%.

## Results on held-out policies

| Frequency model | Poisson deviance (lower is better) | Deviance explained | Average error across ten risk groups |
|---|---|---|---|
| Same rate for everyone | 0.2553 | 0 | |
| Poisson GLM | 0.2431 | 4.8% | 8.3% |
| Boosted trees | 0.2381 | 6.7% | 5.6% |

The trees cut the GLM's deviance by 2.1% (95% bootstrap interval 1.7% to 2.4%). Low percentages are normal here: most policies have no claim, and whether one driver crashes this year is mostly chance.

![Calibration and age effect](results/pricing.png)

**Severity is much harder to predict.** The gamma GLM explains only 0.7% of deviance. The largest 1% of claims make up 38% of the total cost.

**Large claims dominate the total.** With claims capped, predicted cost is 100.2% of actual cost on the test set. Without the cap it is 73.7%, because a few very large claims fell in the test set. One 20% sample cannot check the loading for large claims.

## Limits

- Claim counts vary more than a Poisson model allows (Pearson dispersion 1.72). The GLM's intervals are widened to reflect this.
- The GLM gives drivers aged 26-30 a frequency 41% below those aged 40-49. That does not make young drivers safer. The model also contains the bonus-malus score, which already carries much of the effect of a short or poor driving record.
- The GLM has no interactions, so part of the trees' advantage could probably be recovered by adding some.
- The GLM's effects can be read from [one table](results/glm_relativities.csv). The trees need extra tools to explain a price to a customer or regulator, which has to be weighed against a 2.1% gain.
- Matching rows made little difference: with a plain random split the trees' advantage was 2.2%.

## Questions to be ready for

- **Why an offset and not a normal variable?** Expected claims should be proportional to time insured, so its coefficient is fixed at 1.
- **Why not use accuracy?** Predicting "no claim" for everyone would be about 96% accurate and useless for pricing.
- **What is deviance?** A measure of how far predictions are from the data under the chosen distribution. It plays the part that squared error plays in ordinary regression.
- **Why gamma for claim size?** Amounts are positive and skewed, and their spread grows with their mean.
- **What does calibration by risk group show?** Whether drivers predicted to have, say, 10 claims per 100 years really have about 10.
