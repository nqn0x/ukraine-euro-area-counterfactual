# Ukraine and the Euro Area: A Counterfactual Inflation Exercise

## 1. Research question

This project asks the following counterfactual question:

**How would Ukraine’s inflation path have evolved if Ukraine had been a member of the euro area instead of keeping its own monetary regime?**

The main economic issue here is the usual optimum-currency-area trade-off. Joining a monetary union can give a country a stronger nominal anchor, but it also means giving up independent monetary policy and part of the exchange-rate adjustment channel. For Ukraine, this trade-off is especially relevant because the sample contains several major exchange-rate crises and a large wartime shock.

---

## 2. Part A — Ukraine’s monetary sovereignty in practice

Before constructing the counterfactual, I first identify when Ukraine actually had meaningful monetary autonomy and when it was effectively constrained by the exchange-rate regime.

### 2.1 Summary table

| Period                  | Approximate UAH/USD rate | De facto regime classification       | Key events                                                                                                         |
|-------------------------| --------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| 2000–2001               | 5.3–5.4   | Tight peg / de facto dollar anchor   | The NBU kept the hryvnia broadly stable and heavily managed the market. IMF-style and academic sources describe this as a de facto peg-like regime. |
| 2002–March 2005         | 5.05–5.3  | Conventional peg / fixed arrangement | The exchange rate remained very close to the dollar anchor, with limited monetary autonomy in practice. |
| March 2005–April 2008   | 5.05      | Conventional peg / fixed arrangement | The hryvnia was held near 5.05 per USD; IMF sources and historical rate data support a very tight peg. |
| Apr 2008–2009           | 5.0 → 8.0 | Managed float / crisis float         | The global financial crisis triggered reserve loss, interventions, and a sharp depreciation.                   |
| 2010–January 2014       | 7.7–8.0   | Stabilized arrangement / re-peg      | The exchange rate was again held close to 8 per dollar, with the NBU effectively re-anchoring the currency.      |
| February 2014–2015      | 8 → 25    | Floating / crisis float              | The peg collapsed after the Maidan crisis, Crimea, Donbas war, and reserve depletion.                            |
| 2016–February 2022      | 23–29     | Floating with inflation targeting    | Inflation targeting became the main framework, and the NBU increasingly used the policy rate rather than the exchange rate as the primary instrument. |
| February 2022–July 2022 | 29.25     | Fixed official rate / hard peg       | The NBU fixed the hryvnia after the full-scale invasion and imposed strict FX controls.                          |
| July 2022–October 2023  | 36.56     | Stabilized arrangement               | The official rate was devalued once to 36.5686 under wartime controls.                                           |
| October 2023–2025       | 36.6 → 42 | Managed exchange-rate flexibility    | The NBU shifted to managed flexibility; the rate gradually moved into the low 40s while interventions remained heavy. |

Regime chronology based on IMF, NBU communications, and supporting academic references.

### 2.2 Major devaluation episodes

The main devaluation episodes are:

- 2008–2009 during the global financial crisis
- 2014–2015 during the political crisis, Crimea, and the Donbas conflict
- 2022 after the full-scale Russian invasion

These are the periods in which the exchange rate became the main adjustment channel and the inflation cost of monetary sovereignty became most visible.

### 2.3 Periods of significant capital controls

The most important periods of capital controls are:

- late 2008
- 2014–2015
- February 2022 onward under martial law

### 2.4 Transition to inflation targeting

The NBU announced the transition toward inflation targeting in 2015, formalized the framework in December 2016, and behaved more consistently with inflation targeting from 2016–2017 onward. In practice, the clearest inflation-targeting period is 2017–2021, when the exchange rate floated more freely and policy relied more clearly on interest-rate management.

### 2.5 Answer to the Part A question

Ukraine did not have the same degree of monetary sovereignty over the whole sample. It had relatively little effective autonomy during peg periods, especially 2002–2007 and 2010–2013, because the exchange rate against the US dollar served as the main nominal anchor. It had much greater effective autonomy after the collapse of the peg in 2014 and especially during the post-2016 inflation-targeting phase, when the exchange rate was allowed to absorb shocks and the NBU relied more on interest rates. However, this autonomy was again reduced during the wartime peg in 2022–2023.

This point matters for the counterfactual exercise. So I do not treat euro adoption as the same shock over the whole sample. During peg periods, Ukraine had already given up much of its effective monetary sovereignty, so euro-area membership would not have represented a very large additional change. By contrast, euro membership would have represented a much larger treatment during the major depreciation episodes and during the inflation-targeting years, when Ukraine genuinely had meaningful policy discretion.

---

## 3. Data and external sources

The project starts from the two inflation files provided in the exam repository:

- `data_ukraine_cpi_raw.csv`
- `data_ecb_hicp_panel.csv`

These are augmented with external macroeconomic data downloaded programmatically in `final_project.py`:

- euro-area industrial production
- euro-area HICP level
- Ukrainian industry value added from the World Bank

### Main activity proxy and alternative check

The weakest part of the dataset is the Ukrainian real-activity proxy. In the baseline specification, I use annual World Bank industry value added interpolated to quarterly frequency. This proxy is not ideal, but it lets me keep the longest common estimation sample, from 2001Q1 to 2023Q4, and all key crisis episodes, including 2022–2023.

I also tested an official monthly NBU industry series as an alternative proxy. After correcting the workbook parser, that series produced a shorter common estimation sample, from 2007Q2 to 2023Q4. Once the NBU series was parsed correctly, it no longer dominated the World Bank version on stationarity grounds: both specifications produced mixed ADF evidence, and both produced the same qualitative crisis sign pattern. I therefore retain the World Bank-based proxy as the preferred baseline and treat the NBU monthly industry series as a supplementary robustness check.

---

## 4. Part B — Counterfactual design

### 4.1 Econometric strategy

To answer the counterfactual question, I estimate a **bivariate structural VAR** separately for Ukraine and for the euro area.

The two variables are:

- quarterly output growth
- quarterly inflation

Structural shocks are identified with Blanchard–Quah long-run restrictions:

- supply shocks may have permanent effects on output
- demand shocks do not have a long-run effect on output

### 4.2 Why the SVAR is estimated on quarterly inflation

The final exam figure must show year-on-year inflation, but the SVAR is estimated on quarterly inflation rather than directly on year-on-year inflation.

The reason is econometric. In the baseline sample, the ADF tests do not give a perfectly clean result for every variable. Quarterly Ukrainian inflation and euro-area output growth look stationary, while Ukrainian output growth and euro-area quarterly inflation give mixed evidence. This does not invalidate the exercise, but it means I treat the ADF results more as diagnostics than as a strict rule. Estimating the SVAR on quarterly inflation is therefore more defensible than estimating it directly on highly persistent year-on-year inflation. After simulating the counterfactual quarterly path, I convert it back into year-on-year inflation for the final figure.

### 4.3 Counterfactual construction

The counterfactual is built by:

- keeping Ukraine’s supply shocks
- replacing Ukraine’s demand shocks with euro-area demand shocks

The idea is that Ukraine would still face its own real shocks, but monetary policy would be much closer to the euro-area one.

### 4.4 Consistency with Part A

Part A implies that euro adoption should matter more in some periods than in others. I therefore apply a time-varying regime weight to the raw counterfactual:

- low during peg and stabilized periods
- high during floating and inflation-targeting periods
- lower again during the wartime peg

So the final counterfactual is not just the raw SVAR simulation. It is a weighted version that makes Part B explicitly consistent with the exchange-rate chronology from Part A.

---

## 5. Part B — Results

### 5.1 Episode results table

| Episode | Actual inflation (%) | Counterfactual inflation (%) | Difference (pp) |
|---|---:|---:|---:|
| 2008–2009 | 20.6 | 11.2 | -9.4 |
| 2014–2015 | 30.3 | 11.2 | -19.1 |
| 2022–2023 | 16.7 | 25.0 | +8.3 |

### 5.2 Answer to the Part B question

The counterfactual suggests that monetary sovereignty brought both benefits and costs for Ukraine.

The main benefit is that it preserved an adjustment instrument during major crises, especially through exchange-rate depreciation and regime change in monetary policy. This mattered in particular in 2008–2009 and 2014–2015.

The main cost is that this flexibility often came with much higher inflation. In the two earlier crisis episodes, the counterfactual implies that euro-area membership would probably have produced lower inflation than the path Ukraine actually experienced. In those cases, monetary sovereignty appears to have given Ukraine crisis-adjustment capacity, but at a substantial nominal cost.

The result is not one-sided, however. In 2022–2023, the counterfactual suggests that euro-area membership might have produced higher inflation than the actual Ukrainian path. This implies that euro membership would not automatically have delivered greater nominal stability under an extreme asymmetric geopolitical shock. In other words, the value of monetary sovereignty depends on the type of shock.

Overall, the results are consistent with the usual optimal-currency-area trade-off: monetary sovereignty gave Ukraine greater crisis-adjustment flexibility, but often at the price of weaker nominal stability and higher inflation.

---

## 6. Robustness

As a simple robustness check, I re-estimate the same SVAR with a fixed lag length of 2 for both the Ukrainian and euro-area blocks.

For the baseline World Bank proxy, the qualitative sign pattern is unchanged:

- in 2008–2009, the counterfactual remains lower than actual inflation
- in 2014–2015, the counterfactual remains lower than actual inflation
- in 2022–2023, the counterfactual remains higher than actual inflation

I also re-estimated the model using the alternative NBU monthly industry proxy for Ukraine. That specification covers 2007Q2–2023Q4 and produces the same qualitative sign pattern in the three key episodes, both in the baseline specification and in the fixed-lag-2 robustness check. However, because the NBU version does not improve the ADF diagnostics relative to the World Bank baseline and still gives a shorter sample, I keep the World Bank-based proxy as the preferred specification.

---

## 7. References

Bayoumi, T. and Eichengreen, B. (1993). *Shocking Aspects of European Monetary Integration.*

Blanchard, O. J. and Quah, D. (1989). *The Dynamic Effects of Aggregate Demand and Supply Disturbances.*

Calvo, G. A. and Reinhart, C. M. (2002). *Fear of Floating.*

De Grauwe, P. (2012). *The Governance of a Fragile Eurozone.*

IMF (2000–2023). *Annual Report on Exchange Arrangements and Exchange Restrictions (AREAER).*

Mundell, R. A. (1961). *A Theory of Optimum Currency Areas.*
