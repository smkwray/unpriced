# Unpriced

**[Browse the interactive results site](https://smkwray.github.io/unpriced/)**

Unpriced estimates what unpaid U.S. household work would cost at market prices, using free public federal data. The main module is childcare: it values unpaid childcare with two accounting benchmarks and computes a counterfactual marketization price, the price the paid childcare market would clear at if a share of unpaid care moved into it. A home-maintenance module is in preview. All results are demonstration-grade: the demand side is weakly identified and predicts held-out states and years worse than a simple mean.

## Headline results

Checked-in childcare run (observed-core sample, 21 states, scenario years 2014–2022):

| Measure | Value |
|---|---|
| Gross market price | $8,224 per child per year |
| Direct-care-equivalent price | $6,551 per child per year |
| Implied direct-care wage | $9.73 per hour |
| Marketization price, alpha = 0.50 | $8,428 per child per year |
| Marketization price, alpha = 1.00 | $8,618 per child per year |
| Demand elasticity | −0.143 (at mean) |
| Supply elasticity | 4.035 (weighted median) |
| Leave-one-out R², by state / by year | −0.085 / −1.621 |

Demand is very inelastic and supply is elastic, so moving unpaid care into the market raises paid quantity much more than price. The site has the 2022 national values of both benchmarks, scenario intervals and every sensitivity analysis.

## What it estimates

Three childcare quantities are kept separate:

- Active-care bridge benchmark: active childcare time from the American Time Use Survey (ATUS), scaled to the under-5 population and valued at an annual replacement price.
- Annual-hours childcare account: active household, active nonhousehold and supervisory childcare hours, valued at an hourly replacement price.
- Marketization price: the price that clears when a share `alpha` (0 to 1) of unpaid active-care hours enters the paid market.

The two benchmarks are accounting values at current prices. The marketization price is a counterfactual and is not comparable with them.

## Method

The baseline price is the state-year median of county prices from the National Database of Childcare Prices (NDCP). Demand elasticity is estimated by two-stage least squares at the state-year level, using wages available outside childcare as the instrument and parent employment rate and single-parent share as controls. Supply elasticity is the employment-weighted median of county-level slopes of log provider density on log price, a reduced-form gradient rather than a structural supply curve. For each `alpha`, the solver passes constant-elasticity demand and supply curves through the observed baseline and finds the clearing price by bisection; bootstrap draws of the elasticities give 10th–90th percentile intervals. The direct-care-equivalent price splits the gross price into a labor component (wage × fringe multiplier × annual hours ÷ children per worker) and a residual, using the staffing and compensation benchmarks in [`configs/assumptions.yaml`](configs/assumptions.yaml).

The repository also contains sensitivity layers that do not feed the headline numbers:

- Dual-shift scenarios in which marketization also expands supply or raises provider costs (`simulate-childcare-dual-shift`).
- A piecewise supply curve with different slopes below and above the baseline price.
- Licensing-shock instrumental-variable (IV) designs for supply: a four-state pilot (first-stage F = 83.3) and a full panel too weak to use (F = 1.24).
- An evidence-quality layer that grades Child Care and Development Fund (CCDF) administrative data (107 of 163 state-year rows are usable for headline decomposition claims), harmonizes state licensing rules, and splits care into public, subsidized-private and unsubsidized-private segments.

## Data sources

| Source | Provides | Geography | Years |
|---|---|---|---|
| NDCP (Department of Labor) | Childcare prices | About 1,200 counties | 2008–2022 |
| ATUS | Unpaid childcare hours | State | 2003–2024 |
| American Community Survey (ACS) | Demographics and household structure | County and state | 2009–2023 |
| Quarterly Census of Employment and Wages (QCEW) | Childcare wages and employment | County and state | 2014–2024 |
| Occupational Employment and Wage Statistics (OEWS) | Childcare-worker and outside-option wages | State | 2024 |
| CDC WONDER | Births (diagnostics and a rejected demand instrument) | State | Varies |
| Administration for Children and Families (ACF) CCDF reports, state licensing rules | Subsidy administration, licensing panel | State and county | 2017–2022 |
| Survey of Income and Program Participation (SIPP), Consumer Expenditure Survey | Validation benchmarks | National | 2020–2024 |

Smaller federal series (Head Start capacity, school enrollment, business counts, local unemployment) fill controls and fallbacks; the core pipeline downloads everything it needs. Setting `CENSUS_API_KEY` in the environment is optional. The extended release build can also use CCDF policy workbooks and Child Care Licensing Study archives from the Inter-university Consortium for Political and Social Research (ICPSR studies 37700 and 38539), which you download by hand; the release step writes a report listing the files and where to put them.

## Reproduce

The package refuses to import if the repository contains `.venv`, `__pycache__`, `.pytest_cache` or similar cache directories, so create the environment outside the repository and turn off bytecode files. Python 3.11 or newer is required.

```bash
python3 -m venv ../unpriced-venv
source ../unpriced-venv/bin/activate
pip install -e '.[dev]'
export PYTHONDONTWRITEBYTECODE=1

python -m pytest -q
python -m unpriced.cli build-childcare --real
python -m unpriced.cli fit-childcare --real
python -m unpriced.cli simulate-childcare --real
python -m unpriced.cli simulate-childcare-dual-shift --real
python -m unpriced.cli report --real
```

Without `--real`, every command runs on a small synthetic sample built into the package. The evidence-quality, licensing and release layers have their own commands; `python -m unpriced.cli --help` lists them.

## Outputs and layout

```
configs/          sector, assumption and extension settings
src/unpriced/     package code and CLI
tests/            unit and smoke tests
data/             downloaded, normalized and joined data (not committed)
outputs/reports/  JSON and Markdown reports, e.g. childcare_satellite_account.json (not committed)
outputs/tables/   CSV tables (not committed)
outputs/figures/  SVG figures (committed)
docs/             source of the results site
```

## Home maintenance (preview)

A second module estimates the cost of outsourcing home-maintenance work, using American Housing Survey (AHS) data, NOAA storm-event exposure and the same ATUS framework. It builds a panel of outsourced maintenance prices by core-based statistical area (CBSA) and survey wave and fits a do-it-yourself versus outsourcing switching model (`build-home`, `fit-home`; settings in `configs/home_maintenance.yaml`). It is not part of the headline results.

## Limitations

- Identification is weak. The demand instrument is not a strong quasi-experiment, leave-one-out R² is negative, and the headline supply elasticity has no instrument.
- The benchmarks are partial-equilibrium accounting values, and the marketization prices are not forecasts of a policy change.
- The solver assumes constant elasticities and lets households and providers respond only through price: no quality change, informal-care substitution, parental labor-supply response or policy feedback.
- Prices are observed by county but the model is estimated by state, which loses variation.
- The direct-care split rests on staffing and compensation benchmarks, not cost accounting. The annual-hours account adds supervisory care without adjusting for overlap with active care.
- NDCP prices end in 2022 and the project does not extrapolate. Observed prices cover only part of the national under-5 population, and the headline sample has 21 states.

## License

MIT. See [LICENSE](LICENSE).
