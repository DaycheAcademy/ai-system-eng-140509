# What changed from the original course

The original notebooks and scripts are retained in place. DSLearnV2 is a newly authored sequence with lesson-local utilities, copied teaching data, explicit assumptions, and an executable learning path. Each numbered folder includes its notebook, script, helper package, requirements, data, and assets. The source inventory records original imports, file reads, and code sizes; the source map makes the relationship auditable.

## Current APIs and coding patterns

| Older pattern in teaching material | Course pattern | Reason |
|---|---|---|
| Global `np.random.seed` and mixed random calls | Local `np.random.default_rng(SEED)` | Explicit generator ownership and reproducible resampling |
| `np.int`, `np.float`, `np.bool` aliases | Python types or explicit `np.int64`, `np.float64`, `bool` | Removed/deprecated scalar aliases |
| Row loops for arithmetic | Broadcasting, vectorized arithmetic, named pandas operations | Clear shape semantics and less overhead |
| `DataFrame.append` | `pd.concat` when concatenation is needed | Removed pandas API; avoid repeated copying |
| Chained assignment and slice `inplace=True` | Single `.loc` assignment or `.assign` | Compatible with pandas Copy-on-Write |
| Implicit date guessing and old frequency aliases | Explicit date formats, `MS`, and deliberate regularization | Predictable parsing and modern frequency conventions |
| Filling all numeric zeros | Documented sentinel columns only | Zero can be a valid observation |
| Incorrect legacy text encoding for a UTF-8 BOM file | `encoding="utf-8-sig"` for the supplied retail data | Preserves the `InvoiceNo` column name |
| `OneHotEncoder(sparse=False)` | `sparse_output=False`, `handle_unknown="ignore"` | Current encoder interface |
| `mean_squared_error(..., squared=False)` | `root_mean_squared_error(...)` | Dedicated current regression metric |
| AdaBoost `base_estimator=` / `algorithm=` | `estimator=` and current defaults | Removed/deprecated ensemble parameters |
| t-SNE `n_iter=` | `max_iter=` | Current manifold API |
| Hidden preprocessing before CV | Full `Pipeline` / `ColumnTransformer` inside CV | Isolates fitted statistics in each training fold |
| SMOTE or duplicates created before splitting | Training-only sampler in imbalanced-learn pipeline | Prevents synthetic/duplicate leakage |
| Stacking on in-sample predictions | `StackingClassifier(cv=...)` with per-estimator pipelines | Correct out-of-fold meta-training |
| Implicit ICA whitening | `whiten="unit-variance"` | Explicit modern convention |
| TensorFlow-only Keras 2 imports | Standalone Keras 3 with PyTorch backend | Current portable API without requiring TensorFlow |
| Keras directory save / legacy `.h5` model habit | Native `.keras` save/load | Keras 3 serialization convention |
| Softmax before PyTorch cross entropy | Raw logits to `CrossEntropyLoss` | Correct and numerically stable objective |
| `.data`, obsolete Variable/volatile patterns | `.detach()`, `no_grad()`, `inference_mode()` | Explicit autograd semantics |
| Entire Python object as a PyTorch checkpoint | `state_dict`, `weights_only=True` | Clear architecture/weights separation |
| Gym four-return `step` | Gymnasium five-return `step` and two-return `reset` | Explicit termination and truncation |
| Retired Taxi-v3 environment | Current Taxi-v4 | Compatible with the tested Gymnasium release |

The optional CatBoost example uses its native fit/predict API after an explicit training-only ColumnTransformer. This avoids incompatibility between CatBoost 1.2.8's sklearn wrapper tags and scikit-learn 1.9.1, without monkey-patching estimator internals or downgrading scikit-learn.

## Statistical and evaluation corrections

1. State the observational unit. Repeated weekly campaign sales are aggregated to outlet-level observations before the comparison.
2. Use Welch tests for independent groups and paired tests for before/after observations; report effects and intervals.
3. Do not treat a p value as the probability a hypothesis is true or a normality test as proof of normality.
4. Do not use a naive KS reference p value after fitting normal parameters on the tested observations.
5. Account for multiple comparisons, sparse contingency cells, and experimental assignment mismatches.
6. Split before estimating medians, scales, vocabularies, selected features, or resampling rules.
7. Remove identifiers and features unavailable at prediction time, such as bank call duration.
8. Select thresholds and hyperparameters on validation data. Label exploratory reuse of test data explicitly.
9. Keep forecasting chronological and distinguish fixed-origin recursive forecasts from rolling one-step evaluation.
10. Compare deep models and boosting with simple baselines. A brief CPU teaching run is not an optimized benchmark.
11. Keep noise/anomaly assignments separate from claims that records are incorrect or fraudulent.
12. Include schema, preprocessing, class meanings, environment information, and limitations alongside saved models.

## Official references

- [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html)
- [pandas Copy-on-Write](https://pandas.pydata.org/docs/user_guide/copy_on_write.html)
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
- [Root mean squared error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html)
- [TSNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [Keras 3 migration](https://keras.io/guides/migrating_to_keras_3/)
- [PyTorch beginner workflow](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [Gymnasium migration](https://gymnasium.farama.org/introduction/migration_guide/)
