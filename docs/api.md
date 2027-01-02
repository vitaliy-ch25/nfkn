# API reference

## Estimators

```{eval-rst}
.. autoclass:: nfkn.NFKNRegressor
   :members: fit, predict

.. autoclass:: nfkn.NFKNClassifier
   :members: fit, predict, predict_proba, decision_function
```

## Training

```{eval-rst}
.. autofunction:: nfkn.train

.. autoclass:: nfkn.History
```

## Networks and layers

```{eval-rst}
.. autoclass:: nfkn.NFKN
   :members: linear_output, n_rules

.. autoclass:: nfkn.NFNLayer
   :members: design, active, is_unknown, set_ranges, set_centers, synapse, input_slice, n_functions, n_weights
```

## Membership functions

```{eval-rst}
.. automodule:: nfkn.basis
   :members: bspline_basis, category_basis, active_mfs, uniform_centers
```

## Initialization

```{eval-rst}
.. automodule:: nfkn.initialization
   :members: initialize
```

## Least squares

```{eval-rst}
.. automodule:: nfkn.solvers
   :members: solve_gram, solve_pinv, fit_linear_layer
```
