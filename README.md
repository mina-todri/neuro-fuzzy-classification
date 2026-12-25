# Neuro-fuzzy classification

An academic team project comparing a NumPy neural network with a hybrid variant that adds a feature derived from fuzzy rules. The extra input summarizes the interaction between glucose, BMI and age through nine rules.

The preprocessing learns median imputation and scaling from the training data. The team selected hyperparameters using validation F1 and compared both variants on a held-out test set and through five-fold cross-validation. Both variants made the same hard predictions on the course holdout, with F1 around 0.63. Their results varied across folds. This is a classroom classification experiment.

## Run locally

```sh
python -m pip install -r requirements.txt
python make_demo.py
python train.py
python predict.py
```

The public demo generator writes a synthetic `diabetes.csv` in the required format. The labels come from a simulated rule with noise and cannot support medical conclusions. The course dataset and the original fitted weights were omitted. To repeat the experiment with an authorized dataset, supply a compatible `diabetes.csv` next to the scripts. Run `python tune.py` to repeat the validation search.

