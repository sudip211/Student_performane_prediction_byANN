# Student Performance Predictor (Beginner ANN Project)

Predicts whether a student will **pass/fail** and their **final grade (G3)**
using a simple Artificial Neural Network (ANN), based on the
[Math Students dataset](https://www.kaggle.com/datasets/janiobachmann/math-students).

## What's inside
- `student_performance_predictor.py` – the full project, heavily commented, step-by-step
- `student-mat.csv` – the dataset
- `classification_curves.png` – loss & accuracy over training epochs (pass/fail model)
- `regression_curves.png` – loss & MSE over training epochs (final grade model)

## How it works (in plain English)
1. **Load the data** – 395 students, each with features like study time, absences,
   past grades, and whether they do extra-curricular activities.
2. **Pick simple features** – `studytime`, `absences`, `failures`, `G1`, `G2`,
   `activities`, `freetime`, `goout`. Kept small on purpose so it's easy to follow.
3. **Make a pass/fail label** – a student "passes" if their final grade `G3 >= 10` (out of 20).
4. **Split into train/test sets** – 80% to train the ANN, 20% to test it on data it's never seen.
5. **Scale the numbers** – neural networks train better when inputs are on a similar scale.
6. **Train two small ANNs** (2 hidden layers: 16 neurons, then 8 neurons):
   - `MLPClassifier` → predicts Pass / Fail
   - `MLPRegressor` → predicts the final grade (0–20)
7. **Track and plot progress every epoch** – both models are trained one epoch at a time
   so we can record and plot how loss/accuracy/error change as training progresses.
8. **Evaluate** – accuracy + classification report for pass/fail, MSE/RMSE/R² for final grade.
9. **Try it on a made-up student** – see a live example prediction at the end.

## Why scikit-learn instead of TensorFlow/PyTorch?
`MLPClassifier`/`MLPRegressor` **are real neural networks** (Multi-Layer Perceptrons).
They're much lighter to install (`pip install scikit-learn`) and have a simpler API,
which makes them a great starting point before moving to TensorFlow/Keras or PyTorch.

## How to run it
```bash
pip install pandas scikit-learn matplotlib
python student_performance_predictor.py
```

## Results you should see (approximately)
| Model | Metric | Score |
|---|---|---|
| Classification (Pass/Fail) | Test Accuracy | ~83–85% |
| Regression (Final Grade) | Test R² | ~0.85 |
| Regression (Final Grade) | Test RMSE | ~1.7–2.0 grade points |

You'll notice in `classification_curves.png` that training accuracy climbs higher
than test accuracy — that's a classic sign of **overfitting** (the model
memorizing the training data a bit too well). This is a great next thing to
explore: try reducing `hidden_layer_sizes`, adding more data, or using fewer epochs.

## Ideas to extend this project
- Add more features (e.g. `Medu`, `Fedu`, `internet`, `romantic`, `health`)
- Try predicting G3 using only G1 and G2 (see how much past grades alone tell you)
- Compare the ANN to a simpler model like Logistic Regression or Decision Tree
- Add early stopping to prevent overfitting
- Try `hidden_layer_sizes=(32, 16, 8)` for a deeper network
