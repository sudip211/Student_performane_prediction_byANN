"""
=========================================================
 STUDENT PERFORMANCE PREDICTOR (Beginner-Friendly ANN)
=========================================================

WHAT THIS PROJECT DOES
-----------------------
We use a simple Artificial Neural Network (ANN) to:

  1) CLASSIFICATION -> Predict if a student will PASS or FAIL
  2) REGRESSION      -> Predict the student's final grade (G3, out of 20)

We use features like study time, past scores, absences, and
whether the student does extra-curricular activities.

We also plot:
  - Training loss over epochs (how the error changes over time)
  - Training/validation accuracy over epochs (classification model)

No deep learning framework needed! We use scikit-learn's
MLPClassifier / MLPRegressor, which ARE neural networks
(Multi-Layer Perceptrons) but much easier for beginners to
install and run than TensorFlow/PyTorch.

HOW TO RUN
----------
1) Install requirements (only needed once):
       pip install pandas scikit-learn matplotlib

2) Put "student-mat.csv" in the same folder as this script.

3) Run:
       python student_performance_predictor.py

4) Look at the printed results in your terminal, and check the
   two PNG images this script creates:
       classification_curves.png
       regression_curves.png
"""

# -----------------------------------------------------------------
# STEP 1: Import the libraries we need
# -----------------------------------------------------------------
import pandas as pd                                  # for loading & handling data
import numpy as np                                    # for numeric operations
import matplotlib.pyplot as plt                        # for plotting graphs
from sklearn.model_selection import train_test_split   # to split data into train/test
from sklearn.preprocessing import StandardScaler        # to scale features (ANNs like small, similar-range numbers)
from sklearn.neural_network import MLPClassifier, MLPRegressor  # our ANN models
from sklearn.metrics import (
    accuracy_score, classification_report,
    mean_squared_error, r2_score
)

# For reproducible results (same output every time we run this)
RANDOM_STATE = 42


# -----------------------------------------------------------------
# STEP 2: Load the dataset
# -----------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv("student-mat.csv")
print(f"Dataset loaded: {df.shape[0]} students, {df.shape[1]} columns\n")


# -----------------------------------------------------------------
# STEP 3: Choose beginner-friendly, easy-to-understand features
# -----------------------------------------------------------------
# We deliberately keep this small and intuitive instead of using
# all 33 columns in the dataset. This makes the project easier to
# follow for someone new to machine learning.
#
#   studytime  -> weekly study time (1=<2hrs ... 4=>10hrs)
#   absences   -> number of school absences (proxy for attendance)
#   failures   -> number of past class failures
#   G1, G2     -> grades from the 1st and 2nd school periods (previous scores)
#   activities -> whether the student takes part in extra-curricular activities (yes/no)
#   freetime   -> free time after school (1=very low ... 5=very high)
#   goout      -> going out with friends (1=very low ... 5=very high)
#
# Target for CLASSIFICATION: pass_fail  (derived from G3)
# Target for REGRESSION:     G3         (final grade, 0-20)

features = ["studytime", "absences", "failures", "G1", "G2",
            "activities", "freetime", "goout"]

data = df[features + ["G3"]].copy()

# Convert "activities" (yes/no) into numbers (1/0) so the ANN can use it
data["activities"] = data["activities"].map({"yes": 1, "no": 0})

# Create the pass/fail label.
# In many grading systems, G3 >= 10 (out of 20) is considered a PASS.
data["pass_fail"] = (data["G3"] >= 10).astype(int)   # 1 = Pass, 0 = Fail

print("Sample of the prepared data:")
print(data.head(), "\n")

pass_count = data["pass_fail"].sum()
fail_count = len(data) - pass_count
print(f"Pass: {pass_count} students | Fail: {fail_count} students\n")


# -----------------------------------------------------------------
# STEP 4: Split data into inputs (X) and outputs (y)
# -----------------------------------------------------------------
X = data[features]

y_class = data["pass_fail"]   # target for classification
y_reg = data["G3"]            # target for regression

# Split into training data (80%) and testing data (20%).
# The model learns from training data, and we check how well it
# learned using data it has NEVER seen (test data).
X_train, X_test, y_class_train, y_class_test = train_test_split(
    X, y_class, test_size=0.2, random_state=RANDOM_STATE, stratify=y_class
)

# We reuse the same X_train/X_test split (same students, same order)
# for the regression target, so results are comparable.
y_reg_train = y_reg.loc[X_train.index]
y_reg_test = y_reg.loc[X_test.index]


# -----------------------------------------------------------------
# STEP 5: Scale the features
# -----------------------------------------------------------------
# Neural networks train better and faster when input numbers are
# on a similar scale (e.g. -2 to 2) rather than wildly different
# ranges (e.g. absences 0-75 vs activities 0-1).
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn scale from training data
X_test_scaled = scaler.transform(X_test)         # apply same scale to test data


# ===================================================================
# PART A: CLASSIFICATION -> Predict Pass / Fail
# ===================================================================
print("=" * 60)
print("PART A: Training ANN to predict PASS / FAIL")
print("=" * 60)

# We build the ANN manually epoch-by-epoch (using partial_fit) so we
# can record accuracy and loss at every epoch and plot them later.
clf = MLPClassifier(
    hidden_layer_sizes=(16, 8),   # 2 hidden layers: 16 neurons, then 8 neurons
    activation="relu",            # common, beginner-friendly activation function
    solver="adam",                 # a reliable, widely-used optimizer
    learning_rate_init=0.01,       # a bit faster learning, so 150 epochs is enough to converge
    max_iter=1,                    # we control epochs manually below
    warm_start=True,               # keep learned weights between calls (don't reset)
    random_state=RANDOM_STATE
)

n_epochs = 150
train_acc_history = []
test_acc_history = []
loss_history = []

classes = np.unique(y_class_train)

for epoch in range(n_epochs):
    clf.partial_fit(X_train_scaled, y_class_train, classes=classes)

    train_acc = accuracy_score(y_class_train, clf.predict(X_train_scaled))
    test_acc = accuracy_score(y_class_test, clf.predict(X_test_scaled))

    train_acc_history.append(train_acc)
    test_acc_history.append(test_acc)
    loss_history.append(clf.loss_)   # training loss reported by the model

print(f"Final Training Accuracy: {train_acc_history[-1]:.2%}")
print(f"Final Test Accuracy:     {test_acc_history[-1]:.2%}\n")

y_pred_class = clf.predict(X_test_scaled)
print("Classification Report (Test Data):")
print(classification_report(y_class_test, y_pred_class, target_names=["Fail", "Pass"]))

# --- Plot: Loss curve + Accuracy curve for classification ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(1, n_epochs + 1), loss_history, color="crimson")
axes[0].set_title("Classification: Training Loss over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, n_epochs + 1), train_acc_history, label="Train Accuracy")
axes[1].plot(range(1, n_epochs + 1), test_acc_history, label="Test Accuracy")
axes[1].set_title("Classification: Accuracy over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("classification_curves.png", dpi=150)
print("Saved plot: classification_curves.png\n")
plt.close()


# ===================================================================
# PART B: REGRESSION -> Predict Final Grade (G3)
# ===================================================================
print("=" * 60)
print("PART B: Training ANN to predict FINAL GRADE (G3)")
print("=" * 60)

reg = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    learning_rate_init=0.01,       # a bit faster learning, so 150 epochs is enough to converge
    max_iter=1,
    warm_start=True,
    random_state=RANDOM_STATE
)

reg_loss_history = []
reg_train_mse_history = []
reg_test_mse_history = []

for epoch in range(n_epochs):
    reg.partial_fit(X_train_scaled, y_reg_train)

    train_pred = reg.predict(X_train_scaled)
    test_pred = reg.predict(X_test_scaled)

    reg_train_mse_history.append(mean_squared_error(y_reg_train, train_pred))
    reg_test_mse_history.append(mean_squared_error(y_reg_test, test_pred))
    reg_loss_history.append(reg.loss_)

final_pred = reg.predict(X_test_scaled)
mse = mean_squared_error(y_reg_test, final_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_reg_test, final_pred)

print(f"Final Test MSE:  {mse:.2f}")
print(f"Final Test RMSE: {rmse:.2f}  (average error, in grade points out of 20)")
print(f"Final Test R^2:  {r2:.2f}  (closer to 1.0 = better)\n")

# --- Plot: Loss curve + MSE curve for regression ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(1, n_epochs + 1), reg_loss_history, color="crimson")
axes[0].set_title("Regression: Training Loss over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, n_epochs + 1), reg_train_mse_history, label="Train MSE")
axes[1].plot(range(1, n_epochs + 1), reg_test_mse_history, label="Test MSE")
axes[1].set_title("Regression: Mean Squared Error over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE (lower is better)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("regression_curves.png", dpi=150)
print("Saved plot: regression_curves.png\n")
plt.close()


# -----------------------------------------------------------------
# STEP 6: Try it on a made-up student (fun, beginner-friendly demo)
# -----------------------------------------------------------------
print("=" * 60)
print("DEMO: Predicting for a new (made-up) student")
print("=" * 60)

new_student = pd.DataFrame([{
    "studytime": 3,      # studies 5-10 hours/week
    "absences": 2,       # only 2 absences (good attendance)
    "failures": 0,       # no past failures
    "G1": 14,             # scored 14/20 in period 1
    "G2": 15,             # scored 15/20 in period 2
    "activities": 1,      # does extra-curricular activities
    "freetime": 3,        # average free time
    "goout": 2             # doesn't go out much
}])

new_student_scaled = scaler.transform(new_student)

predicted_pass = clf.predict(new_student_scaled)[0]
predicted_grade = reg.predict(new_student_scaled)[0]

print(f"Predicted result: {'PASS' if predicted_pass == 1 else 'FAIL'}")
print(f"Predicted final grade (G3): {predicted_grade:.1f} / 20")

print("\nDone! Check classification_curves.png and regression_curves.png")
print("in this folder to see the training graphs.")
