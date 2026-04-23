import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# STEP 1: Generate turbulence-like signal
t = np.linspace(0, 100, 500)
signal = np.sin(t) + np.random.normal(0, 0.5, len(t))

plt.plot(t, signal)
plt.title("Simulated Turbulence Signal")
plt.show()

# STEP 2: Convert to ML dataset
df = pd.DataFrame({"signal": signal})
df["lag1"] = df["signal"].shift(1)
df = df.dropna()

# STEP 3: Train ML model
X = df[["lag1"]]
y = df["signal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

# STEP 4: Plot results
plt.plot(y_test.values, label="Actual")
plt.plot(pred, label="Predicted")
plt.legend()
plt.title("Turbulence Prediction")
plt.show()