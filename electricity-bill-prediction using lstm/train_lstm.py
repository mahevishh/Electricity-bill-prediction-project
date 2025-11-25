import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import MeanSquaredError

# -------------------------- LOAD DATA --------------------------
data_path = r"C:\Users\Saloni\Downloads\Data Science\vs code\Electricity_project\24-hours Delhi Power Consumption dataset.csv"
data = pd.read_csv(data_path)

target_column = "load"

values = data[target_column].values.astype(float)

timesteps = 24
X, y = [], []

for i in range(len(values) - timesteps):
    X.append(values[i:i+timesteps])
    y.append(values[i+timesteps])

X = np.array(X).reshape(-1, timesteps, 1)
y = np.array(y)

# -------------------------- MODEL --------------------------
model = Sequential()
model.add(LSTM(64, activation='relu', input_shape=(timesteps, 1)))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam', loss=MeanSquaredError())

# -------------------------- TRAIN --------------------------
early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
model.fit(X, y, epochs=30, batch_size=16, callbacks=[early_stop], verbose=1)

# -------------------------- SAVE --------------------------
save_path = r"C:\Users\Saloni\Downloads\Data Science\vs code\Electricity_project\electricity_lstm_model.h5"
model.save(save_path)
print("Model Saved Successfully!")

# -------------------------- VERIFY LOAD --------------------------
from tensorflow.keras.models import load_model

loaded_model = load_model(save_path, custom_objects={"MeanSquaredError": MeanSquaredError})
print("Model loaded successfully!")
