from models.cnn_model import CustomCNN
from models.rnn_model import build_lstm
from utils.data_loader import load_cifar10
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt


# CNN MODEL

cnn_model = CustomCNN(num_classes=10)
dummy_input = tf.random.normal([1,32,32,3])
_= cnn_model(dummy_input)
#cnn_model.build(input_shape=(None, 32, 32, 3))  
cnn_model.summary()  

# Load CIFAR-10 data
(x_train, y_train), (x_test, y_test) = load_cifar10()

# Compile CNN
cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']

)

# Train CNN
early_stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)

history = cnn_model.fit(
    x_train, y_train,
    validation_split=0.2,
    epochs=20,
    callbacks=[early_stop]
)

# Save full CNN model (better than just weights)
cnn_model.save("cnn_model.keras")

# Plot CNN loss
plt.figure()
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title("CNN Loss")
plt.show()


# LSTM MODEL

data = np.sin(np.arange(0, 100, 0.1)).reshape(-1, 1)

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

sequence_length = 10

dataset = tf.keras.utils.timeseries_dataset_from_array(
    data_scaled[:-1],
    data_scaled[1:],
    sequence_length=sequence_length,
    batch_size=32
)
dataset = dataset.prefetch(tf.data.AUTOTUNE)


# Build and train LSTM
lstm_model = build_lstm()
lstm_model.compile(optimizer='adam', loss='mse', metrics=['mse'])
lstm_model.fit(dataset, epochs=10)


# Save LSTM model
lstm_model.save("lstm_model.keras")

# LSTM PREDICTIONS
predictions = lstm_model.predict(dataset)

# Get real values
real_values = np.concatenate([y.numpy() for x, y in dataset], axis=0)

# Match sizes
predictions = predictions[:len(real_values)]

# Inverse scale
real_values = scaler.inverse_transform(real_values)
predictions = scaler.inverse_transform(predictions)

# Plot predictions
plt.figure()
plt.plot(real_values, label="Real Values")
plt.plot(predictions, label="Predicted Values")
plt.legend()
plt.title("LSTM Prediction vs Real Data")
plt.savefig("lstm_prediction.png")
plt.show()