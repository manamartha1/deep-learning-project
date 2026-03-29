import tensorflow as tf
from models.cnn_model import  CustomCNN
from utils.data_loader import load_cifar10
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


(x_train, y_train), (x_test, y_test) = load_cifar10()

# Load the full model directly
model = tf.keras.models.load_model("cnn_model.keras")  # <--- full model load

# Compile if you want to evaluate (optional if you just call evaluate)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']

)
# Evaluate on test set
loss, acc = model.evaluate(x_test, y_test)
print("CNN Accuracy:", acc)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

loss, acc = model.evaluate(x_test, y_test)
print("CNN Accuracy:", acc)

# Confusion Matrix
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

cm = confusion_matrix(y_test, y_pred_classes)
#print("Confusion Matrix:\n", cm)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")
plt.show()