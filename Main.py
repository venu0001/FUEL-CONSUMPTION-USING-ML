import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# -----------------------------
# Global Variables
# -----------------------------
dataset = None
model = None
label_encoder = None

train_x = None
test_x = None
train_y = None
test_y = None

predict_data = None
predictions = None


# -----------------------------
# Main Window
# -----------------------------
root = tk.Tk()
root.title("Average Fuel Consumption in Heavy Vehicles")
root.geometry("1000x650")
root.configure(bg="lightblue")


title = tk.Label(
    root,
    text="A Machine Learning Model for Average Fuel Consumption in Heavy Vehicles",
    font=("Arial", 18, "bold"),
    bg="green",
    fg="white",
)

title.pack(fill="x", pady=10)


text = ScrolledText(root, width=110, height=20, font=("Consolas", 11))
text.pack(pady=20)


# -----------------------------
# Upload Dataset
# -----------------------------
def upload_dataset():

    global dataset

    filename = filedialog.askopenfilename(
        title="Select Fuel Dataset",
        filetypes=[("CSV Files", "*.csv")]
    )

    if filename == "":
        return

    dataset = pd.read_csv(filename)

    text.delete("1.0", tk.END)

    text.insert(tk.END, "Dataset Loaded Successfully\n\n")

    text.insert(tk.END, "File:\n")
    text.insert(tk.END, filename + "\n\n")

    text.insert(tk.END, "Rows : {}\n".format(dataset.shape[0]))
    text.insert(tk.END, "Columns : {}\n\n".format(dataset.shape[1]))

    text.insert(tk.END, "First Five Records\n\n")

    text.insert(tk.END, str(dataset.head()))


# -----------------------------
# Dummy Functions
# (We will complete these later)
# -----------------------------
def generate_model():
    
    global dataset
    global train_x, test_x
    global train_y, test_y
    global label_encoder

    if dataset is None:
        messagebox.showerror("Error", "Please upload dataset first.")
        return

    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    y = to_categorical(y)

    train_x, test_x, train_y, test_y = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    text.delete("1.0", tk.END)

    text.insert(tk.END, "DATASET INFORMATION\n\n")

    text.insert(tk.END, f"Total Records : {len(dataset)}\n")
    text.insert(tk.END, f"Training Records : {len(train_x)}\n")
    text.insert(tk.END, f"Testing Records : {len(test_x)}\n\n")

    text.insert(tk.END, "Dataset successfully divided into Training and Testing data.\n")


def train_ann():
    
    global model

    if train_x is None:
        messagebox.showerror(
            "Error",
            "Please click 'Read Dataset & Generate Model' first."
        )
        return

    model = Sequential()

    model.add(Dense(32, activation="relu", input_shape=(train_x.shape[1],)))
    model.add(Dense(16, activation="relu"))
    model.add(Dense(train_y.shape[1], activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    text.insert(tk.END, "\n\nTraining ANN Model...\n")

    model.fit(
        train_x,
        train_y,
        epochs=50,
        batch_size=2,
        verbose=1
    )

    loss, accuracy = model.evaluate(test_x, test_y, verbose=0)

    text.insert(tk.END, "\nModel Training Completed\n")
    text.insert(tk.END, f"Accuracy : {accuracy*100:.2f}%\n")


def predict():
    
    global model
    global label_encoder
    global predictions
    global predict_data

    if model is None:
        messagebox.showerror("Error", "Please train the ANN model first.")
        return

    filename = filedialog.askopenfilename(
        title="Select Test Data",
        filetypes=[("CSV Files", "*.csv")]
    )

    if filename == "":
        return

    predict_data = pd.read_csv(filename)

    pred = model.predict(predict_data.values)

    pred = np.argmax(pred, axis=1)

    predictions = label_encoder.inverse_transform(pred)

    text.delete("1.0", tk.END)

    text.insert(tk.END, "Fuel Consumption Prediction\n\n")

    for i in range(len(predictions)):
        text.insert(
            tk.END,
            f"Vehicle {i+1} ---> Fuel Consumption = {predictions[i]}\n"
        )


def graph():
    
    global predictions

    if predictions is None:
        messagebox.showerror(
            "Error",
            "Please predict fuel consumption first."
        )
        return

    vehicle = list(range(1, len(predictions)+1))

    plt.figure(figsize=(8,5))

    plt.plot(
        vehicle,
        predictions,
        marker="o",
        linewidth=2
    )

    plt.title("Fuel Consumption Prediction")

    plt.xlabel("Vehicle ID")

    plt.ylabel("Fuel Consumption")

    plt.grid(True)

    plt.show()


# -----------------------------
# Buttons
# -----------------------------
frame = tk.Frame(root, bg="lightblue")
frame.pack()

btn1 = tk.Button(
    frame,
    text="Upload Heavy Vehicles Fuel Dataset",
    width=35,
    command=upload_dataset,
)

btn2 = tk.Button(
    frame,
    text="Read Dataset & Generate Model",
    width=35,
    command=generate_model,
)

btn3 = tk.Button(
    frame,
    text="Run ANN Algorithm",
    width=35,
    command=train_ann,
)

btn4 = tk.Button(
    frame,
    text="Predict Average Fuel Consumption",
    width=35,
    command=predict,
)

btn5 = tk.Button(
    frame,
    text="Fuel Consumption Graph",
    width=35,
    command=graph,
)

btn1.grid(row=0, column=0, padx=10, pady=10)
btn2.grid(row=0, column=1, padx=10, pady=10)

btn3.grid(row=1, column=0, padx=10, pady=10)
btn4.grid(row=1, column=1, padx=10, pady=10)

btn5.grid(row=2, column=0, columnspan=2, pady=10)


root.mainloop()