import tkinter as tk
import numpy as np
import torch
from MLP import MLP_Network

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = MLP_Network().to(device)
model.load_state_dict(torch.load("mlp_params.pth", map_location=device))
model.eval()

size = 28
cell = 15

img = np.zeros((size, size), dtype=np.uint8)
current_shade = 255

root = tk.Tk()
root.title("Drawing Digit Recognizer")

canvas = tk.Canvas(root, width=size * cell, height=size * cell, bg="black")
canvas.pack()

rects = [
    [
        canvas.create_rectangle(
            x * cell,
            y * cell,
            (x + 1) * cell,
            (y + 1) * cell,
            fill="#000000",
            outline="",
        )
        for x in range(size)
    ]
    for y in range(size)
]

brush_frame = tk.Frame(root)
brush_frame.pack(fill="x", pady=4)


def set_white():
    global current_shade
    current_shade = 255
    brush_status.config(text="Brush: White")


def set_black():
    global current_shade
    current_shade = 0
    brush_status.config(text="Brush: Black")


tk.Button(brush_frame, text="White", command=set_white).pack(side="left", expand=True, fill="x")
tk.Button(brush_frame, text="Black", command=set_black).pack(side="left", expand=True, fill="x")

brush_status = tk.Label(root, text="Brush: White", font=("Arial", 11))
brush_status.pack()


def paint(event):
    x, y = event.x // cell, event.y // cell
    v = current_shade
    for dx in (0, 1):
        for dy in (0, 1):
            px, py = x + dx, y + dy
            if 0 <= px < size and 0 <= py < size:
                img[py, px] = v
                canvas.itemconfig(rects[py][px], fill=f"#{v:02x}{v:02x}{v:02x}")


def predict_digit():
    tensor_img = torch.from_numpy(img.astype(np.float32) / 255.0).to(device)
    pred_class = int(model.predict(tensor_img).item())
    output.config(text=f"Prediction: {pred_class}")


def clear():
    img[:] = 0
    for row in rects:
        for r in row:
            canvas.itemconfig(r, fill="#000000")
    output.config(text="Prediction: ")


canvas.bind("<Button-1>", paint)
canvas.bind("<B1-Motion>", paint)

action_frame = tk.Frame(root)
action_frame.pack(fill="x")

tk.Button(action_frame, text="Predict", command=predict_digit).pack(side="left", expand=True, fill="x")
tk.Button(action_frame, text="Clear", command=clear).pack(side="left", expand=True, fill="x")

output = tk.Label(root, text="Prediction: ", font=("Arial", 24))
output.pack(pady=10)

root.mainloop()