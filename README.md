An app that lets you draw in a 28x28 grid, and a neural network will try to predict the digit drawn. Shows what an MLP predicts versus a CNN.

MLP has about 91-92% accuracy and CNN has about 94% accuracy. Trained and tested on MNIST digits with the gradient removed (lighter grey colors become white, darker grey colors become black). The train/test digits will likely be very different from the actual drawn digits, so inaccuracy is much higher here. Drawing with more flow will increase accuracy. Both are optimized using AdamW with a learning rate of 10^-3. 

How to run:
1. Install libraries: pip install torch numpy
2. Run app.py
