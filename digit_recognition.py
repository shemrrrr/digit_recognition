import numpy as np
from tensorflow.keras.datasets import mnist
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps

(x_train, y_train), (x_test, y_test) = mnist.load_data()
#X_train: (60000, 28, 28)
#Y_train: (60000,)
#X_test:  (10000, 28, 28)
#Y_test:  (10000,)

x_train = (x_train.reshape(x_train.shape[0], -1) / 255.0).astype('float32')
x_test = (x_test.reshape(x_test.shape[0], -1) / 255.0).astype('float32')
#X_train: (60000, 784)
#X_test:  (10000, 784)

def one_hot(Y, num_classes):
    y_one_hot = np.zeros((Y.shape[0], num_classes))
    y_one_hot[np.arange(Y.shape[0]), Y] = 1
    return y_one_hot
y_train = one_hot(y_train, 10)
y_test = one_hot(y_test, 10)
#Y_train: (60000, 10)
#Y_test: (10000, 10)

class Neural_Network:
    def __init__(self, num_hidden_layers,):
        self.num_hidden_layers = num_hidden_layers
        self.layers = [784] #784 is the input layer
        self.w = []
        self.b = []
        self.z = []
        self.a = []
        self.errors = []
        self.dw = []
        self.db = []
        self.vw = [] #v for velocity
        self.vb = []
            
    def unit_parameters(self):
        for layer in range(1, self.num_hidden_layers + 1):
            num_neurons = int(input(f"how many neurons in {layer} layer: "))
            self.layers.append(num_neurons)
        self.layers.append(10) #output layer
        
        for layer in range(len(self.layers) - 1):
            self.w.append(np.random.randn(self.layers[layer+1], self.layers[layer]) * np.sqrt(2. / self.layers[layer])) # "He initialyzation", makes the learning more stable
        for layer in range(1, len(self.layers)):
            self.b.append(np.zeros((self.layers[layer],1)))
            
        for layer in range(len(self.layers) - 1):
            self.vw.append(np.zeros_like(self.w[layer]))
            self.vb.append(np.zeros_like(self.b[layer]))
    
    def ReLU(self, z): # for hidden layers
        return np.maximum(0, z)
    
    def Softmax(self, z): # for output layer
        expZ = np.exp(z - np.max(z, axis=0, keepdims=True))
        return expZ / np.sum(expZ, axis=0, keepdims=True)
    
    def derivative_ReLU(self, z):
        return z > 0
    
    def forward_prop(self, x):
        self.a.append(x)
        for layer in range(len(self.layers) - 2):
            self.z.append(np.dot(self.w[layer], self.a[-1]) + self.b[layer])
            self.a.append(self.ReLU(self.z[-1]))
        self.z.append(np.dot(self.w[-1], self.a[-1]) + self.b[-1])
        self.a.append(self.Softmax(self.z[-1]))
    
    def back_prop(self, y):
        self.errors.insert(0, self.a[-1] - y)
        for layer in range(1, len(self.layers) - 1):
            self.errors.insert(0, np.dot(self.w[-layer].T, self.errors[0]) * self.derivative_ReLU(self.z[-layer-1]))
        
    def parameters_updating(self, x, learning_rate, momentum):
        m = x.shape[1]  # Batch size
        
        # Average gradients over the batch
        for layer in range(len(self.layers) - 1):
            self.dw.append((1/m) * np.dot(self.errors[layer], self.a[layer].T))
            self.db.append((1/m) * np.sum(self.errors[layer], axis=1, keepdims=True))
        
        # updating weights with momentum optimization
        for layer in range(len(self.layers) - 1):
            self.vw[layer] = momentum * self.vw[layer] - learning_rate * self.dw[layer]
            self.vb[layer] = momentum * self.vb[layer] - learning_rate * self.db[layer]
            
            self.w[layer] += self.vw[layer]
            self.b[layer] += self.vb[layer]
            
    def clear_all(self):
        self.z.clear()
        self.a.clear()
        self.errors.clear()
        self.dw.clear()
        self.db.clear()
             
    def gradient_descent(self):
        self.unit_parameters()
        initial_learning_rate = 0.01
        momentum = 0.9
        decay_rate = 0.95    
        num_epochs = 25
        batch_size = 64
        
        print("Training network...")
        for epoch in range (num_epochs):
            learning_rate = initial_learning_rate * (decay_rate ** epoch)
            indices = np.arange(60000)
            np.random.shuffle(indices)
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]
            
            for i in range(0, x_train.shape[0], batch_size):
                x = x_train_shuffled[i:i+batch_size,:].T
                y = y_train_shuffled[i:i+batch_size,:].T
                self.forward_prop(x)
                self.back_prop(y)
                self.parameters_updating(x, learning_rate, momentum)
                self.clear_all()
                
    def testing(self):
        right_answers = 0
        for i in range(10000):
            x = x_test[i,:].reshape(-1,1)
            y = y_test[i,:].reshape(-1,1)
            self.forward_prop(x)
            if np.argmax(self.a[-1]) == np.argmax(y):
                right_answers += 1
        accuracy = right_answers / 10000
        return accuracy
            
    def __call__(self, *args, **kwds):
        self.gradient_descent()
        accuracy = self.testing()
        print('accuracy: ', accuracy)
        

class DrawApp:
    def __init__(self):

        self.root = tk.Tk()
        self.root.title("Draw a digit")

        self.canvas_size = 420
        self.cell = 10  # brush radius

        # PIL image for grabbing the drawing
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=255)
        self.draw  = ImageDraw.Draw(self.image)

        self.canvas = tk.Canvas(self.root,
                                width=self.canvas_size, height=self.canvas_size,
                                bg='white')
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Clear",  command=self.clear).pack(side='left', padx=5)
        tk.Button(btn_frame, text="Submit", command=self.submit).pack(side='left', padx=5)

        self.pred_label = tk.Label(self.root, text="Prediction: ?", font=("Helvetica",16))
        self.pred_label.pack(pady=5)

        self.root.mainloop()
        self.arr

    def paint(self, event):
        x, y = event.x, event.y
        # draw on Tk canvas
        self.canvas.create_oval(x-self.cell, y-self.cell,
                                x+self.cell, y+self.cell,
                                fill='black', outline='black')
        # draw on PIL image
        self.draw.ellipse([x-self.cell, y-self.cell,
                           x+self.cell, y+self.cell],
                          fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0,0,self.canvas_size,self.canvas_size], fill=255)
        self.pred_label.config(text="Prediction: ?")

    def submit(self):
        # downsample to 28*28, invert (white background->0, ink->1.0), normalize
        img28 = self.image.resize((28, 28), Image.Resampling.BILINEAR)
        img28 = ImageOps.invert(img28)
        self.arr  = (np.array(img28) / 255.).astype('float32').reshape(784,1)
        self.arr = (self.arr>0.5)
        nn.forward_prop(self.arr)
        pred = np.argmax(nn.a[-1])
        self.pred_label.config(text=f"Prediction: {pred}")

if __name__ == "__main__":
    num_hidden_layers = int(input('how many hidden layers to add in neural network: '))
    while num_hidden_layers < 0:
        print("invalid input, try again")
        num_hidden_layers = int(input('how many hidden layers to add in neural network: '))
        
    nn = Neural_Network(num_hidden_layers=num_hidden_layers)
    nn() #training
    ans = input("Done. Do you want to test your NN with draw pad? (Y/N) ")
    if ans == "Y" or ans == "y":
        print("Launching draw pad.")
        DrawApp()
        try:
            nn.forward_prop(DrawApp.arr)
            pred = np.argmax(nn.a[-1])
            DrawApp.pred_label.config(text=f"Prediction: {pred}")
        except:
            pass
    else:
         pass