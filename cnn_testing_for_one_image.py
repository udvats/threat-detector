import cv2
from keras.models import load_model
import tkinter as tk
from tkinter import filedialog

def is_threat(frame):
    size =150
    img_resized = cv2.resize(frame, (150, 150))
    single_img_batch = img_resized.reshape((1,size,size,3))
    new_model = load_model('threat_cnn.h5')
    prediction = new_model.predict(single_img_batch)
    result= prediction[0][0]
    if (result==1.0):
        print("THREAT")
    else :
        print("NOT THREAT")

    

root = tk.Tk()
root.withdraw()
file_path = filedialog.askopenfilename(filetypes = (("image file", "*.jpg"),("image file","*.png")))
img = cv2.imread(file_path)
is_threat(img)