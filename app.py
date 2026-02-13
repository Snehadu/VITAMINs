import numpy as np  # dealing with arrays
import os  # dealing with directories
from random import shuffle  # mixing up or currently ordered data that might lead our network astray in training.
from tqdm import \
    tqdm  # a nice pretty percentage bar for tasks. Thanks to viewer Daniel BA1/4hler for this suggestion
import tflearn
from tflearn.layers.conv import conv_2d, max_pool_2d
from tflearn.layers.core import input_data, dropout, fully_connected
from tflearn.layers.estimator import regression
import tensorflow as tf
import matplotlib.pyplot as plt
from flask import Flask, render_template, url_for, request
import sqlite3
import cv2
import shutil



app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/userlog', methods=['GET', 'POST'])
def userlog():
    if request.method == 'POST':

        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']

        query = "SELECT name, password FROM user WHERE name = '"+name+"' AND password= '"+password+"'"
        cursor.execute(query)

        result = cursor.fetchall()

        if len(result) == 0:
            return render_template('index.html', msg='Sorry, Incorrect Credentials Provided,  Try Again')
        else:
            return render_template('userlog.html')

    return render_template('index.html')


@app.route('/userreg', methods=['GET', 'POST'])
def userreg():
    if request.method == 'POST':

        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']
        mobile = request.form['phone']
        email = request.form['email']
        
        print(name, mobile, email, password)

        command = """CREATE TABLE IF NOT EXISTS user(name TEXT, password TEXT, mobile TEXT, email TEXT)"""
        cursor.execute(command)

        cursor.execute("INSERT INTO user VALUES ('"+name+"', '"+password+"', '"+mobile+"', '"+email+"')")
        connection.commit()

        return render_template('index.html', msg='Successfully Registered')
    
    return render_template('index.html')

@app.route('/userlog.html')
def demo():
    return render_template('userlog.html')

@app.route('/image', methods=['GET', 'POST'])
def image():
    if request.method == 'POST':
        dirPath = "static/images"
        fileList = os.listdir(dirPath)
        for fileName in fileList:
            os.remove(dirPath + "/" + fileName)
        fileName=request.form['filename']
        dst = "static/images"
        

        shutil.copy("test/"+fileName, dst)
        image = cv2.imread("test/"+fileName)
        #color conversion
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite('static/gray.jpg', gray_image)
        #apply the Canny edge detection
        edges = cv2.Canny(image, 100, 200)
        cv2.imwrite('static/edges.jpg', edges)
        #apply thresholding to segment the image
        retval2,threshold2 = cv2.threshold(gray_image,128,255,cv2.THRESH_BINARY)
        cv2.imwrite('static/threshold.jpg', threshold2)
        
        verify_dir = 'static/images'
        IMG_SIZE = 50
        LR = 1e-3
        MODEL_NAME = 'VITAMIN-{}-{}.model'.format(LR, '2conv-basic')
    ##    MODEL_NAME='keras_model.h5'
        def process_verify_data():
            verifying_data = []
            for img in os.listdir(verify_dir):
                path = os.path.join(verify_dir, img)
                img_num = img.split('.')[0]
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                verifying_data.append([np.array(img), img_num])
                np.save('verify_data.npy', np.array(verifying_data, dtype=object))

            



            return verifying_data

        verify_data = process_verify_data()
        #verify_data = np.load('verify_data.npy')

        
        tf.compat.v1.reset_default_graph()
        #tf.reset_default_graph()

        convnet = input_data(shape=[None, IMG_SIZE, IMG_SIZE, 3], name='input')

        convnet = conv_2d(convnet, 32, 3, activation='relu')
        convnet = max_pool_2d(convnet, 3)

        convnet = conv_2d(convnet, 64, 3, activation='relu')
        convnet = max_pool_2d(convnet, 3)

        convnet = conv_2d(convnet, 128, 3, activation='relu')
        convnet = max_pool_2d(convnet, 3)

        convnet = conv_2d(convnet, 32, 3, activation='relu')
        convnet = max_pool_2d(convnet, 3)

        convnet = conv_2d(convnet, 64, 3, activation='relu')
        convnet = max_pool_2d(convnet, 3)

        convnet = fully_connected(convnet, 1024, activation='relu')
        convnet = dropout(convnet, 0.8)

        convnet = fully_connected(convnet, 10, activation='softmax')
        convnet = regression(convnet, optimizer='adam', learning_rate=LR, loss='categorical_crossentropy', name='targets')

        model = tflearn.DNN(convnet, tensorboard_dir='log')

        if os.path.exists('{}.meta'.format(MODEL_NAME)):
            model.load(MODEL_NAME)
            print('model loaded!')


        fig = plt.figure()
        status=" "
        
        str_label=" "
        accuracy=""
        diet=""
        diet1=""
        sys=""
        sys1=""
        for num, data in enumerate(verify_data):

            img_num = data[1]
            img_data = data[0]

            y = fig.add_subplot(3, 4, num + 1)
            orig = img_data
            data = img_data.reshape(IMG_SIZE, IMG_SIZE, 3)
            # model_out = model.predict([data])[0]
            model_out = model.predict([data])[0]
            print(model_out)
            print('model {}'.format(np.argmax(model_out)))

            if np.argmax(model_out) == 0:
                str_label = 'VITAMIN A,E'
                status = "VITAMIN EYE DEFICIENCY "
                print("The predicted image of the vitamin eye deficiency is with a accuracy of {} %".format(model_out[0]*100))
                accuracy="The predicted image of the vitamin eye deficiency is with a accuracy of {}%".format(model_out[0]*100)
                diet="The Eye Vitamin deficiency Diet Plan"
                diet1=["Green Vegetables",
                       "Red,Orange and yellow Vegetables",
                       "Orange and Yellow Fruits",
                       "Dairy Products"]
                sys="The Eye Vitamin deficiency Symptoms"
                sys1=["Vision problems",
                      "compromised immune function,",
                      "dry skin."]

            elif np.argmax(model_out) == 1:
                str_label = 'VITAMIN B1,B2,B3'
                status = "VITAMIN LIPS DEFICIENCY"
                print("The predicted image of the vitamin lips deficiency is with a accuracy of {} %".format(model_out[1]*100))
                accuracy="The predicted image of the vitamin lips deficiency is with a accuracy of {}%".format(model_out[1]*100)
                diet="The Lips Vitamin deficiency Diet Plan"
                diet1=["Meat",
                       "Fish",
                       "Milk",
                       "Cheese",
                       "Eggs"]
                sys="The Lips Vitamin deficiency Symptoms"
                sys1=["B1:Beriberi, fatigue, nerve damage.",
                      "B3:Pellagra (skin rash, diarrhea, dementia), fatigue.",
                      "B2:Cracks at the corners of the mouth, inflammation of the tongue, skin disorders."]

            elif np.argmax(model_out) == 2:
                str_label = 'VITAMIN A, C'
                status = "VITAMIN NAIL DEFICIENCY "
                print("The predicted image of the vitamin nail deficiency is  with a accuracy of {} %".format(model_out[2]*100))
                accuracy="The predicted image of the vitamin nail deficiency is with a accuracy of {}%".format(model_out[2]*100)
                diet="The Nail Vitamin deficiency Diet Plan"
                diet1=["Bell Peppers",
                       "Broccoli",
                       "Carrots",
                       "Papaya"]
                sys="The Nail Vitamin deficiency Symptoms"
                sys1=["A:Vision problems, compromised immune function, dry skin.",
                      "C:Scurvy (weakness, gum disease, easy bruising), weakened immune function."]
                
            elif np.argmax(model_out) == 3:
                str_label = 'VITAMIN B3,B12'
                status = "VITAMIN TONGUE DEFICIENCY"
                print("The predicted image of the vitamin tongue deficiency is with a accuracy of {} %".format(model_out[3]*100))
                accuracy="The predicted image of the vitamin tongue deficiency is with a accuracy of {}%".format(model_out[3]*100)
                diet="The Tongue Vitamin deficiency Diet Plan"
                diet1=["Red Meat",
                       "Fish",
                       "Brown Rice",
                       "Legumes",
                       "Nuts and Seeds"]
                
                sys="The Tongue Vitamin deficiency Symptoms"
                sys1=["B3:Pellagra (skin rash, diarrhea, dementia), fatigue.",
                      "B12:Anemia, fatigue, nerve damage, cognitive issues."]
               
            

            elif np.argmax(model_out) == 4:
                str_label = 'HEALTHY EYE'
                status = "HEALTHY EYE"
                print("The predicted image of the healthy eye is with a accuracy of {} %".format(model_out[4]*100))
                accuracy="The predicted image of the healthy eye is with a accuracy of {}%".format(model_out[4]*100)
                
            elif np.argmax(model_out) == 5:
                str_label = 'HEALTHY TOUNG'
                status = "HEALTHY TOUNG"
                print("The predicted image of the healthy toung is with a accuracy of {} %".format(model_out[5]*100))
                accuracy="The predicted image of the healthy toung is with a accuracy of {}%".format(model_out[5]*100)

                
            elif np.argmax(model_out) == 6:
                str_label = 'HEALTHY NAIL'
                status = "HEALTHY NAIL"
                print("The predicted image of the healthy nail is with a accuracy of {} %".format(model_out[6]*100))
                accuracy="The predicted image of the healthy nail is with a accuracy of {}%".format(model_out[6]*100)
                
                
        

            elif np.argmax(model_out) == 7:
                str_label = 'HEALTHY LIPS'
                status = "HEALTHY LIPS"
                print("The predicted image of the healthy lips is  with a accuracy of {} %".format(model_out[7]*100))
                accuracy="The predicted image of the healthy lips is with a accuracy of {}%".format(model_out[7]*100)
            


            elif np.argmax(model_out) == 8:
                    str_label = 'VITAMIN A,C,B2,B3,B6'
                    status = "VITAMIN SKIN DEFICIENCY"
                    print("The predicted image of the vitamin skin deficiency is with a accuracy of {} %".format(model_out[8]*100))
                    accuracy="The predicted image of the vitamin skin deficiency is with a accuracy of {}%".format(model_out[8]*100)
                    diet="The Toung Vitamin deficiency Diet Plan"
                    diet1=["Red Meat",
                        "Fish",
                        "Brown Rice",
                        "Legumes",
                        "Nuts and Seeds"]
                    sys="The Skin Vitamin deficiency Symptoms"
                    sys1=["A:Vision problems, compromised immune function, dry skin.",
                        "C:Scurvy (weakness, gum disease, easy bruising), weakened immune function.",
                        "B2:Cracks at the corners of the mouth, inflammation of the tongue, skin disorders.",
                        "B3:Pellagra (skin rash, diarrhea, dementia), fatigue.",
                        "B6:Anemia, neurological symptoms, depression."]
                
                    
            elif np.argmax(model_out) == 9:
                str_label = 'HEALTHY SKIN'
                status = "HEALTHY SKIN"
                print("The predicted image of the healthy skin is  with a accuracy of {} %".format(model_out[9]*100))
                accuracy="The predicted image of the healthy skin is with a accuracy of {}%".format(model_out[9]*100)

        return render_template('results.html', str_label=str_label,status=status,accuracy=accuracy,Diet=diet,Dietplan1=diet1,symptons=sys,symptons1=sys1,ImageDisplay="http://127.0.0.1:5000/static/images/"+fileName,ImageDisplay1="http://127.0.0.1:5000/static/gray.jpg",ImageDisplay2="http://127.0.0.1:5000/static/edges.jpg",ImageDisplay3="http://127.0.0.1:5000/static/threshold.jpg")
       
    return render_template('index.html')

# @app.route('/logout')
# def logout():
#     return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
#debug=True is used to automatically reload the application whenever changes are made to the code, making it easier to test and develop the application.
#developing environment.
