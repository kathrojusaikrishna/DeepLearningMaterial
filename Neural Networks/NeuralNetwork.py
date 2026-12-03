import pandas as pd
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = {
    'feature 1' : [0.1,0.2,0.3,0.4,0.5],
    'feature 2' : [0.5,0.4,0.3,0.2,0.1],

    'label' : [0,0,1,1,1]
}


df = pd.DataFrame(data)
X = df[['features1'],['features2']].values
y = df['lable'].values


model = Sequential()
model.add(Dense(8,activation='relu',input_dim=2))
model.add(Dense(1,activation='sigmoid'))

model.compile(loss='binary_cross_entropy',optimizer='adam', metrics=['accuracy'])


model.fit(X,y,epochs=100,batch_size=1,verbose=1)

test_data = np.array([0.2,0.4])

prediction = model.predict(test_data)

predict_label = (prediction > 0.5).astype(int)

