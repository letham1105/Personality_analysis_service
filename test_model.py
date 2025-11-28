from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, TimeDistributed, Conv2D, Flatten, Dense

# 1. Tạo lại kiến trúc giống lúc train
frames_input = Input(shape=(15, 224, 224, 3))
x = TimeDistributed(Conv2D(32, (3,3), activation='relu'))(frames_input)
x = TimeDistributed(Flatten())(x)
x = Dense(256, activation='relu')(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=frames_input, outputs=output)

# 2. Load weights
model.load_weights("model/best_model.h5")
print("✅ Model weights loaded successfully!")

# 3. Test với dummy input
import numpy as np
x_test = np.random.rand(1, 15, 224, 224, 3).astype(np.float32)
pred = model.predict(x_test)
print(pred)
