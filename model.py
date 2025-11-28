from tensorflow.keras import layers, models, applications

TRAITS = ['Openness','Conscientiousness','Extraversion','Agreeableness','Neuroticism']
N_FRAMES = 15
FRAME_SIZE = (224,224)
N_MFCC = 40
MAX_MFCC_FRAMES = 300

def build_model():
    audio_input = layers.Input(shape=(N_MFCC*2, MAX_MFCC_FRAMES,1))
    x = layers.Conv2D(32,(3,3),activation='relu',padding='same')(audio_input)
    x = layers.Conv2D(64,(3,3),activation='relu',padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    audio_out = layers.Dense(64,activation='relu')(x)

    frames_input = layers.Input(shape=(N_FRAMES, FRAME_SIZE[0], FRAME_SIZE[1],3))
    base_cnn = applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    base_cnn.trainable = False
    y = layers.TimeDistributed(base_cnn)(frames_input)
    y = layers.TimeDistributed(layers.GlobalAveragePooling2D())(y)
    y = layers.LSTM(64)(y)

    z = layers.Concatenate()([audio_out, y])
    z = layers.Dense(128,activation='relu')(z)
    z = layers.Dense(len(TRAITS), activation='linear')(z)
    return models.Model([audio_input, frames_input], z)

def load_model(weights_path="model/best_model.h5"):
    model = build_model()
    model.load_weights(weights_path)
    print("✅ Model loaded!")
    return model
