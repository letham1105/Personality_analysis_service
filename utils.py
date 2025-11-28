import cv2
import numpy as np
import librosa
import ffmpeg

# Cấu hình chung
N_FRAMES = 15
FRAME_SIZE = (224,224)
N_MFCC = 40
MAX_MFCC_FRAMES = 300
audio_duration_sec = 16
audio_sr = 16000

def extract_audio_fast(video_path):
    try:
        out, _ = (
            ffmpeg
            .input(str(video_path))
            .output('-', format='s16le', acodec='pcm_s16le', ac=1, ar=audio_sr)
            .global_args('-loglevel', 'error')
            .run(capture_stdout=True, capture_stderr=True)
        )
        audio = np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
        if len(audio) < audio_sr*audio_duration_sec:
            audio = np.pad(audio, (0, audio_sr*audio_duration_sec - len(audio)))
        return audio[:audio_sr*audio_duration_sec]
    except:
        return np.zeros(audio_sr*audio_duration_sec, dtype=np.float32)

def get_mfcc_fast(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=audio_sr, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    x = np.concatenate([mfcc, delta], axis=0)
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True)+1e-8)
    if x.shape[1] < MAX_MFCC_FRAMES:
        x = np.pad(x, ((0,0),(0,MAX_MFCC_FRAMES - x.shape[1])))
    else:
        x = x[:, :MAX_MFCC_FRAMES]
    return x.reshape(-1, MAX_MFCC_FRAMES,1).astype(np.float32)

def get_frames_fast(video_path):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total-1,0), N_FRAMES, dtype=int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(i))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, FRAME_SIZE)
            frames.append(frame)
        else:
            frames.append(np.zeros((224,224,3)))
    cap.release()
    return np.array(frames, dtype=np.float32)/255.0
