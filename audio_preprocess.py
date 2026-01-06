import librosa
import numpy as np

def audio_to_melspec(file_path, max_len=128):
    audio, sr = librosa.load(file_path, sr=22050)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or trim
    if mel_db.shape[1] < max_len:
        pad_width = max_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0,0),(0,pad_width)))
    else:
        mel_db = mel_db[:, :max_len]

    return mel_db
