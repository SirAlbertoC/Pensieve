# Prototipo originale da terminale (non usato dal server). Richiede: pip install sounddevice
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHANNELS = 1
RMS_THRESHOLD = 0.015      # Regola in base alla sensibilità del microfono e al rumore ambientale
SILENCE_DURATION = 0.5     # Secondi di silenzio per chiudere il segmento
MAX_SEGMENT_SECONDS = 8.0  # Limite massimo prima di forzare la trascrizione

model = WhisperModel("small", device="cpu", compute_type="int8")

buffer = np.zeros((0,), dtype=np.float32)
silence_samples = 0
max_samples = int(SAMPLE_RATE * MAX_SEGMENT_SECONDS)
needed_silence_samples = int(SAMPLE_RATE * SILENCE_DURATION)

def audio_callback(indata, frames, time, status):
    global buffer, silence_samples
    if status:
        print(f"Stato audio: {status}")

    samples = indata[:, 0].astype(np.float32)
    rms = float(np.sqrt(np.mean(samples ** 2)))

    if rms < RMS_THRESHOLD:
        silence_samples += len(samples)
    else:
        silence_samples = 0

    buffer = np.concatenate((buffer, samples))

print("Parla pure; la trascrizione scatta alle pause. Premi Ctrl+C per fermare.")

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback,
    ):
        while True:
            sd.sleep(100)
            has_speech = len(buffer) > SAMPLE_RATE * 0.4
            hit_silence = has_speech and silence_samples >= needed_silence_samples
            hit_max = len(buffer) >= max_samples

            if hit_silence or hit_max:
                chunk = buffer.copy()
                buffer = np.zeros((0,), dtype=np.float32)
                silence_samples = 0

                segments, _ = model.transcribe(
                    chunk,
                    language="it",
                    beam_size=1,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments).strip()
                if text:
                    print(text, flush=True)
except KeyboardInterrupt:
    print("\nInterrotto.")