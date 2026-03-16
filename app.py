import os
from flask import Flask, render_template, request, url_for
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

app = Flask(__name__)

# Ensure the static/outputs directory exists
output_dir = os.path.join('static', 'outputs')
os.makedirs(output_dir, exist_ok=True)

model = MusicGen.get_pretrained("facebook/musicgen-small")
model.set_generation_params(duration=20)

@app.route("/", methods=["GET", "POST"])
def index():
    song = None

    if request.method == "POST":
        prompt = request.form["prompt"]

        # 1. Generate the audio
        wav = model.generate([prompt])

        # 2. Save it directly into the static/outputs folder
        # audio_write adds the .wav extension automatically
        file_path = os.path.join(output_dir, "generated_song")
        audio_write(
            file_path,
            wav[0].cpu(),
            model.sample_rate,
            strategy="loudness", # Optional: makes it sound more "pro"
            loudness_compressor=True
        )

        # 3. Pass the URL relative to the static folder to the template
        # We add a timestamp or 'v=1' to prevent the browser from caching old songs
        song = url_for('static', filename='outputs/generated_song.wav') + "?v=1"

    return render_template("index.html", song=song)

if __name__ == "__main__":
    app.run(debug=True)