import os, subprocess, sys

PACKAGES = ["numpy", "onnxruntime", "soundfile", "sounddevice", "phonemizer", "espeakng-loader"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])

import json, re, select, time, urllib.request, zipfile
import espeakng_loader
import numpy as np
import onnxruntime
import soundfile
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
MODEL = os.path.join(MODELS, "kitten-tts-micro")
RATE, PAUSE = 24000, 0.4
SPEEDS = {"slow": 0.8, "normal": 1.0, "fast": 1.3}
END = r"(?<=[.!?])\s+"
ANSWER_SECONDS = 15
TEST = "--test" in sys.argv

if not os.path.exists(os.path.join(MODEL, "config.json")):
    print("First run: downloading the voice model (36 MB). Please wait...")
    zipfile.ZipFile(urllib.request.urlretrieve(MODEL_URL)[0]).extractall(MODELS)
    
EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
PHONEMES = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" \
          "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
TOKEN = {symbol: number for number, symbol in enumerate(SYMBOLS)}

CONFIG = json.load(open(os.path.join(MODEL, "config.json")))
VOICES = np.load(os.path.join(MODEL, "voices.npz"))
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
options.log_severity_level = 3
kitten = onnxruntime.InferenceSession(os.path.join(MODEL, CONFIG["model_file"]), options)

QUIZ = [
    {
        "question": "Question 1. Which animal says moo and gives us milk?",
        "choices": [
            "Choice 1. Cow.",
            "Choice 2. Frog.",
            "Choice 3. Lion.",
            "Choice 4. Owl.",
        ],
        "answer": 1,
        "answer_text": "Cow",
    },
    {
        "question": "Question 2. Which animal hops on lily pads and says ribbit?",
        "choices": [
            "Choice 1. Bear.",
            "Choice 2. Frog.",
            "Choice 3. Sheep.",
            "Choice 4. Horse.",
        ],
        "answer": 2,
        "answer_text": "Frog",
    },
    {
        "question": "Question 3. Which animal has a very long neck to reach high leaves?",
        "choices": [
            "Choice 1. Pig.",
            "Choice 2. Duck.",
            "Choice 3. Giraffe.",
            "Choice 4. Rabbit.",
        ],
        "answer": 3,
        "answer_text": "Giraffe",
    },
    {
        "question": "Question 4. Which animal has soft wool and says baa?",
        "choices": [
            "Choice 1. Tiger.",
            "Choice 2. Sheep.",
            "Choice 3. Dolphin.",
            "Choice 4. Penguin.",
        ],
        "answer": 2,
        "answer_text": "Sheep",
    },
    {
        "question": "Question 5. Which animal wags its tail and says woof?",
        "choices": [
            "Choice 1. Dog.",
            "Choice 2. Turtle.",
            "Choice 3. Zebra.",
            "Choice 4. Eagle.",
        ],
        "answer": 1,
        "answer_text": "Dog",
    },
]


def speak(sentence, voice, speed):
    sounds, ids, wave = "", [0, 0], np.zeros(RATE + 5000, np.float32)
    sounds = PHONEMES.phonemize([sentence])[0]
    sounds = " ".join(re.findall(r"\w+|[^\w\s]", sounds))
    sounds = "".join(re.findall(r"\w+|[^\w\s]", sounds))
    ids = [0] + [TOKEN[s] for s in sounds if s in TOKEN] + [0]

    style = VOICES[CONFIG["voice_aliases"][voice]][min(len(sentence), 399)][None]
    wave, lengths = kitten.run(None, {"input_ids": np.array([ids], np.int64), "style": style, "speed": np.array([speed], np.float32)})
    return sounds, ids, wave[:-5000]


def narrate(story, voice, speed):
    sentences = [s.strip() for s in re.split(END, story) if s.strip()]
    book = []
    for number, sentence in enumerate(sentences, 1):
        sounds, ids, wave = speak(sentence, voice, speed)
        book += [wave, np.zeros(int(RATE * PAUSE), np.float32)]
        print("[%d] %s\n    speech sounds: %s\n    %d tokens -> %.1f s of speech" % (number, sentence, sounds[:70], len(ids), len(wave) / RATE))
    return np.concatenate(book) if book else np.zeros(RATE, np.float32)


def build_prompt_text(item):
    return " ".join([item["question"], *item["choices"], "You have 15 seconds to pick a number from 1 to 4."])


def wait_for_choice(seconds=ANSWER_SECONDS):
    print(f"Waiting {seconds} seconds for an answer (1-4)...")
    deadline = time.time() + seconds
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return None
        if sys.stdin and not sys.stdin.closed and os.name != "nt":
            ready, _, _ = select.select([sys.stdin], [], [], min(0.2, remaining))
            if ready:
                line = sys.stdin.readline().strip()
                if line in {"1", "2", "3", "4"}:
                    return int(line)
        else:
            time.sleep(min(0.2, remaining))


def pick_second_voice(host_voice, voices):
    for name in voices:
        if name != host_voice:
            return name
    return host_voice


def run_quiz_show(host_voice, helper_voice, speed):
    show_parts = []
    score = 0
    total = len(QUIZ)

    intro = f"Welcome to the Animal Talking Quiz! Listen carefully, and pick 1, 2, 3, or 4."
    show_parts.append(narrate(intro, host_voice, speed))

    for index, item in enumerate(QUIZ, 1):
        prompt_text = build_prompt_text(item)
        prompt_audio = narrate(prompt_text, host_voice, speed)
        show_parts.append(prompt_audio)

        if TEST:
            user_choice = item["answer"] if index % 2 == 1 else ((item["answer"] % 4) + 1)
            show_parts.append(np.zeros(int(RATE * ANSWER_SECONDS), np.float32))
        else:
            import sounddevice
            sounddevice.play(prompt_audio, RATE)
            user_choice = wait_for_choice(ANSWER_SECONDS)
            sounddevice.stop()
            show_parts.append(np.zeros(int(RATE * ANSWER_SECONDS), np.float32))

        if user_choice == item["answer"]:
            score += 1
            reply = f"Correct! {item['answer_text']} is right."
        else:
            reply = f"Not quite! The right answer is {item['answer_text']}."

        feedback_audio = narrate(reply, helper_voice, speed)
        show_parts.append(feedback_audio)

        if not TEST:
            import sounddevice
            sounddevice.play(feedback_audio, RATE)
            sounddevice.wait()

    closing = f"Great listening! You got {score} out of {total} points. Thanks for playing!"
    closing_audio = narrate(closing, host_voice, speed)
    show_parts.append(closing_audio)

    if not TEST:
        import sounddevice
        sounddevice.play(closing_audio, RATE)
        sounddevice.wait()

    return np.concatenate(show_parts) if show_parts else np.zeros(RATE, np.float32)


voice_names = list(CONFIG["voice_aliases"].keys())
print("TALKING QUIZ HOST  voices:", ", ".join(voice_names))

if TEST:
    host_voice, helper_voice, pace = "Luna", pick_second_voice("Luna", voice_names), "normal"
else:
    host_voice = input("Pick a host voice (Enter = Luna): ").strip().title()
    host_voice = host_voice if host_voice in CONFIG["voice_aliases"] else "Luna"
    default_helper = pick_second_voice(host_voice, voice_names)
    helper_voice = input(f"Pick a second voice for Correct / Not quite (Enter = {default_helper}): ").strip().title()
    helper_voice = helper_voice if helper_voice in CONFIG["voice_aliases"] else default_helper
    pace = input("Speed: slow, normal or fast (Enter = normal): ").strip().lower()
    pace = pace if pace in SPEEDS else "normal"

print("Host %s, second voice %s, speed %s (%.1f)" % (host_voice, helper_voice, pace, SPEEDS[pace]))
start = time.time()
show_audio = run_quiz_show(host_voice, helper_voice, SPEEDS[pace])
name = "quiz_show_%s.wav" % host_voice.lower()
soundfile.write(os.path.join(HERE, name), show_audio, RATE)
print("Made %.1f s of audio in %.1f s. Saved %s" % (len(show_audio) / RATE, time.time() - start, name))