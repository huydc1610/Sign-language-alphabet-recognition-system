# Sign Language Alphabet Recognition System

A real-time webcam application that recognizes fingerspelled letters from hand landmarks, builds them into a sentence, applies Vietnamese tones and diacritics, then detects whether the sentence is English or Vietnamese and translates it into the other language.

The system is built around two separate classifiers rather than one large model: an alphabet model for letters, and a second model for the gestures that add Vietnamese marks. You switch between them with a keypress, which keeps each classifier's job small.

<!-- TODO(Mashiro): add a demo GIF or screenshot here. This is the single most valuable thing missing from this README. -->

## Features

- Live hand tracking with MediaPipe, with the hand skeleton and bounding box drawn over the webcam feed
- **Alphabet mode:** recognizes A–Z plus a "space" gesture
- **Tone mode:** recognizes six Vietnamese gestures — `đ`, circumflex (â, ê, ô), horn (ơ, ư), and the sắc, huyền, and nặng tones
- Tones and diacritics are applied to the last vowel of the last word, so you fingerspell the plain letters first and add the marks afterwards, much like typing with an input method
- Sentence building in a separate window, rendered with PIL so Vietnamese characters display correctly
- Language identification (English vs. Vietnamese) with a Transformers text-classification pipeline, followed by translation into the other language

## How it works

1. OpenCV captures a frame from the default webcam and mirrors it, so signing feels like looking in a mirror.
2. MediaPipe Hands finds one hand and returns 21 landmarks. The program keeps the x and y coordinates, subtracts the minimum coordinate to normalize for where the hand sits in the frame, and flattens the result into a feature vector.
3. Whichever classifier is active predicts a label from that vector. The label is drawn above the bounding box, but it isn't committed to the sentence until you press `c`, which avoids filling the sentence with repeats while you hold a gesture.
4. On commit, letters and spaces are appended, while tone and diacritic gestures modify the last vowel of the current word instead of adding a character.
5. Pressing `p` runs the finished sentence through the language classifier and translates it; `t` shows the translation.

| Key | Action |
|---|---|
| `m` | Switch between Alphabet and Tone mode |
| `c` | Commit the current prediction to the sentence |
| `p` | Detect the language and translate |
| `t` | Show the translation window |
| `r` | Clear the sentence and translation |
| `q` | Quit |

## Model & data

The repository ships three pickle files in `model/`: `ASLmodel.pkl`, `VSLmodel.pkl`, and `Tokenizer.pkl`. Both gesture classifiers expose a scikit-learn-style `predict()` over the normalized landmark vector, so they classify hand geometry rather than raw pixels. That makes them far cheaper to run than an image CNN, and less sensitive to background and lighting.

The training code isn't in this repository yet, so the following still needs documenting:

<!-- TODO(Mashiro): which algorithm are ASLmodel and VSLmodel (Random Forest, SVM, k-NN...)? The inference code only calls .predict(), so I couldn't tell from main.py. -->
<!-- TODO(Mashiro): dataset source for the alphabet gestures and for the Vietnamese tone gestures, how many samples per class, and how you split train/test. If you collected the tone gestures yourself, say so — that's a genuine strength of this project. -->
<!-- TODO(Mashiro): which pretrained model backs the language classifier, and where ClassifierModel.pkl comes from. See the note under Installation. -->

## Evaluation

<!-- TODO(Mashiro): accuracy for the alphabet model and the tone model separately, plus a confusion matrix if you have one. Letters that look alike (M/N, R/U, A/S) are exactly what a reviewer will ask about, so naming the weak classes helps more than a single headline number. -->

No evaluation results are recorded in the repository yet.

## Limitations & privacy

- **Static gestures only.** Each frame is classified on its own, with no sequence model, so signs that depend on movement aren't really modeled even though J and Z appear in the label map.
- **One hand, one signer.** MediaPipe is configured for a single hand, and there's no handling for two-handed signs.
- **Incomplete Vietnamese tones.** Sắc, huyền, and nặng are implemented; hỏi and ngã aren't in the tone map yet.
- **Language detection is binary.** Anything the classifier doesn't label `en-US` is treated as Vietnamese.
- **No confidence threshold.** The program commits whatever the classifier returns, so an uncertain prediction looks exactly like a certain one.
- A "delete" gesture is referenced in the sentence logic but doesn't exist in either label dictionary, so there's currently no way to remove a single character — only `r` to clear everything.
- Translation calls Google Translate through `googletrans`, which means the sentence text leaves your machine and the feature needs an internet connection. Video itself is processed locally and never saved.

## Tech stack

Python · MediaPipe · OpenCV · scikit-learn · NumPy · Pillow · Hugging Face Transformers · PyTorch · googletrans

## Installation

You'll need Python, a webcam, and an internet connection for translation.

```bash
git clone https://github.com/huydc1610/Sign-language-alphabet-recognition-system.git
cd Sign-language-alphabet-recognition-system
pip install -r requirements.txt
```

Two things need fixing before this runs on a machine other than the author's:

1. `main.py` loads all four models from hardcoded absolute Windows paths. Point `ASL_MODEL_PATH`, `VSL_MODEL_PATH`, `MODEL_CLASSIFIER_PATH`, and `TOKENIZER_PATH` at your local copies, for example `model/ASLmodel.pkl`.
2. `ClassifierModel.pkl` isn't in the repository. `model/` contains the alphabet model, the tone model, and the tokenizer, but not the language classifier itself, so the program will fail at startup until that file is added or the classifier is loaded from Hugging Face instead.

<!-- TODO(Mashiro): switch the paths to relative ones and either commit ClassifierModel.pkl or load the classifier by name from Hugging Face. If the file is too large for git, link to it here. -->

`Roboto-Regular.ttf` is optional. If it isn't in the working directory, the program falls back to PIL's default font, though Vietnamese diacritics will look worse.

> **A note on pickle:** these models are loaded with `pickle.load`, which can execute arbitrary code. Only load pickle files from sources you trust.

## Configuration

There's no config file or environment variable yet; the settings live at the top of `main.py`. The model paths are the ones you'll need to change. `BBOX_PADDING`, `SENTENCE_WINDOW_H`, and `SENTENCE_WINDOW_W` control the overlay and window sizes, and MediaPipe's detection and tracking confidence are both set to 0.5 where `Hands` is constructed. The webcam index is `cv2.VideoCapture(0)`.

## Usage

```bash
python main.py
```

Sign a letter, check the label above the bounding box, and press `c` to add it. When you need a Vietnamese mark, press `m` to switch to Tone mode, sign the mark, commit it with `c`, then press `m` again to go back to letters. Once the sentence reads correctly, `p` identifies the language and translates it, and `t` brings the translation window forward.

## Project structure

```
.
├── main.py              # Capture loop, landmark extraction, sentence logic, UI
├── requirements.txt
└── model/
    ├── ASLmodel.pkl     # Alphabet classifier (A–Z + space)
    ├── VSLmodel.pkl     # Vietnamese tone/diacritic classifier
    └── Tokenizer.pkl    # Tokenizer for the language classifier
```

## Status & roadmap

This was built as a university project, and it works end to end on the author's machine. Making it run from a fresh clone is the first item below.

- [ ] Use relative model paths and publish the missing language classifier
- [ ] Add training code, dataset notes, and evaluation results
- [ ] Implement hỏi and ngã, and wire up a working delete gesture
- [ ] Add a confidence threshold so uncertain frames don't get committed
- [ ] Smooth predictions over several frames instead of trusting a single frame
- [ ] Explore a sequence model (LSTM or Transformer over landmark trajectories) for movement-based signs

<!-- TODO(Mashiro): trim this list to what you actually intend to do. A short honest roadmap reads better than a long aspirational one. -->
