import pickle
import cv2
import mediapipe as mp
import numpy as np
import warnings
import textwrap 
from transformers import TextClassificationPipeline
from googletrans import Translator
from PIL import Image, ImageDraw, ImageFont
#đường dẫn đến model - thay đường dẫn nếu cần
ASL_MODEL_PATH = r'C:\Users\HUY\OneDrive\FPT\4rd_semester\DAP391m\Project\model\ASLmodel.pkl'
VSL_MODEL_PATH = r"C:\Users\HUY\OneDrive\FPT\4rd_semester\DAP391m\Project\model\VSLmodel.pkl"
MODEL_CLASSIFIER_PATH = r'C:\Users\HUY\OneDrive\FPT\4rd_semester\DAP391m\Project\model\ClassifierModel.pkl'
TOKENIZER_PATH = r'C:\Users\HUY\OneDrive\FPT\4rd_semester\DAP391m\Project\model\Tokenizer.pkl'
#load models
with open(ASL_MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VSL_MODEL_PATH, 'rb') as f:
    model2 = pickle.load(f)
with open(MODEL_CLASSIFIER_PATH, 'rb') as f2:
    classifier_model_data = pickle.load(f2)
with open(TOKENIZER_PATH, 'rb') as f3:
    tokenizer = pickle.load(f3)
#map của bảng chữ cái sau khi dự đoán
ASL_LABELS_DICT = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I", 9: "J",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O", 15: "P", 16: "Q", 17: "R", 18: "S",
    19: "T", 20: "U", 21: "V", 22: "W", 23: "X", 24: "Y", 25: "Z",
    30: "space"
}
VSL_LABEL_DICT = {
    0: "DD", 1: "dau", 2: "huyen", 3: "mu", 4: "nang", 5: "sac"
}
#kích thước cửa sổ
BBOX_PADDING = 10
SENTENCE_WINDOW_H = 200
SENTENCE_WINDOW_W = 800
#Map của thanh
TONE_MAP = {
    'a': ['á', 'à', 'ạ'], 'ă': ['ắ', 'ằ', 'ặ'], 'â': ['ấ', 'ầ', 'ậ'],
    'e': ['é', 'è', 'ẹ'], 'ê': ['ế', 'ề', 'ệ'], 'i': ['í', 'ì', 'ị'],
    'o': ['ó', 'ò', 'ọ'], 'ô': ['ố', 'ồ', 'ộ'], 'ơ': ['ớ', 'ờ', 'ợ'],
    'u': ['ú', 'ù', 'ụ'], 'ư': ['ứ', 'ừ', 'ự'], 'y': ['ý', 'ỳ', 'ỵ'],
}
TONE_KEY_INDEX = {'sac': 0, 'huyen': 1, 'nang': 2}
BASE_MAP = {}
for base, tones in TONE_MAP.items():
    BASE_MAP[base] = base
    BASE_MAP[base.upper()] = base.upper()
    for tone_char in tones:
        BASE_MAP[tone_char] = base
        BASE_MAP[tone_char.upper()] = base.upper()
#Map của mũ và dâu
CIRCUMFLEX_MAP = {'a': 'â', 'e': 'ê', 'o': 'ô'}
HORN_MAP = {'o': 'ơ', 'u': 'ư'}
#Gọi hàm translate
translator = Translator()
#gọi hàm phân loại ngôn ngữ
classifier_pipeline = TextClassificationPipeline(model=classifier_model_data, tokenizer=tokenizer)
#hàm xử lý dấu thanh
def apply_tone_to_last_vowel(word, tone_key):
    if tone_key not in TONE_KEY_INDEX:
        return word
    tone_index = TONE_KEY_INDEX[tone_key]
    last_vowel_char = None
    last_vowel_index = -1
#tìm nguyên âm cuối cùng của câu
    for i in range(len(word) - 1, -1, -1):
        char = word[i]
        if char.lower() in BASE_MAP:
            last_vowel_char = char
            last_vowel_index = i
            break   
    if last_vowel_index == -1:
        return word
    base_vowel = BASE_MAP[last_vowel_char.lower()]
    if base_vowel not in TONE_MAP:
        return word 
    new_vowel_char = TONE_MAP[base_vowel][tone_index]
    if last_vowel_char.isupper():
        new_vowel_char = new_vowel_char.upper()
    return word[:last_vowel_index] + new_vowel_char + word[last_vowel_index + 1:]

def apply_tone_to_sentence(sentence, tone_key):
    words = sentence.split()
    if not words:
        return ""
    last_word = words[-1]
    toned_last_word = apply_tone_to_last_vowel(last_word, tone_key)
    words[-1] = toned_last_word
    return " ".join(words)

#hàm xử lý mũ và dâu
def apply_diacritic_to_last_vowel(word, diacritic_key):
    target_map = None
    if diacritic_key == 'mu':
        target_map = CIRCUMFLEX_MAP
    elif diacritic_key == 'dau':
        target_map = HORN_MAP
    else:
        return word
    last_vowel_char = None
    last_vowel_index = -1
    for i in range(len(word) - 1, -1, -1):
        char = word[i]
        if char.lower() in BASE_MAP:
            last_vowel_char = char
            last_vowel_index = i
            break 
    if last_vowel_index == -1:
        return word
    if last_vowel_char.lower() != BASE_MAP[last_vowel_char.lower()]:
        return word 
    base_vowel = last_vowel_char.lower()
 
    new_vowel_char = target_map.get(base_vowel)
    if not new_vowel_char:
        return word 
    if last_vowel_char.isupper():
        new_vowel_char = new_vowel_char.upper()
    return word[:last_vowel_index] + new_vowel_char + word[last_vowel_index + 1:]
#xóa chữ có cuối cùng để thay thế
def apply_diacritic_to_sentence(sentence, diacritic_key):
    words = sentence.split()
    if not words:
        return ""
    last_word = words[-1]
    modified_last_word = apply_diacritic_to_last_vowel(last_word, diacritic_key)
    words[-1] = modified_last_word
    return " ".join(words)
#vẽ chữ
def draw_text_wrapped_pil(draw, text, pos, font, max_width, fill_color):
    x, y = pos
    lines = []
    words = text.split(' ')
    current_line = ""
    for word in words:
        test_line = f"{current_line} {word}".strip()
        try:
            bbox = font.getbbox(test_line)
            text_width = bbox[2] - bbox[0]
        except AttributeError:
            text_width, _ = font.getsize(test_line)
        if text_width > max_width and current_line:
            lines.append(current_line)
            current_line = word
        else:
            current_line = test_line
    lines.append(current_line)
    try:
        bbox_A = font.getbbox("A")
        line_height = (bbox_A[3] - bbox_A[1]) + 5 
    except AttributeError:
        line_height = font.getsize("A")[1] + 5
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill_color)
        y += line_height
#phân loại ngôn ngữ
def language_classifier(sentence):
    sentence_classifier = classifier_pipeline(str(sentence))
    print(sentence_classifier)
    if sentence_classifier[0]["label"] == "en-US":
        output = translator.translate(str(sentence), src='en', dest='vi')
        language = "English"
    else:
        output = translator.translate(str(sentence), src='vi', dest='en')
        language = "Vietnamese"
    return output.text, language

def main():
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    cap = cv2.VideoCapture(0) 

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    sentence = "" 
    trans = "" 
    last_predicted_label = "" 
    current_model_mode = "Alphabet"
    try:
        global_font = ImageFont.truetype("Roboto-Regular.ttf", 36)
    except IOError:
        print("Roboto-Regular.ttf not found, using default font.")
        global_font = ImageFont.load_default()
    #tạo của sổ màu trắng
    sentence_window = np.full((SENTENCE_WINDOW_H, SENTENCE_WINDOW_W, 3), 255, dtype=np.uint8)
    sentence_window2 = np.full((SENTENCE_WINDOW_H, SENTENCE_WINDOW_W, 3), 255, dtype=np.uint8)
    sentence_window3 = np.full((SENTENCE_WINDOW_H, SENTENCE_WINDOW_W, 3), 255, dtype=np.uint8)
    #các thông số để xác định landmark tay
    with mp_hands.Hands(
            max_num_hands=1,
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            H, W, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)
            frame_rgb.flags.writeable = True

            cv2.putText(frame, f"Mode: {current_model_mode}", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    # mp_drawing_styles.get_default_hand_landmarks_style(),
                    # mp_drawing_styles.get_default_hand_connections_style())
                )
                #trích xuất landmarks
                landmarks_np = np.array(
                    [[lm.x, lm.y] for lm in hand_landmarks.landmark],
                    dtype=np.float32
                )
                min_coords = landmarks_np.min(axis=0)
                normalized_landmarks = landmarks_np - min_coords
                data_aux = normalized_landmarks.flatten()
                
                #tính toán Bounding Box
                max_coords = landmarks_np.max(axis=0)
                x1 = int(min_coords[0] * W) - BBOX_PADDING
                y1 = int(min_coords[1] * H) - BBOX_PADDING
                x2 = int(max_coords[0] * W) + BBOX_PADDING
                y2 = int(max_coords[1] * H) + BBOX_PADDING
                
                #dự đoán
                predicted_character = "?"
                display_text = "?"

                if current_model_mode == "Alphabet":
                    prediction = model.predict([data_aux])
                    predicted_character = ASL_LABELS_DICT.get(int(prediction[0]), '?')
                    display_text = f"{predicted_character}"
                else:
                    prediction = model2.predict([data_aux]) 
                    predicted_character = VSL_LABEL_DICT.get(int(prediction[0]), '?') 
                    display_text = f"{predicted_character}"

                if predicted_character not in ["nothing", "?", "Error"]:
                    last_predicted_label = predicted_character
                
                #vẽ lên màn hình
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(frame, display_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
            
            cv2.imshow('Sign Language Recognition', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            elif key == ord('m'):
                current_model_mode = "Tone" if current_model_mode == "Alphabet" else "Alphabet"
                last_predicted_label = "" 

            elif key == ord('c'):
                if last_predicted_label: 
                    if last_predicted_label == "space":
                        sentence += " "
                    elif last_predicted_label == "dell": 
                        sentence = sentence[:-1]
                    elif last_predicted_label == "DD": 
                        sentence += "đ"
                    elif last_predicted_label in ['sac', 'nang', 'huyen']:
                        sentence = apply_tone_to_sentence(sentence, last_predicted_label) 
                    elif last_predicted_label in ['dau', 'mu']: 
                        sentence = apply_diacritic_to_sentence(sentence, last_predicted_label)
                    elif last_predicted_label in ASL_LABELS_DICT.values(): 
                        sentence += last_predicted_label
                    # Chuyển sang chữ thường để hiển thị
                    sentence_to_draw = sentence.lower()
                    
                    # Vẽ lên cửa sổ câu
                    sentence_window.fill(255) 
                    image_pil = Image.fromarray(cv2.cvtColor(sentence_window, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(image_pil)
                    # Dùng font toàn cục và hàm vẽ mới
                    draw_text_wrapped_pil(draw, sentence_to_draw, (20, 40), global_font, SENTENCE_WINDOW_W - 40, (0, 0, 0))
                    image_cv_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
                    cv2.imshow("Sentences", image_cv_result)
                    
                    last_predicted_label = "" 

            elif key == ord("p"):
                trans, language = language_classifier(str(sentence.lower()))
                text_to_draw = f"'{sentence.lower()}' = {language}."
                
                sentence_window2.fill(255)
                image_pil = Image.fromarray(cv2.cvtColor(sentence_window2, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(image_pil)
                draw_text_wrapped_pil(draw, text_to_draw, (20, 40), global_font, SENTENCE_WINDOW_W - 40, (0, 0, 0))
                image_cv_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
                
                cv2.imshow("Classifier", image_cv_result)
            
            elif key == ord("t"):
                sentence_window3.fill(255) 
                image_pil = Image.fromarray(cv2.cvtColor(sentence_window3, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(image_pil)

                draw_text_wrapped_pil(draw, trans, (20, 40), global_font, SENTENCE_WINDOW_W - 40, (0, 0, 0))
                image_cv_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
                cv2.imshow("Translated", image_cv_result)
                
            elif key == ord('r'):
                sentence = ""
                trans = ""
                sentence_window.fill(255)
                sentence_window2.fill(255)
                sentence_window3.fill(255)
                cv2.imshow("Sentences", sentence_window)
                cv2.imshow("Classifier", sentence_window2)
                cv2.imshow("Translated", sentence_window3)
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()