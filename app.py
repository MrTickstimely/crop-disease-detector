"""Crop Disease Detector: multilingual Gradio front end.

Run from the project folder (the one containing train/, valid/ and best_model.pth):
    python app.py

Everything works offline. Translations are built in, so no internet or
translation service is needed.
"""
import inspect
import re
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

MODEL_PATH = "best_model.pth"
TRAIN_DIR = "train"
VALID_DIR = "valid"
IMG_SIZE = 224
LOW_CONFIDENCE = 50.0  # below this, show a "retake the photo" warning
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Class names and model ----------
class_names = datasets.ImageFolder(TRAIN_DIR).classes
num_classes = len(class_names)

model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------- Grad-CAM ----------
target_layer = model.blocks[-1]
gradients = []
activations = []


def save_gradient(module, grad_input, grad_output):
    gradients.append(grad_output[0])


def save_activation(module, input, output):
    activations.append(output)


target_layer.register_forward_hook(save_activation)
target_layer.register_full_backward_hook(save_gradient)


def generate_gradcam(input_tensor, class_idx):
    activations.clear()
    gradients.clear()
    output = model(input_tensor)
    model.zero_grad()
    output[0, class_idx].backward()
    act = activations[0].detach()
    grad = gradients[0].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay_heatmap(original_img, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    original_np = np.array(original_img.resize((IMG_SIZE, IMG_SIZE)))
    return (0.5 * original_np + 0.5 * heatmap).astype(np.uint8)


# ---------- Language data ----------
LANGS = ["English", "हिन्दी", "मराठी", "ગુજરાતી", "বাংলা", "தமிழ்", "తెలుగు"]
LANGUAGE_LABEL = "Language, भाषा, ગુજરાતી, ভাষা, மொழி, భాష"

UI = {
    "English": {
        "title": "Crop Disease Detector",
        "subtitle": "Upload a photo of a leaf to find out what is affecting your plant. Works fully offline.",
        "upload_label": "Leaf photo",
        "analyze_btn": "Check this leaf",
        "gradcam_label": "What the model looked at (Grad-CAM)",
        "healthy_badge": "Healthy",
        "disease_badge": "Disease found",
        "confidence": "Confidence",
        "top3": "Closest matches",
        "low_conf": "Low confidence. Take another photo of a single leaf in good light, with the leaf filling the frame.",
        "disclaimer": "This is an AI suggestion. Confirm with a local agriculture expert before treating your crop.",
        "english_name": "In English",
        "placeholder": "Upload a leaf photo or pick a sample below. The result will appear here.",
        "footer": "Trained on PlantVillage and PlantDoc leaf photos using MobileNetV3. Works fully offline.",
    },
    "हिन्दी": {
        "title": "फसल रोग पहचान",
        "subtitle": "पत्ती की फ़ोटो अपलोड करें और जानें कि आपके पौधे को क्या रोग है। बिना इंटरनेट के काम करता है।",
        "upload_label": "पत्ती की फ़ोटो",
        "analyze_btn": "इस पत्ती की जाँच करें",
        "gradcam_label": "मॉडल ने कहाँ देखा (Grad-CAM)",
        "healthy_badge": "स्वस्थ",
        "disease_badge": "रोग मिला",
        "confidence": "विश्वसनीयता",
        "top3": "सबसे करीबी नतीजे",
        "low_conf": "विश्वसनीयता कम है। अच्छी रोशनी में एक पत्ती की दोबारा फ़ोटो लें, जिसमें पत्ती पूरे फ़्रेम में दिखे।",
        "disclaimer": "यह AI का सुझाव है। फसल का उपचार करने से पहले स्थानीय कृषि विशेषज्ञ से पुष्टि कर लें।",
        "english_name": "अंग्रेज़ी में",
        "placeholder": "पत्ती की फ़ोटो अपलोड करें या नीचे से कोई नमूना चुनें। नतीजा यहाँ दिखेगा।",
        "footer": "PlantVillage और PlantDoc की पत्तियों की तस्वीरों पर MobileNetV3 से प्रशिक्षित। पूरी तरह ऑफ़लाइन चलता है।",
    },
    "मराठी": {
        "title": "पीक रोग ओळख",
        "subtitle": "पानाचा फोटो अपलोड करा आणि तुमच्या झाडाला कोणता रोग झाला आहे ते जाणून घ्या. इंटरनेटशिवाय चालते.",
        "upload_label": "पानाचा फोटो",
        "analyze_btn": "या पानाची तपासणी करा",
        "gradcam_label": "मॉडेलने कुठे पाहिले (Grad-CAM)",
        "healthy_badge": "निरोगी",
        "disease_badge": "रोग आढळला",
        "confidence": "विश्वासार्हता",
        "top3": "सर्वात जवळचे निकाल",
        "low_conf": "विश्वासार्हता कमी आहे. चांगल्या प्रकाशात एका पानाचा पुन्हा फोटो घ्या, पान संपूर्ण चौकटीत दिसेल असे पहा.",
        "disclaimer": "हा AI चा सल्ला आहे. पिकावर उपचार करण्यापूर्वी स्थानिक कृषी तज्ज्ञांकडून खात्री करून घ्या.",
        "english_name": "इंग्रजीत",
        "placeholder": "पानाचा फोटो अपलोड करा किंवा खालील नमुना निवडा. निकाल इथे दिसेल.",
        "footer": "PlantVillage आणि PlantDoc मधील पानांच्या फोटोंवर MobileNetV3 ने प्रशिक्षित. पूर्णपणे ऑफलाइन चालते.",
    },
    "ગુજરાતી": {
        "title": "પાક રોગ ઓળખ",
        "subtitle": "પાંદડાનો ફોટો અપલોડ કરો અને જાણો કે તમારા છોડને શું રોગ થયો છે. ઇન્ટરનેટ વિના ચાલે છે.",
        "upload_label": "પાંદડાનો ફોટો",
        "analyze_btn": "આ પાંદડું તપાસો",
        "gradcam_label": "મોડેલે ક્યાં જોયું (Grad-CAM)",
        "healthy_badge": "તંદુરસ્ત",
        "disease_badge": "રોગ મળ્યો",
        "confidence": "વિશ્વસનીયતા",
        "top3": "સૌથી નજીકના પરિણામો",
        "low_conf": "વિશ્વસનીયતા ઓછી છે. સારા પ્રકાશમાં એક પાંદડાનો ફરી ફોટો લો, જેમાં પાંદડું આખી ફ્રેમમાં દેખાય.",
        "disclaimer": "આ AI નું સૂચન છે. પાકની સારવાર કરતાં પહેલાં સ્થાનિક કૃષિ નિષ્ણાત પાસેથી ખાતરી કરી લો.",
        "english_name": "અંગ્રેજીમાં",
        "placeholder": "પાંદડાનો ફોટો અપલોડ કરો અથવા નીચેથી નમૂનો પસંદ કરો. પરિણામ અહીં દેખાશે.",
        "footer": "PlantVillage અને PlantDoc ના પાંદડાના ફોટા પર MobileNetV3 થી તાલીમ પામેલ. સંપૂર્ણપણે ઑફલાઇન ચાલે છે.",
    },
    "বাংলা": {
        "title": "ফসলের রোগ শনাক্তকরণ",
        "subtitle": "পাতার ছবি আপলোড করুন এবং জানুন আপনার গাছের কী রোগ হয়েছে। ইন্টারনেট ছাড়াই কাজ করে।",
        "upload_label": "পাতার ছবি",
        "analyze_btn": "এই পাতাটি পরীক্ষা করুন",
        "gradcam_label": "মডেল কোথায় দেখেছে (Grad-CAM)",
        "healthy_badge": "সুস্থ",
        "disease_badge": "রোগ পাওয়া গেছে",
        "confidence": "নির্ভরযোগ্যতা",
        "top3": "সবচেয়ে কাছাকাছি ফলাফল",
        "low_conf": "নির্ভরযোগ্যতা কম। ভালো আলোয় একটি পাতার আবার ছবি তুলুন, যেন পাতাটি পুরো ফ্রেম জুড়ে থাকে।",
        "disclaimer": "এটি AI-এর পরামর্শ। ফসলে চিকিৎসা করার আগে স্থানীয় কৃষি বিশেষজ্ঞের সঙ্গে নিশ্চিত হয়ে নিন।",
        "english_name": "ইংরেজিতে",
        "placeholder": "পাতার ছবি আপলোড করুন বা নিচ থেকে একটি নমুনা বেছে নিন। ফলাফল এখানে দেখা যাবে।",
        "footer": "PlantVillage ও PlantDoc-এর পাতার ছবির ওপর MobileNetV3 দিয়ে প্রশিক্ষিত। সম্পূর্ণ অফলাইনে কাজ করে।",
    },
    "தமிழ்": {
        "title": "பயிர் நோய் கண்டறிதல்",
        "subtitle": "இலையின் புகைப்படத்தைப் பதிவேற்றி, உங்கள் செடிக்கு என்ன நோய் என்று அறியுங்கள். இணையம் இல்லாமலும் வேலை செய்யும்.",
        "upload_label": "இலைப் புகைப்படம்",
        "analyze_btn": "இந்த இலையைச் சோதிக்கவும்",
        "gradcam_label": "மாதிரி எங்கே பார்த்தது (Grad-CAM)",
        "healthy_badge": "ஆரோக்கியமானது",
        "disease_badge": "நோய் கண்டறியப்பட்டது",
        "confidence": "நம்பகத்தன்மை",
        "top3": "மிக நெருக்கமான முடிவுகள்",
        "low_conf": "நம்பகத்தன்மை குறைவு. நல்ல வெளிச்சத்தில் ஒரு இலையை முழுச் சட்டகத்தில் தெரியும்படி மீண்டும் படம் எடுக்கவும்.",
        "disclaimer": "இது AI-இன் பரிந்துரை. பயிருக்குச் சிகிச்சை அளிக்கும் முன் உள்ளூர் வேளாண் நிபுணரிடம் உறுதிசெய்யவும்.",
        "english_name": "ஆங்கிலத்தில்",
        "placeholder": "இலைப் புகைப்படத்தைப் பதிவேற்றவும் அல்லது கீழே உள்ள மாதிரியைத் தேர்ந்தெடுக்கவும். முடிவு இங்கே தெரியும்.",
        "footer": "PlantVillage மற்றும் PlantDoc இலைப் படங்களில் MobileNetV3 மூலம் பயிற்றுவிக்கப்பட்டது. முழுவதும் ஆஃப்லைனில் வேலை செய்யும்.",
    },
    "తెలుగు": {
        "title": "పంట వ్యాధి గుర్తింపు",
        "subtitle": "ఆకు ఫోటోను అప్‌లోడ్ చేసి, మీ మొక్కకు ఏ వ్యాధి సోకిందో తెలుసుకోండి. ఇంటర్నెట్ లేకుండానే పనిచేస్తుంది.",
        "upload_label": "ఆకు ఫోటో",
        "analyze_btn": "ఈ ఆకును పరీక్షించండి",
        "gradcam_label": "మోడల్ ఎక్కడ చూసింది (Grad-CAM)",
        "healthy_badge": "ఆరోగ్యంగా ఉంది",
        "disease_badge": "వ్యాధి గుర్తించబడింది",
        "confidence": "విశ్వసనీయత",
        "top3": "దగ్గరగా సరిపోలినవి",
        "low_conf": "విశ్వసనీయత తక్కువగా ఉంది. మంచి వెలుతురులో ఒక ఆకును ఫ్రేమ్ నిండేలా మళ్లీ ఫోటో తీయండి.",
        "disclaimer": "ఇది AI సూచన. పంటకు చికిత్స చేసే ముందు స్థానిక వ్యవసాయ నిపుణుడితో నిర్ధారించుకోండి.",
        "english_name": "ఆంగ్లంలో",
        "placeholder": "ఆకు ఫోటోను అప్‌లోడ్ చేయండి లేదా కింద ఉన్న నమూనాను ఎంచుకోండి. ఫలితం ఇక్కడ కనిపిస్తుంది.",
        "footer": "PlantVillage మరియు PlantDoc ఆకు ఫోటోలపై MobileNetV3 తో శిక్షణ పొందింది. పూర్తిగా ఆఫ్‌లైన్‌లో పనిచేస్తుంది.",
    },
}

# Folder-name keys, in a fixed order. Every language list below follows this order.
PLANT_KEYS = [
    "Apple", "Blueberry", "Cherry_(including_sour)", "Corn_(maize)", "Grape", "Orange", "Peach",
    "Pepper,_bell", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato",
]
DISEASE_KEYS = [
    "Apple_scab", "Black_rot", "Cedar_apple_rust", "healthy", "Powdery_mildew",
    "Cercospora_leaf_spot Gray_leaf_spot", "Common_rust_", "Northern_Leaf_Blight",
    "Esca_(Black_Measles)", "Leaf_blight_(Isariopsis_Leaf_Spot)", "Haunglongbing_(Citrus_greening)",
    "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_scorch", "Leaf_Mold", "Septoria_leaf_spot",
    "Spider_mites Two-spotted_spider_mite", "Target_Spot", "Tomato_mosaic_virus",
    "Tomato_Yellow_Leaf_Curl_Virus",
]

PLANT_NAMES = {
    "English": [
        "Apple", "Blueberry", "Cherry", "Corn (maize)", "Grape", "Orange", "Peach",
        "Bell pepper", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato",
    ],
    "हिन्दी": [
        "सेब", "ब्लूबेरी", "चेरी", "मक्का", "अंगूर", "संतरा", "आड़ू",
        "शिमला मिर्च", "आलू", "रसभरी", "सोयाबीन", "स्क्वैश (कद्दू वर्गीय)", "स्ट्रॉबेरी", "टमाटर",
    ],
    "मराठी": [
        "सफरचंद", "ब्लूबेरी", "चेरी", "मका", "द्राक्ष", "संत्रे", "पीच",
        "ढोबळी मिरची", "बटाटा", "रास्पबेरी", "सोयाबीन", "स्क्वॅश (भोपळा वर्गीय)", "स्ट्रॉबेरी", "टोमॅटो",
    ],
    "ગુજરાતી": [
        "સફરજન", "બ્લૂબેરી", "ચેરી", "મકાઈ", "દ્રાક્ષ", "સંતરા", "આલુ",
        "સિમલા મરચું", "બટાકા", "રાસ્પબેરી", "સોયાબીન", "સ્ક્વોશ (કોળા વર્ગ)", "સ્ટ્રોબેરી", "ટામેટા",
    ],
    "বাংলা": [
        "আপেল", "ব্লুবেরি", "চেরি", "ভুট্টা", "আঙুর", "কমলা", "পীচ",
        "ক্যাপসিকাম", "আলু", "র‍্যাস্পবেরি", "সয়াবিন", "স্কোয়াশ (কুমড়া জাতীয়)", "স্ট্রবেরি", "টমেটো",
    ],
    "தமிழ்": [
        "ஆப்பிள்", "புளூபெர்ரி", "செர்ரி", "மக்காச்சோளம்", "திராட்சை", "ஆரஞ்சு", "பீச்",
        "குடைமிளகாய்", "உருளைக்கிழங்கு", "ராஸ்பெர்ரி", "சோயாபீன்", "ஸ்குவாஷ் (பூசணி வகை)", "ஸ்ட்ராபெர்ரி", "தக்காளி",
    ],
    "తెలుగు": [
        "యాపిల్", "బ్లూబెర్రీ", "చెర్రీ", "మొక్కజొన్న", "ద్రాక్ష", "నారింజ", "పీచ్",
        "క్యాప్సికం", "బంగాళాదుంప", "రాస్ప్‌బెర్రీ", "సోయాబీన్", "స్క్వాష్ (గుమ్మడి జాతి)", "స్ట్రాబెర్రీ", "టమాటా",
    ],
}

DISEASE_NAMES = {
    "English": [
        "Apple scab", "Black rot", "Cedar apple rust", "Healthy", "Powdery mildew",
        "Gray leaf spot (Cercospora)", "Common rust", "Northern leaf blight",
        "Esca (Black measles)", "Leaf blight (Isariopsis leaf spot)", "Citrus greening (Huanglongbing)",
        "Bacterial spot", "Early blight", "Late blight", "Leaf scorch", "Leaf mold", "Septoria leaf spot",
        "Spider mites (two-spotted)", "Target spot", "Tomato mosaic virus", "Yellow leaf curl virus",
    ],
    "हिन्दी": [
        "पपड़ी रोग (स्कैब)", "काला सड़न रोग", "सीडर एप्पल रतुआ रोग", "स्वस्थ", "चूर्णिल आसिता (पाउडरी मिल्ड्यू)",
        "धूसर पत्ती धब्बा (सर्कोस्पोरा)", "सामान्य रतुआ रोग", "उत्तरी पत्ती झुलसा रोग",
        "एस्का (ब्लैक मीज़ल्स)", "पत्ती झुलसा (इसारियोप्सिस पर्ण धब्बा)", "साइट्रस ग्रीनिंग (हुआंगलोंगबिंग)",
        "जीवाणु धब्बा रोग", "अगेती झुलसा रोग", "पछेती झुलसा रोग", "पत्ती झुलसन", "पत्ती फफूँद (लीफ मोल्ड)",
        "सेप्टोरिया पत्ती धब्बा", "मकड़ी कण (दो-धब्बेदार)", "टारगेट स्पॉट (चक्राकार धब्बा)",
        "टमाटर मोज़ेक वायरस", "पीला पत्ती मोड़क वायरस",
    ],
    "मराठी": [
        "स्कॅब रोग", "काळी कूज", "सीडर ॲपल तांबेरा", "निरोगी", "भुरी रोग (पावडरी मिल्ड्यू)",
        "राखाडी पानांवरील ठिपके (सर्कोस्पोरा)", "सामान्य तांबेरा", "उत्तरी पान करपा",
        "एस्का (ब्लॅक मीझल्स)", "पान करपा (इसारिओप्सिस ठिपके)", "सायट्रस ग्रीनिंग (हुआंगलाँगबिंग)",
        "जिवाणूजन्य ठिपके", "लवकर येणारा करपा", "उशिरा येणारा करपा", "पान करपणे", "पानांवरील बुरशी (लीफ मोल्ड)",
        "सेप्टोरिया पानांवरील ठिपके", "कोळी (दोन ठिपक्यांचा)", "टार्गेट स्पॉट (वर्तुळाकार ठिपके)",
        "टोमॅटो मोझॅक विषाणू", "पिवळ्या पानांचा गुंडाळी विषाणू",
    ],
    "ગુજરાતી": [
        "સ્કેબ રોગ", "કાળો સડો", "સીડર એપલ ગેરુ", "તંદુરસ્ત", "ભૂકીછારો (પાઉડરી મિલ્ડ્યુ)",
        "રાખોડી પાનના ટપકાં (સર્કોસ્પોરા)", "સામાન્ય ગેરુ રોગ", "ઉત્તરીય પાન સુકારો",
        "એસ્કા (બ્લેક મીઝલ્સ)", "પાન સુકારો (ઇસારિયોપ્સિસ ટપકાં)", "સિટ્રસ ગ્રીનિંગ (હુઆંગલોંગબિંગ)",
        "બેક્ટેરિયાજન્ય ટપકાં", "વહેલો સુકારો", "મોડો સુકારો", "પાન દાઝ", "પાન ફૂગ (લીફ મોલ્ડ)",
        "સેપ્ટોરિયા પાનના ટપકાં", "કરોળિયા જેવી જીવાત (બે ટપકાંવાળી)", "ટાર્ગેટ સ્પોટ (ગોળાકાર ટપકાં)",
        "ટામેટા મોઝેક વાયરસ", "પીળા પાનનો કર્લ વાયરસ",
    ],
    "বাংলা": [
        "স্ক্যাব রোগ", "কালো পচা রোগ", "সিডার অ্যাপল মরচে রোগ", "সুস্থ", "পাউডারি মিলডিউ (চূর্ণিল ছত্রাক রোগ)",
        "ধূসর পাতার দাগ (সারকোস্পোরা)", "সাধারণ মরচে রোগ", "উত্তরাঞ্চলীয় পাতা ঝলসানো রোগ",
        "এসকা (ব্ল্যাক মিজলস)", "পাতা ঝলসানো (ইসারিওপসিস দাগ)", "সাইট্রাস গ্রিনিং (হুয়াংলংবিং)",
        "ব্যাকটেরিয়াজনিত দাগ রোগ", "আগাম ধসা রোগ", "নাবী ধসা রোগ", "পাতা পোড়া রোগ", "পাতার ছাঁচ (লিফ মোল্ড)",
        "সেপ্টোরিয়া পাতার দাগ", "মাকড়সা মাইট (দুই-দাগি)", "টার্গেট স্পট (বলয়াকার দাগ)",
        "টমেটো মোজাইক ভাইরাস", "হলুদ পাতা কোঁকড়ানো ভাইরাস",
    ],
    "தமிழ்": [
        "ஸ்கேப் நோய்", "கருப்பு அழுகல் நோய்", "சிடார் ஆப்பிள் துரு நோய்", "ஆரோக்கியமானது", "சாம்பல் நோய் (பவுடரி மில்ட்யூ)",
        "சாம்பல் நிற இலைப்புள்ளி (செர்கோஸ்போரா)", "பொதுவான துரு நோய்", "வடக்கு இலை கருகல் நோய்",
        "எஸ்கா (பிளாக் மீசில்ஸ்)", "இலை கருகல் (இசாரியோப்சிஸ் புள்ளி)", "சிட்ரஸ் கிரீனிங் (ஹுவாங்லாங்பிங்)",
        "பாக்டீரியா புள்ளி நோய்", "முன்பருவ இலைக் கருகல் நோய்", "பிந்தைய இலைக் கருகல் நோய்", "இலை தீய்வு நோய்",
        "இலை பூஞ்சை நோய் (லீஃப் மோல்டு)", "செப்டோரியா இலைப்புள்ளி", "சிலந்திப் பேன் (இரு புள்ளி)",
        "இலக்குப் புள்ளி நோய்", "தக்காளி மொசைக் வைரஸ்", "மஞ்சள் இலை சுருட்டை வைரஸ்",
    ],
    "తెలుగు": [
        "స్కాబ్ తెగులు", "నల్ల కుళ్ళు తెగులు", "సీడార్ యాపిల్ తుప్పు తెగులు", "ఆరోగ్యంగా ఉంది", "బూడిద తెగులు (పౌడరీ మిల్డ్యూ)",
        "బూడిద రంగు ఆకు మచ్చ (సెర్కోస్పోరా)", "సాధారణ తుప్పు తెగులు", "ఉత్తర ఆకు మాడు తెగులు",
        "ఎస్కా (బ్లాక్ మీజిల్స్)", "ఆకు మాడు (ఇసారియోప్సిస్ మచ్చ)", "సిట్రస్ గ్రీనింగ్ (హువాంగ్లాంగ్బింగ్)",
        "బాక్టీరియా మచ్చ తెగులు", "ముందస్తు మాడు తెగులు (ఎర్లీ బ్లైట్)", "ఆలస్య మాడు తెగులు (లేట్ బ్లైట్)", "ఆకు కాలిపోవడం",
        "ఆకు బూజు తెగులు (లీఫ్ మోల్డ్)", "సెప్టోరియా ఆకు మచ్చ", "సాలీడు పురుగులు (రెండు మచ్చల)",
        "టార్గెట్ స్పాట్ (వలయాకార మచ్చ)", "టమాటా మొజాయిక్ వైరస్", "పసుపు ఆకు ముడత వైరస్",
    ],
}

PLANTS = {lang: dict(zip(PLANT_KEYS, names)) for lang, names in PLANT_NAMES.items()}
DISEASES = {lang: dict(zip(DISEASE_KEYS, names)) for lang, names in DISEASE_NAMES.items()}


def split_class(class_name):
    if "___" in class_name:
        plant, disease = class_name.split("___", 1)
        return plant, disease
    return class_name, ""


def display_name(class_name, lang):
    """Plant and disease in the chosen language; falls back to the folder name."""
    plant, disease = split_class(class_name)
    plant_text = PLANTS[lang].get(plant, plant.replace("_", " "))
    if not disease:
        return plant_text
    disease_text = DISEASES[lang].get(disease, disease.replace("_", " ").strip())
    return f"{plant_text}: {disease_text}"


# ---------- HTML pieces ----------
def render_header(lang):
    t = UI[lang]
    english_line = (
        f'<div class="hero-en">{UI["English"]["title"]}</div>' if lang != "English" else ""
    )
    return f"""
    <div class="hero">
      <h1 class="hero-title">{t["title"]}</h1>
      <div class="hero-rule"></div>
      <p class="hero-sub">{t["subtitle"]}</p>
      {english_line}
    </div>
    """


def render_footer(lang):
    return f'<div class="app-footer">{UI[lang]["footer"]}</div>'


def render_empty(lang):
    return f'<div class="rc rc-empty">{UI[lang]["placeholder"]}</div>'


def render_result(class_name, confidence_pct, top3, lang):
    t = UI[lang]
    _, disease = split_class(class_name)
    healthy = disease == "healthy"
    accent = "#1f7a4d" if healthy else "#b42318"
    badge_text = t["healthy_badge"] if healthy else t["disease_badge"]

    if confidence_pct >= 80:
        conf_color = "#1f7a4d"
    elif confidence_pct >= LOW_CONFIDENCE:
        conf_color = "#9a6a00"
    else:
        conf_color = "#b42318"

    english_line = ""
    if lang != "English":
        english_line = f'<div class="rc-sub">{t["english_name"]}: {display_name(class_name, "English")}</div>'

    warning = f'<div class="rc-warn">{t["low_conf"]}</div>' if confidence_pct < LOW_CONFIDENCE else ""

    rows = "".join(
        f'<div class="rc-row"><span>{display_name(name, lang)}</span><span class="rc-rowpct">{pct:.1f}%</span></div>'
        for name, pct in top3
    )

    return f"""
    <div class="rc" style="border-left-color:{accent};">
      <span class="rc-badge" style="background:{accent};">{badge_text}</span>
      <div class="rc-name">{display_name(class_name, lang)}</div>
      {english_line}
      <div class="rc-conf">
        <span class="rc-sub">{t["confidence"]}</span>
        <div class="rc-bar"><div class="rc-fill" style="width:{min(confidence_pct, 100):.1f}%; background:{conf_color};"></div></div>
        <span class="rc-pct" style="color:{conf_color} !important;">{confidence_pct:.1f}%</span>
      </div>
      {warning}
      <div class="rc-h">{t["top3"]}</div>
      {rows}
      <div class="rc-note">{t["disclaimer"]}</div>
    </div>
    """


# ---------- Prediction ----------
def predict(image, lang):
    lang = lang if lang in UI else "English"
    if image is None:
        return None, render_empty(lang)

    image = image.convert("RGB")
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad_()

    with torch.no_grad():
        probs = F.softmax(model(input_tensor), dim=1)
        confidence, predicted_idx = probs.max(1)

    cam = generate_gradcam(input_tensor, predicted_idx.item())
    overlay = overlay_heatmap(image, cam)

    top_probs, top_idx = probs.topk(3, dim=1)
    top3 = [(class_names[i.item()], p.item() * 100) for p, i in zip(top_probs[0], top_idx[0])]

    result = render_result(class_names[predicted_idx.item()], confidence.item() * 100, top3, lang)
    return overlay, result


def on_language_change(lang, image):
    lang = lang if lang in UI else "English"
    t = UI[lang]
    overlay, result = predict(image, lang)
    return (
        render_header(lang),
        gr.update(label=t["upload_label"]),
        gr.update(value=t["analyze_btn"]),
        gr.update(label=t["gradcam_label"], value=overlay),
        result,
        render_footer(lang),
    )


# ---------- Sample photos (real-world PlantDoc photos where available) ----------
def pick_examples(max_n=6):
    valid_dir = Path(VALID_DIR)
    if not valid_dir.exists():
        return []
    real, lab = [], []
    for class_dir in sorted(valid_dir.iterdir()):
        # skip folders with spaces/brackets/commas so file paths stay simple
        if not class_dir.is_dir() or not re.fullmatch(r"[A-Za-z0-9_]+", class_dir.name):
            continue
        files = sorted(f for f in class_dir.iterdir() if f.is_file())
        real += [f for f in files if f.name.startswith("plantdoc_")][:1]
        lab += files[:1]
    picks = real[:]
    if len(picks) > max_n:
        step = len(picks) / max_n
        picks = [picks[int(i * step)] for i in range(max_n)]
    if len(picks) < max_n:
        picks += [f for f in lab if f not in picks][: max_n - len(picks)]
    return [str(p.resolve()) for p in picks]


EXAMPLE_PATHS = pick_examples()

# ---------- Look and feel ----------
THEME = gr.themes.Soft(
    primary_hue="green",
    neutral_hue="slate",
    font=["Nirmala UI", "Segoe UI", "Noto Sans", "system-ui", "ui-sans-serif", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="#f5f8f4",
    button_primary_background_fill="#1f7a4d",
    button_primary_background_fill_hover="#166239",
    button_primary_text_color="#ffffff",
)

CUSTOM_CSS = """
.gradio-container { max-width: 1120px !important; margin: auto !important; }

.hero { background: #163a2a; border-radius: 14px; padding: 34px 40px 30px; }
.hero, .hero * { color: #ffffff !important; }
.hero .hero-title { font-size: 46px; font-weight: 800; line-height: 1.3; margin: 0; }
.hero .hero-rule { width: 64px; height: 5px; background: #e3a21a; border-radius: 3px; margin: 14px 0 16px; }
.hero .hero-sub { font-size: 17px; line-height: 1.7; max-width: 700px; margin: 0; color: #d3e6d9 !important; }
.hero .hero-en { font-size: 14px; margin-top: 14px; color: #9fc4ad !important; }

.rc { background: #ffffff; border: 1px solid #d9e2da; border-left-width: 6px; border-radius: 10px; padding: 20px 22px; }
.rc, .rc div, .rc span { color: #14201a !important; }
.rc .rc-badge { display: inline-block; font-size: 14px; font-weight: 700; padding: 3px 14px; border-radius: 999px; color: #ffffff !important; }
.rc .rc-name { font-size: 30px; font-weight: 800; line-height: 1.4; margin: 10px 0 2px; }
.rc .rc-sub { font-size: 15px; color: #5b6b61 !important; }
.rc .rc-conf { display: flex; align-items: center; gap: 12px; margin: 18px 0 6px; }
.rc .rc-bar { flex: 1; height: 8px; background: #e6ede7; border-radius: 4px; overflow: hidden; }
.rc .rc-fill { height: 100%; }
.rc .rc-pct { font-size: 18px; font-weight: 800; min-width: 60px; text-align: right; }
.rc .rc-warn { background: #fff4d6; border-left: 4px solid #e3a21a; padding: 10px 14px; margin: 12px 0; font-size: 15px; line-height: 1.7; color: #6b4a00 !important; }
.rc .rc-h { font-size: 15px; font-weight: 700; margin: 18px 0 6px; }
.rc .rc-row { display: flex; justify-content: space-between; gap: 16px; padding: 8px 0; border-top: 1px solid #d9e2da; font-size: 15px; line-height: 1.5; }
.rc .rc-rowpct { font-weight: 700; white-space: nowrap; }
.rc .rc-note { margin-top: 16px; font-size: 13px; line-height: 1.7; color: #5b6b61 !important; }
.rc.rc-empty { border-left-color: #d9e2da; font-size: 16px; line-height: 1.7; color: #5b6b61 !important; }

.app-footer { font-size: 13px; line-height: 1.7; padding: 8px 2px 0; opacity: 0.75; }
"""

# Forces Gradio's light theme so the palette above looks the same on every machine.
FORCE_LIGHT_HEAD = """
<script>
(function () {
  var url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.toString());
  }
})();
</script>
"""

# Gradio 6 moved theme/css/head from Blocks(...) to launch(...); support both.
appearance = {"theme": THEME, "css": CUSTOM_CSS, "head": FORCE_LIGHT_HEAD}
blocks_params = inspect.signature(gr.Blocks.__init__).parameters
launch_params = inspect.signature(gr.Blocks.launch).parameters
blocks_kwargs = {"title": "Crop Disease Detector"}
launch_kwargs = {}
for key, value in appearance.items():
    if key in blocks_params:
        blocks_kwargs[key] = value
    elif key in launch_params:
        launch_kwargs[key] = value

with gr.Blocks(**blocks_kwargs) as demo:
    header_html = gr.HTML(render_header("English"))
    language = gr.Radio(choices=LANGS, value="English", label=LANGUAGE_LABEL, interactive=True)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label=UI["English"]["upload_label"], height=360)
            analyze_btn = gr.Button(UI["English"]["analyze_btn"], variant="primary", size="lg")
            if EXAMPLE_PATHS:
                gr.Examples(examples=[[p] for p in EXAMPLE_PATHS], inputs=[image_input], label="Sample photos")
        with gr.Column(scale=1):
            gradcam_output = gr.Image(
                type="numpy", label=UI["English"]["gradcam_label"], height=360, interactive=False
            )
            result_html = gr.HTML(render_empty("English"))

    footer_html = gr.HTML(render_footer("English"))

    analyze_btn.click(predict, inputs=[image_input, language], outputs=[gradcam_output, result_html])
    image_input.change(predict, inputs=[image_input, language], outputs=[gradcam_output, result_html])
    language.change(
        on_language_change,
        inputs=[language, image_input],
        outputs=[header_html, image_input, analyze_btn, gradcam_output, result_html, footer_html],
    )

if __name__ == "__main__":
    demo.launch(**launch_kwargs)