import cv2

import numpy as np

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print(' warning  : face_recognition not installed in your machine')


import base64
import os
import json

from django.conf import settings

FACE_RECOGNITION_TOLERANCE =  getattr(settings, 'FACE_RECOGNITION_TOLERANCE ', 0.6)


def detect_faces_in_images(image):
    if not FACE_RECOGNITION_AVAILABLE:
        print('Error : face_recognition not availabe')
        return []
    
    if len(image.shape) == 3 and image.shape[2] == 3:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb_image = image

    face_locations = face_recognition.face_locations(rgb_image, model='hog')

    return face_locations


def get_face_encoding(image, face_location=None):
    if len(image.shape) == 3 and image.shape[2] == 3:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb_image = image

    if face_location is None:
        face_locations = face_recognition.face_locations(rgb_image, model='hog')
        if len(face_locations) == 0:
            print(' No face detected in image ')
            return None
        face_locations = [face_locations[0]]
    else:
        face_locations = [face_location]
    
    encodings = face_recognition.face_encodings(rgb_image, face_locations)

    if len(encodings) == 0:
        print(' could not generate face encoding')
        return None
    
    return encodings[0]

def compare_faces(known_encoding, unknown_encoding, tolerance=None):
    if tolerance is None:
        tolerance = FACE_RECOGNITION_TOLERANCE
    
    if known_encoding is None or unknown_encoding is None:
        return False, 1.0
    
    if isinstance(known_encoding, list):
        known_encoding = np.array(known_encoding)
    if isinstance(unknown_encoding, list):
        unknown_encoding =  np.array(unknown_encoding)
    

    distance = np.linalg.norm(known_encoding-unknown_encoding)

    is_match = distance <= tolerance

    return is_match, float(distance)

def find_matching_employee(unknown_encoding, employees):
    best_match = None
    best_distance = float('inf')

    for employee in employees:
        known_encoding = employee.get_face_encoding_list()

        if known_encoding is None:
            continue

        is_match, distance = compare_faces(known_encoding, unknown_encoding)

        if is_match and distance < best_distance:
            best_match = employee
            best_distance = distance
    if best_match is not None:
        return best_match, best_distance
    
    return None, None


def process_base64_image(base64_string):
    try:
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        image_bytes = base64.b64decode(base64_string)

        nparr = np.frombuffer(image_bytes, np.uint8)

        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        return image
    except Exception as e:
        print(f" Error processing base64 image: {e}")
        return None
    
def draw_face_rectangle(image, face_location, name=None, color=(0, 255, 0)):
    top, right, bottom, left = face_location

    cv2.rectangle(image, (left, top), (right, bottom), color, 2)

    if name:
        cv2.rectangle(image, (left, bottom - 35), (right, bottom), color, cv2.FILLED)

        cv2.putText(
            image, 
            name,
            (left + 6, bottom -6),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255,255,255),
            1
        )


def validate_face_image(image):
    if image is None:
        return {
            'valid':False,
            'message':'Rasm yuklanmadi (Image not loaded)',
            'face_count':0,
            'face_location': None
        }
    face_locations = detect_faces_in_images(image)
    face_count = len(face_locations)

    if face_count == 0:
        return {
            'valid':False,
            'message': 'Rasmda yuz topilmadi (No face found in image)',
            'face_count':0,
            'face_location':None
        }
    elif face_count > 1:
        return {
            'valid':False,
            'message': f'Rasmda {face_count} ta yuz topildi. Faqat bitta yuz bo\'lishi kerak. ',
            'face_count': face_count,
            'face_location': None

        }
    else:
        return {
            'valid':True,
            'message': 'Yuz muvaffiyatli aniqlandi (Face detected successfully)',
            'face_count':1,
            'face_location': face_locations[0]
        }

def save_face_image(image, employee_id, filename=None):
    try:
        face_dir = os.path.join(settings.MEDIA_ROOT, 'faces')
        os.makedirs(face_dir, exist_ok=True)

        if filename is None:
            filename = f"{employee_id}_face.jpg"

        full_path = os.path.join(face_dir, filename)

        cv2.imwrite(full_path, image)

        return f'faces/{filename}'
    except Exception as e:
        print(f"Error saving face image:{e}")
        return None
    

if not FACE_RECOGNITION_AVAILABLE:
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontfalface_default.xml'
    )
    
    def detect_faces_in_image(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30,30)
       
        )

        face_locations = []

        for (x, y, w, h) in faces:
            face_locations.append((y, x+w, y+h,x))

        return face_locations
    
    print('='*60)
    print('warning: using haar cascade for face detection only!')
    print('face recognition wil NOT work without face_recognition library')
    print('install it with: pip install face_recognition')
    print('='*60)
