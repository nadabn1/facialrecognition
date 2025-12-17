import cv2
import os
import time

# ===== CONFIG =====
PERSON_NAME = "nada"   # changer pour chaque personne
DATASET_DIR = "dataset"
IMG_SIZE = 100
MAX_IMAGES = 100

person_path = os.path.join(DATASET_DIR, PERSON_NAME)
os.makedirs(person_path, exist_ok=True)

# ===== CAMERA =====
print("[INFO] Tentative d'ouverture de la webcam...")

# Essayez différents index de caméra
for camera_index in [0, 1, 2]:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # CAP_DSHOW pour Windows
    
    # Tester si la caméra s'ouvre
    if cap.isOpened():
        print(f"[OK] Caméra trouvée à l'index {camera_index}")
        break
    else:
        print(f"[INFO] Essai caméra index {camera_index} échoué")
        cap.release()
else:
    print("[ERREUR] Aucune caméra trouvée!")
    exit()

# Attendre que la caméra soit prête
time.sleep(2)

# Charger le classificateur de visages
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0
print("[INFO] Appuyez sur 'q' pour quitter, 's' pour commencer")
print("[INFO] Attente du démarrage de la capture...")

collecting = False

while count < MAX_IMAGES:
    # Lire une frame
    ret, frame = cap.read()
    
    # Vérifier si la frame est valide
    if not ret or frame is None:
        print("[WARN] Frame invalide, nouvel essai...")
        time.sleep(0.1)
        continue
    
    # Convertir en niveaux de gris
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Afficher le nombre d'images capturées
    cv2.putText(frame, f"Images: {count}/{MAX_IMAGES}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    if collecting:
        cv2.putText(frame, "CAPTURE EN COURS", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "Appuyez sur 's' pour commencer", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        if collecting and count < MAX_IMAGES:
            # Extraire et sauvegarder le visage
            face_roi = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            
            filename = f"{person_path}/{count}.jpg"
            cv2.imwrite(filename, face_resized)
            count += 1
            
            print(f"[INFO] Image {count}/{MAX_IMAGES} sauvegardée")
            
            # Petit délai entre les captures
            time.sleep(0.1)

    # Afficher la frame
    cv2.imshow("Collecte des visages", frame)
    
    # Gérer les touches
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        collecting = True
        print("[INFO] Capture démarrée!")
    elif key == ord('q') or key == 27:  # 27 = ESC
        print("[INFO] Arrêt demandé par l'utilisateur")
        break

# Nettoyage
cap.release()
cv2.destroyAllWindows()
print(f"[OK] {count} images sauvegardées pour {PERSON_NAME} dans {person_path}")