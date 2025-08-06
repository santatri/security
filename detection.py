
from flask import Flask, render_template, request, Response, send_from_directory
import threading
import cv2
import pygame
import time
import os
from ultralytics import YOLO

app = Flask(__name__)

# Initialisation modèle YOLO et audio
model = YOLO('yolov8s.pt')
classes_cibles = ['person', 'cat', 'dog', 'bird', 'horse', 'sheep', 'cow']

pygame.mixer.init()
pygame.mixer.music.load("./musique.mp3")

# Création du dossier captures
os.makedirs("captures", exist_ok=True)

# Variables globales
alarme_activee = False
alarme_lock = threading.Lock()
etat_alarme = None
camera_active = False
last_frame = None  # variable globale pour stocker la dernière frame traitée
last_frame_lock = threading.Lock()  # verrou pour accès thread-safe


# Fonctions pour activer/désactiver l'alarme
def activer_alarme():
    global alarme_activee
    with alarme_lock:
        if not alarme_activee:
            pygame.mixer.music.play(-1)
            alarme_activee = True


def desactiver_alarme():
    global alarme_activee
    with alarme_lock:
        if alarme_activee:
            pygame.mixer.music.stop()
            alarme_activee = False


# Boucle de détection et mise à jour de la frame globale
def detection_loop():
    global etat_alarme, camera_active, last_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur caméra")
        return

    detection_counter = 0
    aucune_detection_counter = 0

    # Utilisation du GPU si disponible
    device = 0 if hasattr(model, 'device') and str(model.device) == 'cuda:0' else 'cpu'

    while camera_active:
        ret, frame = cap.read()
        if not ret:
            print("Erreur de lecture de la frame")
            break

        # Redimensionnement pour accélérer la détection
        frame_resized = cv2.resize(frame, (640, 480))
        results = model(frame_resized, device=device)[0]
        etres_vivants_detectes = False

        for box in results.boxes:
            score = box.conf[0].cpu().numpy()
            if score < 0.5:
                continue

            cls = int(box.cls[0])
            nom = model.names[cls]
            if nom in classes_cibles:
                etres_vivants_detectes = True
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame_resized, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"{nom} {score:.2f}", (xyxy[0], xyxy[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        heure = time.strftime("%H:%M:%S")
        cv2.putText(frame_resized, heure, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if etres_vivants_detectes:
            detection_counter += 1
            aucune_detection_counter = 0
            print(f"Détection détectée ({detection_counter})")

            # --- Gestion de la netteté et du top 10 ---
            def nettete(img):
                return cv2.Laplacian(img, cv2.CV_64F).var()

            timestamp = time.strftime("%Y%m%d-%H%M%S")
            chemin_capture = f"captures/detection_{timestamp}.jpg"
            cv2.imwrite(chemin_capture, frame_resized)

            # Calculer la netteté de toutes les images du dossier
            fichiers = [f for f in os.listdir("captures") if f.endswith(".jpg")]
            fichiers_paths = [os.path.join("captures", f) for f in fichiers]
            scores = []
            for f in fichiers_paths:
                img = cv2.imread(f)
                if img is not None:
                    score = nettete(img)
                    scores.append((score, f))
            # Trier par netteté décroissante
            scores.sort(reverse=True, key=lambda x: x[0])
            # Garder les 10 meilleurs, supprimer les autres
            for _, f in scores[10:]:
                try:
                    os.remove(f)
                except Exception:
                    pass
        else:
            detection_counter = 0
            aucune_detection_counter += 1
            print(f"Aucune détection ({aucune_detection_counter})")

        if detection_counter >= 3 and etat_alarme != 'ON':
            print("⚠️ Alarme activée !")
            activer_alarme()
            etat_alarme = 'ON'

        if aucune_detection_counter >= 3 and etat_alarme != 'OFF':
            print("✅ Alarme désactivée.")
            desactiver_alarme()
            etat_alarme = 'OFF'

        # Mise à jour de la frame globale (thread-safe)
        with last_frame_lock:
            last_frame = frame_resized.copy()

        time.sleep(0.2)  # boucle plus rapide

    cap.release()
    desactiver_alarme()
    with last_frame_lock:
        last_frame = None  # On supprime la frame quand on arrête


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/start_camera')
def start_camera():
    global camera_active
    if not camera_active:
        camera_active = True
        threading.Thread(target=detection_loop, daemon=True).start()
    return "Caméra activée"


@app.route('/stop_camera')
def stop_camera():
    global camera_active
    camera_active = False
    return "Caméra arrêtée"


@app.route('/stop_alarm')
def stop_alarm():
    desactiver_alarme()
    return "Alarme arrêtée"


@app.route('/captures')
def show_captures():
    fichiers = sorted(os.listdir("captures"), reverse=True)
    images = [f"/static_captures/{f}" for f in fichiers if f.endswith(".jpg")]
    return render_template('captures.html', images=images)


@app.route('/static_captures/<path:filename>')
def static_captures(filename):
    return send_from_directory('captures', filename)



def generate_camera():
    global last_frame
    while True:
        with last_frame_lock:
            frame = last_frame.copy() if last_frame is not None else None
        if frame is None:
            time.sleep(0.1)
            continue
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.1)


@app.route('/video_feed')
def video_feed():
    return Response(generate_camera(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/delete_image', methods=['POST'])
def delete_image():
    filename = request.form.get('filename')
    if filename:
        path = os.path.join('captures', filename)
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception as e:
            print(f"Erreur suppression fichier : {e}")
    return show_captures()

if __name__ == '__main__':
    app.run(debug=True)
