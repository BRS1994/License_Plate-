
import io
import glob
import json
from datetime import datetime, timezone
import torch
import cv2
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload
from natsort import natsorted

import os
import pickle
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from ultralytics import YOLO
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import os
import onnxruntime as ort
import numpy as np

# session = ort.InferenceSession("best.onnx")

SCOPES = ['https://www.googleapis.com/auth/drive']
# from Agent import PROCESSED_FILES_PATH, FRAMES_DIR, YOLO_MODEL_PATH

# ✅ הרשות מלאה ל־Google Drive:
SCOPES = ['https://www.googleapis.com/auth/drive']
PROCESSED_FILES_PATH = "video_list.json"
INPUT_FOLDER_NAME = "Video License Plate"
OUTPUT_FOLDER_NAME = "Tagged Videos"
FRAMES_DIR = "frames"
LABELED_DIR = "Labled"
YOLO_MODEL_PATH = "best.pt"
VIDEO_DIR = "Video"  # נתיב לספריית הווידאו

CHECK_INTERVAL = 300  # שניות (כל 5 דקות)

# def authenticate():
#     creds = None
#     if os.path.exists('token.pickle'):
#         with open('token.pickle', 'rb') as token:
#             creds = pickle.load(token)
#     if not creds or not creds.valid:
#         flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
#         creds = flow.run_local_server(port=0)
#         with open('token.pickle', 'wb') as token:
#             pickle.dump(creds, token)
#     return build('drive', 'v3', credentials=creds)

def authenticate():
    creds = None
    # השתמש ב-token.json ולא token.pickle
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            # הכי חשוב: access_type='offline' + prompt='consent'
            creds = flow.run_local_server(port=0, access_type='offline', prompt='consent')

        # שמור את הטוקן לקובץ לשימוש עתידי
        with open('token.json', 'w') as token_file:
            token_file.write(creds.to_json())

    return build('drive', 'v3', credentials=creds)

# מצא את התיקייה לפי שם
def get_folder_id(service, folder_name):
    results = service.files().list(
        q="mimeType='application/vnd.google-apps.folder' and trashed = false",
        spaces='drive',
        fields="files(id, name)").execute()

    folders = results.get('files', [])
    # print("Folders found:")
    # for folder in folders:
    #     print(f"'{folder['name']}'")  # עם גרשיים לבדוק רווחים

    for folder in folders:
        if folder['name'].strip().lower() == folder_name.strip().lower():
            print(folder['id'])
            return folder['id']
    raise Exception("Folder not found.")


# מצא את הקבצים בתוך התיקייה
# def list_files_in_folder(service, folder_id):
#     query = f"'{folder_id}' in parents"
#     results = service.files().list(q=query, fields="files(id, name)").execute()
#     return results.get('files', [])
def list_files_in_folder(service, folder_id):
    results = service.files().list(
        q=f"'{folder_id}' in parents and trashed = false",
        fields="files(id, name, mimeType, modifiedTime)"
    ).execute()
    return results.get('files', [])


def get_filename_with_extension(file):
    name = file["name"]
    mime = file.get("mimeType", "")

    if "." not in name:
        # הוסף סיומת לפי mimeType
        if mime == "video/mp4":
            return name + ".mp4"
        elif mime == "video/x-msvideo":
            return name + ".avi"
        elif mime == "video/quicktime":
            return name + ".mov"
        # תוסיף עוד אם יש סוגים נוספים
    return name



# הורד קובץ לפי ID
VIDEO_DIR = "Video"  # נתיב לספריית הווידאו
def download_file(service, file_id, file_name):
    # ודא שהספרייה קיימת
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # נתיב לקובץ המלא
    full_path = os.path.join(VIDEO_DIR, file_name)

    request = service.files().get_media(fileId=file_id)
    with io.FileIO(full_path, 'wb') as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

    print(f"✅ Downloaded to: {full_path}")
def extract_frames(video_path, output_folder, step=5):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            frame_path = os.path.join(output_folder, f"frame_{saved_idx:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()

def create_video_from_frames(frames_folder, output_path, fps=15):
    frame_files = sorted(glob.glob(f"{frames_folder}/*.jpg"))
    if not frame_files:
        return

    first_frame = cv2.imread(frame_files[0])
    height, width, _ = first_frame.shape

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    for f in frame_files:
        frame = cv2.imread(f)
        out.write(frame)
    out.release()


def build_video_from_labeled_frames(labled_dir="Labled", output_path="final_labeled_video.avi", fps=30):
        """
        יוצר וידאו מכל התמונות המתוייגות שבתיקיות runXXXX בתוך תיקייה אחת
        :param labled_dir: שם התיקייה שמכילה את תיקיות ה-run
        :param output_path: שם קובץ הווידאו שיישמר
        :param fps: מספר פריימים לשנייה
        """
        image_paths = []

        # איסוף כל קבצי התמונה מכל תיקיות runXXXX (לפי סדר טבעי)
        for run_folder in natsorted(os.listdir(labled_dir)):
            run_path = os.path.join(labled_dir, run_folder)
            if os.path.isdir(run_path):
                # איסוף תמונות עם סיומת jpg
                images = natsorted(glob.glob(os.path.join(run_path, "*.jpg")))
                image_paths.extend(images)

        if not image_paths:
            raise Exception("לא נמצאו תמונות בתיקיות Labled.")

        # קריאה של גודל פריים ראשון
        first_frame = cv2.imread(image_paths[0])
        height, width = first_frame.shape[:2]

        # יצירת writer של וידאו
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # כתיבת כל התמונות לוידאו
        for img_path in image_paths:
            frame = cv2.imread(img_path)
            if frame is not None:
                video_writer.write(frame)

        video_writer.release()
        print(f"✔️ הווידאו נשמר בהצלחה כ: {output_path}")

def list_local_videos(folder_path, video_extensions=None, output_json="video_list.json"):
    if video_extensions is None:
        video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".flv")

    video_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(video_extensions) and os.path.isfile(os.path.join(folder_path, f))
    ]

    # כתיבה לקובץ JSON
    output = {"Results": video_files}
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print(f"✅ Found {len(video_files)} videos. Saved to {output_json}.")
    return output

def get_latest_best_pt(service, folder_id):
    query = f"'{folder_id}' in parents and name='best.pt'"
    results = service.files().list(q=query, fields="files(id, name, modifiedTime)").execute()
    files = results.get('files', [])
    if not files:
        raise Exception("❌ best.pt not found in Drive folder.")
    return files[0]  # מחזיר את הקובץ היחיד/העדכני ביותר


def download_metadata_if_needed(service, file_metadata, local_path):
    # מתי הקובץ בדרייב עודכן לאחרונה (offset-aware)
    modified_drive = datetime.fromisoformat(file_metadata['modifiedTime'].replace('Z', '+00:00'))

    # מתי הקובץ המקומי עודכן לאחרונה (offset-naive)
    if os.path.exists(local_path):
        modified_local = datetime.fromtimestamp(os.path.getmtime(local_path))

        # הפוך גם אותו ל־offset-aware
        modified_local = modified_local.replace(tzinfo=timezone.utc)

        if modified_local >= modified_drive:
            print("✅ Local best.pt is up to date.")
            return

    print(f"⬇️ Downloading latest model: {file_metadata['name']}")
    download_file(service, file_metadata['id'], local_path)

def list_videos_to_json(video_folder='Video', output_json='video_list.json'):
    # סיומות קבצי וידאו
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

    # ודא שהתיקייה קיימת
    if not os.path.exists(video_folder):
        raise FileNotFoundError(f"❌ התיקייה '{video_folder}' לא קיימת.")

    # חפש קבצי וידאו בתיקייה
    videos = [f for f in os.listdir(video_folder) if f.lower().endswith(video_extensions)]

    # צור מבנה JSON
    video_data = {"videos": videos}

    # שמור לקובץ JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(video_data, f, ensure_ascii=False, indent=4)

    print(f"✅ נמצא {len(videos)} סרטונים. נשמר אל {output_json}")
    return video_data
def load_processed_files():
    if os.path.exists(PROCESSED_FILES_PATH):
        with open(PROCESSED_FILES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return set(data.get("videos", []))  # נחזיר כסט של שמות קבצי הווידאו
    return set()
def save_processed_files(processed):
    with open(PROCESSED_FILES_PATH, "w") as f:
        json.dump(list(processed), f)


def upload_to_drive(service, folder_name, local_file_path):
    if not os.path.isfile(local_file_path):
        print(f"⚠️ Skipping: {local_file_path} is not a file.")
        return

    try:
        folder_id = get_folder_id(service, folder_name)
        if not folder_id:
            raise ValueError(f"❌ Could not find or create folder '{folder_name}' on Google Drive.")

        file_metadata = {
            'name': os.path.basename(local_file_path),
            'parents': [folder_id]
        }
        media = MediaFileUpload(local_file_path, resumable=True)
        file = service.files().create(
            body=file_metadata,
            media_body=media,
            fields='id'
        ).execute()
        print(f"⬆️ Uploaded to Drive: {local_file_path}")

    except Exception as e:
        print(f"❌ Upload failed for {local_file_path}: {e}")


# def process_video_pipeline(file_path, output_video_path):
#     video_name = os.path.splitext(os.path.basename(file_path))[0]  # מוציא את שם הקובץ בלי הסיומת
#     video_frames_dir = os.path.join(FRAMES_DIR, video_name)
#     labeled_output_dir = os.path.join(video_frames_dir, "labeled")
#
#     os.makedirs(video_frames_dir, exist_ok=True)
#     os.makedirs(labeled_output_dir, exist_ok=True)
#
#     # חילוץ פריימים
#     extract_frames(file_path, video_frames_dir, step=10)
#
#     # הפעלת המודל
#     model = YOLO(YOLO_MODEL_PATH)
#     frames = sorted(glob.glob(f"{video_frames_dir}/*.jpg"))
#
#     for frame_path in frames:
#         results = model(frame_path)
#         for r in results:
#             frame_name = os.path.basename(frame_path)
#             save_path = os.path.join(labeled_output_dir, frame_name)
#             r.save(filename=save_path)
#     output_filename = f"{video_name}_Labeled.avi"
#     output_video_path = os.path.join("Results", output_filename)
#     build_video_from_labeled_frames(video_frames_dir, output_video_path, fps=30)


def process_video_pipeline(file_path, model_path="best.pt", output_dir="Results"):
    video_name = os.path.splitext(os.path.basename(file_path))[0]
    output_filename = f"{video_name}_Labeled.avi"
    output_video_path = os.path.join(output_dir, output_filename)

    os.makedirs(output_dir, exist_ok=True)

    # טען וידאו ומודל
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise Exception(f"❌ לא ניתן לפתוח את הקובץ: {file_path}")
    model = YOLO(model_path)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    frame_idx = 0
    print("🟢 CUDA Available:", torch.cuda.is_available())

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % 5 == 0:  # לדלג על פריימים, אם צריך
            results = model(frame,imgsz=416)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

        frame_idx += 1

    cap.release()
    out.release()
    print(f"✅ הווידאו נשמר כ: {output_video_path}")