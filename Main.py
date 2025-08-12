from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import os, io, pickle
from natsort import natsorted
import cv2
import os
import glob

from ultralytics import YOLO

# הרשאות
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']

# פונקציית התחברות
def authenticate():
    creds = None
    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)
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
def list_files_in_folder(service, folder_id):
    query = f"'{folder_id}' in parents"
    results = service.files().list(q=query, fields="files(id, name)").execute()
    return results.get('files', [])

# הורד קובץ לפי ID
def download_file(service, file_id, file_name):
    request = service.files().get_media(fileId=file_id)
    fh = io.FileIO(file_name, 'wb')
    downloader = MediaIoBaseDownload(fh, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    print(f"Downloaded: {file_name}")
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
if __name__ == '__main__':
    Video_path="Video\\20250729_160138.mp4"
    Output_folder ="Frames"
    Video_path = os.path.join(os.path.dirname(__file__), Video_path)
    Output_folder_path = os.path.join(os.path.dirname(__file__), Output_folder)
    Res = os.path.join(os.path.dirname(__file__), "Results")
    Labled=os.path.join(os.path.dirname(__file__), "Labled")

    down_file=1
    extr_frames=1
    Yolo_Exe=1
    Build_Video=1
    if down_file:
        service = authenticate()
        folder_id = get_folder_id(service, folder_name)
        files = list_files_in_folder(service, folder_id)

        print("📂 Files in the directory:")
        for i, file in enumerate(files):
            print(f"{i+1}. {file['name']}")

        idx = int(input("Choose number file to download: ")) - 1
        file_id = files[idx]['id']
        file_name = files[idx]['name']
        download_file(service, file_id, file_name)

    if extr_frames:
        extract_frames(Video_path,Output_folder_path,5)

    if Yolo_Exe:
        model = YOLO("best.pt")
        frames = sorted(glob.glob("frames/*.jpg"))
        for frame_path in frames:
            results = model.predict(source=frame_path, save=True, project="Labled", name="run1")

    if Build_Video:
       build_video_from_labeled_frames()