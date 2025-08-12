import glob
import json
import os
import shutil
import time
import torch
from datetime import datetime, timezone

from ultralytics import YOLO

from video_utils import (authenticate, get_folder_id, list_files_in_folder, download_file,get_filename_with_extension,
                         extract_frames, build_video_from_labeled_frames, list_videos_to_json,list_local_videos,get_latest_best_pt,download_metadata_if_needed,list_videos_to_json,load_processed_files,save_processed_files,upload_to_drive,
                         process_video_pipeline
                         )

# PROCESSED_FILES_PATH = "video_list.json"
INPUT_FOLDER_NAME = "Video License Plate"
OUTPUT_FOLDER_NAME = "Tagged Videos"
FRAMES_DIR = "frames"
LABELED_DIR = "Labled"
# YOLO_MODEL_PATH = "best.pt"
# VIDEO_DIR = "Video"  # נתיב לספריית הווידאו
#
# CHECK_INTERVAL = 300  # שניות (כל 5 דקות)



    
    
def main_loop(VIDEOS_DIR='Video'):
    service = authenticate()
    folder_id = get_folder_id(service, INPUT_FOLDER_NAME)
    list_videos_to_json(video_folder='Video', output_json='video_list.json')

    processed = load_processed_files()

    while True:
        try:
            print("🔍 Checking for new videos...")
            files = list_files_in_folder(service, folder_id)
            new_video_downloaded = False  # דגל אם ירד וידאו חדש

            for file in files:
                # file_name = file["name"]
                file_name = get_filename_with_extension(file)

                if file_name not in processed and file_name.endswith((".mp4", ".avi", ".mov")):
                    print(f"🎥 New video found: {file_name}")
                    download_file(service, file["id"], os.path.join(file_name))
                    processed.add(file_name)
                    save_processed_files(processed)
                    new_video_downloaded = True
                    last_downloaded = file_name  # שמור את שם הקובץ האחרון

            # last_downloaded = "TEST_BARAK.mp4"  # שמור את שם הקובץ האחרון
            # new_video_downloaded=True
            # 💡 עיבוד רק אם ירד וידאו חדש
                if new_video_downloaded:
                    output_video_path = "Results" # f"tagged_{last_downloaded.rsplit('.', 1)[0]}.avi"
                    model_path = "best.pt"
                    process_video_pipeline(os.path.join(VIDEOS_DIR, last_downloaded), model_path, output_video_path)
                    folder_path = "Results"  # שנה לנתיב שלך
                    list_Video_to_upload=list_local_videos(folder_path)
                    for folder, files in list_Video_to_upload.items():
                        for file in files:
                            full_path = os.path.join(folder, file)
                            if os.path.isfile(full_path):
                                print(f"📤 Uploading: {full_path}")
                                upload_to_drive(service, OUTPUT_FOLDER_NAME, full_path)
                            else:
                                print(f"⚠️ Skipping (not a file): {full_path}")

                    # ניקוי תיקיות
                    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
                    shutil.rmtree(os.path.join(LABELED_DIR, "run1"), ignore_errors=True)

                # השהיה לפני סריקה חוזרת (למשל כל דקה)
                time.sleep(60)

        except Exception as e:
            print(f"❌ Error: {e}")
            time.sleep(30)


if __name__ == "__main__":
    folder_name = "Video License Plate"
    local_best_path = "best.pt"
    service = authenticate()
    folder_id = get_folder_id(service, folder_name)
    best_file_metadata = get_latest_best_pt(service, folder_id)
    download_metadata_if_needed(service, best_file_metadata, local_best_path)
    # from googleapiclient.http import MediaFileUpload  # ייבוא חשוב להעלאה

    main_loop()
