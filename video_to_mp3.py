# Convert the video to mp3

import os
import subprocess

files = os.listdir("videos")
for file in files:
    toutorial_number = file.split(".")[0].split(" #")[1]
    file_name = file.split(" _ ")[0]
    print(toutorial_number, file_name)
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{toutorial_number}_{file_name}.mp3"]) 