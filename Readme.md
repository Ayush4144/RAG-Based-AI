## RAG AI Teaching Assistant

This project is a Retrieval-Augmented Generation (RAG) Teaching Assistant that helps you query your own video lectures or tutorials. It extracts transcripts from videos, creates embeddings, and uses them to answer questions with references to the right video and timestamp.

📖 How to Use on Your Own Data

## Step 1 - Collect your videos
Move all your video files to the videos folder

## Step 2 - Convert to mp3
Convert all the video files to mp3 by ruunning video_to_mp3

## Step 3 - Convert mp3 to json 
Convert all the mp3 files to json by ruunning mp3_to_json

## Step 4 - Convert the json files to Vectors
Use the file preprocess_json to convert the json files to a dataframe with Embeddings and save it as a joblib pickle

## Step 5 - Prompt generation and feeding to LLM
Read the joblib file and load it into the memory. Then create a relevant prompt as per the user query and feed it to the LLM


⚠️ Important Note

The quality of answers depends on the language model (LLM) you use.
The better the LLM, the more accurate and reliable your results will be.