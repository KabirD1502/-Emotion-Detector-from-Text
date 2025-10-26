Emotion Detector from Text

# About the Project
Emotion Detector from Text is a Python-based command-line project that can understand emotions from the sentences you type.
It checks your text and detects whether you’re feeling happy, sad, angry, scared, or in love, and shows a matching emoji with a confidence score.
This project helps beginners understand how Natural Language Processing (NLP) works using simple Python concepts like text analysis, dictionaries, and keyword matching.

## Project Goal

The main goal of this project is to help interns learn how to:
- Analyze text using Python
- Work with dictionaries and word mappings
- Use basic NLP ideas like tokenization and stopword removal
- Create user-friendly command-line programs

## Features

- Detects emotion from user input (like happiness, sadness, anger, fear, or love)
- Shows a matching emoji for each emotion
- Gives a confidence score for the detected emotion
- Supports continuous input until you type exit
- Optionally uses NLTK for better word processing
- Clean and easy-to-use command-line interface

## Tools and Technologies

Language: Python 3
Editor: VS Code 
Libraries Used:
    emoji → for displaying emojis
    nltk → for text preprocessing
    collections → for word counting and analysis

## How to Run the Project

1. Clone or download the project folder

2. Create a virtual environment
python -m venv venv
venv\Scripts\activate      # for Windows  
source venv/bin/activate   # for macOS/Linux

3. Install the required libraries
    pip install nltk emoji

4. Download NLTK data (only the first time)
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

5. Run the program
python emotion_detector.py