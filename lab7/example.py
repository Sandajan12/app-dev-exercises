# --- IMPORT LIBRARIES ---
import pandas as pd
import numpy as np
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import ipywidgets as widgets
from IPython.display import display, clear_output

# ==========================================
# SECTION A: MACHINE LEARNING MODEL
# ==========================================

# 1. Load the dataset
# We use index_col=0 because the CSV has an index column at the start
try:
    df = pd.read_csv('1k_data_emoji_tweets_senti_posneg.csv')
    # If the first column reads as Unnamed due to formatting, we drop it or rename columns
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
except FileNotFoundError:
    print("Error: '1k_data_emoji_tweets_senti_posneg.csv' not found. Please upload the file.")

# 2. Preprocessing function
def clean_text(text):
    # Basic cleaning: remove punctuation, keep emojis as they are UTF-8 characters
    # This removes standard ASCII punctuation
    nopunc = [char for char in text if char not in string.punctuation]
    return ''.join(nopunc)

# 3. Build the Model Pipeline
# We use CountVectorizer to turn text/emojis into numbers, and MultinomialNB for classification
# This is a standard approach for "Lab Exercise 7" style assignments
model = make_pipeline(CountVectorizer(), MultinomialNB())

# 4. Train the Model
# 'post' contains the text, 'sentiment' contains 0 (Neg) or 1 (Pos)
# We fill NaN values just in case to prevent errors
X = df['post'].fillna('')
y = df['sentiment']

# Split data (Optional for the final app, but good practice to check accuracy)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the model
model.fit(X_train, y_train)

# Calculate accuracy (to verify Section A works)
score = model.score(X_test, y_test)
print(f"Model Trained Successfully! Accuracy: {score*100:.2f}%")
print("-" * 50)

# ==========================================
# SECTION B: REAL-TIME TWEET SENTIMENT ANALYZER
# ==========================================

# 1. Define the Logic
def predict_sentiment(text):
    if not text:
        return ""
    
    # Predict
    prediction = model.predict([text])[0]
    
    # Convert 0/1 to Text
    if prediction == 1:
        return "POSITIVE"
    else:
        return "NEGATIVE"

# 2. Create the GUI Widgets (Matching 'Running the program.pdf')

# Header
# REPLACE 'Your Name' with your actual name as per instructions
header = widgets.HTML("<h2>Sentiment Analysis - [Your Name]</h2>")

# Input Label
input_label = widgets.Label(value="Enter Text:")

# Text Input Area
text_input = widgets.Textarea(
    value='',
    placeholder='Type your tweet here...',
    description='',
    disabled=False,
    layout=widgets.Layout(width='50%', height='80px')
)

# Buttons
btn_analyze = widgets.Button(
    description='Say your Sentiments!',
    button_style='primary', # Blue-ish color
    layout=widgets.Layout(width='auto')
)

btn_exit = widgets.Button(
    description='Exit',
    button_style='danger', # Red color
    layout=widgets.Layout(width='auto')
)

# Output Area (To display results)
output_area = widgets.Output()

# 3. Define Button Actions

def on_analyze_click(b):
    user_text = text_input.value
    
    if user_text:
        result = predict_sentiment(user_text)
        
        with output_area:
            clear_output() # Clear previous result
            print(f'Your input is "{user_text}"')
            print("\n") # Spacing
            # Using bold logic similar to the PDF screenshot
            print(f'YOUR INPUT IS OF "{result}" SENTIMENT')
            print("\nOK")

def on_exit_click(b):
    with output_area:
        clear_output()
        print("X")
        # In a real app this might close the window, in Jupyter we just clear or print exit
        print("Program Exited.")
        # Optional: Hide the widgets
        # container.layout.display = 'none'

# Link buttons to functions
btn_analyze.on_click(on_analyze_click)
btn_exit.on_click(on_exit_click)

# 4. Layout and Display
# Using VBox to stack them vertically like the screenshot
ui = widgets.VBox([
    header, 
    input_label, 
    text_input, 
    widgets.HBox([btn_analyze, btn_exit]), # Put buttons next to each other
    output_area
])

# Display the final UI
display(ui)