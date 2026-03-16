# emotion-detection
This project is a Real-Time AI Emotion Analytics Dashboard. It uses your webcam to look at your face and determine what emotion you are feeling in real-time.

Here's a breakdown of what it does:

Live Video Feed: It uses OpenCV (a computer vision library) to capture the video from your webcam and show it on the dashboard.
Emotion Analysis: It sends the video frames to DeepFace (an AI model) which analyzes your face and predicts your current emotion, like happy, angry, sad, neutral, etc.
Visualizations: The dashboard, built with Streamlit, draws a colored box around your face in the video feed, shows a bar chart of all the emotion confidence levels, and keeps a rolling log of your past emotions in a table.
It's essentially a web app that acts as an "AI mirror" to read and track your expressions!
