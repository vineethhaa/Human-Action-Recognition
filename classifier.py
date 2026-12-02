import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from threading import Thread

# DeepSeek-inspired color palette
DEEPSEEK_BLUE = "#1a73e8"
DEEPSEEK_DARK = "#202124"
DEEPSEEK_LIGHT = "#f8f9fa"
DEEPSEEK_ACCENT = "#34a853"
DEEPSEEK_TEXT = "#5f6368"

# Class names mapping
CLASS_NAMES = {
    0: "walk", 1: "climb", 2: "sit", 3: "dive", 4: "pushup",
    5: "jump", 6: "turn", 7: "climb_stairs", 8: "somersault",
    9: "pullup", 10: "cartwheel", 11: "wave", 12: "stand",
    13: "clap", 14: "run", 15: "fall_floor", 16: "flic_flac",
    17: "situp", 18: "handstand"
}

# Constants
SEQUENCE_LENGTH = 20
IMAGE_HEIGHT, IMAGE_WIDTH = 96, 64
FRAME_SKIP = 2  # Analyze every 2nd frame for better performance

class ActionRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Human Action Recognition")
        self.root.geometry("650x550")
        self.root.resizable(False, False)
        self.root.configure(bg=DEEPSEEK_LIGHT)
        
        # Load model
        try:
            self.model = load_model('LRCN_Conv_LSTM_64_150_DEF.h5')
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
        
        # Configure styles
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.configure_styles()
        
        # Initialize UI
        self.create_widgets()
        
        # Video variables
        self.video_path = ""
        self.cap = None
        self.playing = False
        self.prediction = ""
        self.current_frame = None
        self.predictions = []
        self.prediction_thread = None

    def configure_styles(self):
        # Main colors
        self.style.configure('.', background=DEEPSEEK_LIGHT, foreground=DEEPSEEK_DARK)
        self.style.configure('TFrame', background=DEEPSEEK_LIGHT)
        self.style.configure('TLabel', background=DEEPSEEK_LIGHT, foreground=DEEPSEEK_DARK, 
                           font=('Segoe UI', 10))
        
        # Button styles
        self.style.configure('Primary.TButton', 
                           foreground='white', 
                           background=DEEPSEEK_BLUE,
                           font=('Segoe UI', 10, 'bold'),
                           borderwidth=0,
                           padding=8)
        self.style.map('Primary.TButton',
                      background=[('active', '#0d5bba'), ('pressed', '#0d5bba')])
        
        # Header style
        self.style.configure('Header.TLabel', 
                           font=('Segoe UI', 14, 'bold'), 
                           foreground=DEEPSEEK_BLUE,
                           background=DEEPSEEK_LIGHT)
        
        # Prediction display style
        self.style.configure('Prediction.TLabel',
                           font=('Segoe UI', 12, 'bold'),
                           foreground='white',
                           background=DEEPSEEK_ACCENT,
                           padding=10)

    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding=(20, 10))
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header = ttk.Label(main_frame, 
                         text="Human Action Recognition", 
                         style='Header.TLabel')
        header.pack(pady=(0, 15))
        
        # Video container
        video_container = ttk.Frame(main_frame, relief=tk.SOLID, borderwidth=1)
        video_container.pack(pady=5, fill=tk.BOTH, expand=True)
        
        # Video display
        self.video_frame = ttk.Label(video_container)
        self.video_frame.pack(pady=10, padx=10)
        
        # Button container
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=15)
        
        # Upload button
        self.upload_btn = ttk.Button(
            btn_frame, 
            text="Upload Video", 
            command=self.upload_video,
            style='Primary.TButton'
        )
        self.upload_btn.pack(side=tk.LEFT, padx=10)
        
        # Play/Predict button
        self.play_btn = ttk.Button(
            btn_frame, 
            text="Analyze Video", 
            command=self.toggle_play,
            state=tk.DISABLED,
            style='Primary.TButton'
        )
        self.play_btn.pack(side=tk.LEFT, padx=10)
        
        # Prediction display
        self.prediction_display = ttk.Label(
            main_frame, 
            text="Prediction will appear here",
            style='Prediction.TLabel',
            anchor=tk.CENTER,
            relief=tk.SOLID
        )
        self.prediction_display.pack(fill=tk.X, pady=(10, 5))
        
        # Status bar
        self.status_bar = ttk.Label(
            main_frame, 
            text="Ready to analyze videos" if self.model else "Error: Model not loaded",
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
            style='TLabel'
        )
        self.status_bar.pack(fill=tk.X, pady=(10, 0))

    def upload_video(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if file_path:
            self.video_path = file_path
            self.play_btn.config(state=tk.NORMAL if self.model else tk.DISABLED)
            self.status_bar.config(text=f"Loaded: {os.path.basename(file_path)}")
            self.show_video_preview()

    def show_video_preview(self):
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (580, 320))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.copyMakeBorder(frame, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=[200, 200, 200])
            
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            
            self.video_frame.imgtk = imgtk
            self.video_frame.configure(image=imgtk)
        cap.release()

    def toggle_play(self):
        if not self.playing:
            self.start_analysis()
            self.play_btn.config(text="Stop Analysis")
            self.playing = True
        else:
            self.stop_analysis()
            self.play_btn.config(text="Analyze Video")
            self.playing = False

    def start_analysis(self):
        if not self.video_path or not self.model:
            return
            
        self.prediction_thread = Thread(target=self.analyze_video)
        self.prediction_thread.daemon = True
        self.prediction_thread.start()

    def analyze_video(self):
        self.predictions = []
        self.cap = cv2.VideoCapture(self.video_path)
        frame_count = 0
        
        while self.playing:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                continue
                
            # Process frame for display
            display_frame = cv2.resize(frame, (580, 320))
            display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            display_frame = cv2.copyMakeBorder(display_frame, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=[200, 200, 200])
            
            # Make prediction
            processed_frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
            processed_frame = processed_frame / 255.0
            
            # For LSTM model, we need to maintain a sequence
            if len(self.predictions) >= SEQUENCE_LENGTH:
                self.predictions.pop(0)
            self.predictions.append(processed_frame)
            
            if len(self.predictions) == SEQUENCE_LENGTH:
                input_data = np.expand_dims(np.array(self.predictions), axis=0)
                predictions = self.model.predict(input_data)
                predicted_idx = np.argmax(predictions[0])
                confidence = predictions[0][predicted_idx] * 100
                prediction_text = f"Action: {CLASS_NAMES[predicted_idx]} ({confidence:.1f}%)"
                
                # Add prediction to frame
                cv2.putText(display_frame, prediction_text, (20, 40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.rectangle(display_frame, (10, 20), (400, 60), (0, 0, 0), -1)
                cv2.putText(display_frame, prediction_text, (20, 50), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                # Update UI
                self.prediction_display.config(text=prediction_text)

            img = Image.fromarray(display_frame)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_frame.imgtk = imgtk
            self.video_frame.configure(image=imgtk)
            cv2.waitKey(30)
        
        self.stop_analysis()

    def stop_analysis(self):
        self.playing = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.play_btn.config(text="Analyze Video")

if __name__ == "__main__":
    root = tk.Tk()
    app = ActionRecognizerApp(root)
    root.mainloop()