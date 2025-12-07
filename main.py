import sys
import time
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                             QVBoxLayout, QHBoxLayout, QPushButton, QFrame, 
                             QGraphicsDropShadowEffect, QListWidget, QListWidgetItem,
                             QSizePolicy)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize
from PyQt6.QtGui import QImage, QPixmap, QColor, QFont, QIcon
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# Generate random colors for each class (Fixed seed for consistency)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)

class DetectionWorker(QThread):
    detections_ready = pyqtSignal(list)

    def __init__(self, model_path="yolov8m.pt"):
        super().__init__()
        print("Loading YOLO model...")
        self.model = YOLO(model_path)
        print("Model loaded.")
        self.current_frame = None
        self.is_running = True
        self.is_busy = False

    def process_frame(self, frame):
        if not self.is_busy:
            self.current_frame = frame.copy()
            self.start()  # Start the thread execution

    def run(self):
        self.is_busy = True
        if self.current_frame is not None:
            # YOLO Detection
            results = self.model(self.current_frame, verbose=False, conf=0.45)
            detections = []
            
            # Process results
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    class_name_eng = self.model.names[cls]
                    conf = float(box.conf[0])
                    
                    # Special Rule
                    if class_name_eng == 'cell phone' and conf < 0.70:
                        continue
                        
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    display_name = class_name_eng.title()
                    
                    # Get color
                    color = tuple(map(int, COLORS[cls]))
                    
                    detections.append({
                        'name': display_name, 
                        'conf': int(conf*100), 
                        'color': color,
                        'box': [x1, y1, x2, y2]
                    })
            
            self.detections_ready.emit(detections)
        self.is_busy = False

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    detections_list_signal = pyqtSignal(list)
    
    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.prev_time = 0
        self.last_detections = []
        
        # Initialize Detection Worker
        self.detector = DetectionWorker()
        self.detector.detections_ready.connect(self.update_detections)
        
        # Load fonts
        try:
            self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
            self.fps_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        except:
            self.font = ImageFont.load_default()
            self.fps_font = ImageFont.load_default()

    def update_detections(self, detections):
        self.last_detections = detections
        # Update Side Panel
        self.detections_list_signal.emit(detections)

    def run(self):
        # Capture from camera
        cap = cv2.VideoCapture(0)
        # Request high FPS from camera if supported
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while self._run_flag:
            ret, cv_img = cap.read()
            if ret:
                curr_time = time.time()
                fps = 1 / (curr_time - self.prev_time) if self.prev_time != 0 else 0
                self.prev_time = curr_time
                
                # Mirror
                cv_img = cv2.flip(cv_img, 1)
                
                # Send to detector if idle
                if not self.detector.isRunning() and not self.detector.is_busy:
                    self.detector.process_frame(cv_img)
                
                # Draw Phase (On main video thread)
                # Convert to PIL for drawing
                cv_img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(cv_img_rgb)
                draw = ImageDraw.Draw(pil_img)
                
                # Draw FPS
                fps_text = f"FPS: {int(fps)}"
                draw.text((12, 12), fps_text, font=self.fps_font, fill=(0, 0, 0))
                draw.text((10, 10), fps_text, font=self.fps_font, fill=(0, 255, 0))
                
                # Draw Last Known Detections
                for det in self.last_detections:
                    box = det['box']
                    name = det['name']
                    conf = det['conf']
                    color = det['color']
                    
                    x1, y1, x2, y2 = box
                    label = f"{name} {conf}%"
                    
                    # Draw Box
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                    
                    # Label Background
                    bbox = draw.textbbox((x1, y1), label, font=self.font)
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
                    draw.rectangle([x1, y1 - text_h - 10, x1 + text_w + 10, y1], fill=color)
                    draw.text((x1 + 5, y1 - text_h - 5), label, font=self.font, fill=(255, 255, 255))

                # Emit to UI
                result_array = np.array(pil_img)
                final_img = cv2.cvtColor(result_array, cv2.COLOR_RGB2BGR)
                self.change_pixmap_signal.emit(final_img)
                
        cap.release()
        
    def stop(self):
        self._run_flag = False
        self.wait()
        self.detector.terminate() # Ensure worker stops


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Detector")
        self.resize(1000, 700)
        
        # Styles
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0a0a0f;
            }
            QWidget {
                font-family: -apple-system, sans-serif;
                color: #ffffff;
            }
            QFrame#ControlPanel {
                background-color: #12121a;
                border-left: 1px solid rgba(255, 255, 255, 0.1);
            }
            QLabel#Title {
                font-size: 18px;
                font-weight: bold;
                color: #8b5cf6;
                padding: 10px;
            }
            QListWidget {
                background-color: transparent;
                border: none;
                outline: none;
            }
            QListWidget::item {
                background-color: rgba(255, 255, 255, 0.05);
                border-radius: 8px;
                padding: 10px;
                margin-bottom: 5px;
                color: white;
            }
            QLabel#VideoFrame {
                background-color: #000;
                border-radius: 12px;
                border: 1px solid rgba(255, 255, 255, 0.1);
            }
        """)

        # Main Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Video Area
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        
        self.video_label = QLabel()
        self.video_label.setObjectName("VideoFrame")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Prevent the label from forcing the window to grow
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        
        video_layout.addWidget(self.video_label)
        main_layout.addWidget(video_container, stretch=3)

        # Side Panel
        self.side_panel = QFrame()
        self.side_panel.setObjectName("ControlPanel")
        self.side_panel.setFixedWidth(280)
        
        side_layout = QVBoxLayout(self.side_panel)
        side_layout.setContentsMargins(20, 40, 20, 20)
        
        # Title
        title = QLabel("Detections")
        title.setObjectName("Title")
        side_layout.addWidget(title)
        
        # List
        self.detection_list = QListWidget()
        side_layout.addWidget(self.detection_list)
        
        main_layout.addWidget(self.side_panel)

        # Start Video Thread
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.detections_list_signal.connect(self.update_detections)
        self.thread.start()

    def update_image(self, cv_img):
        """Updates the video_label with a new opencv image"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.video_label.width(), self.video_label.height(), Qt.AspectRatioMode.KeepAspectRatio)
        self.video_label.setPixmap(QPixmap.fromImage(p))

    def update_detections(self, detections):
        """Updates the side panel list"""
        self.detection_list.clear()
        
        if not detections:
            item = QListWidgetItem("Waiting for objects...")
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.detection_list.addItem(item)
            return

        # Unique detections to avoid spam
        seen = set()
        for det in detections:
            name = det['name']
            conf = det['conf']
            color = det['color'] # RGB Tuple
            
            if name not in seen:
                # Create colored icon
                pixmap = QPixmap(15, 15)
                qt_color = QColor(*color)
                pixmap.fill(qt_color)
                
                item = QListWidgetItem(QIcon(pixmap), f"{name}  {conf}%")
                self.detection_list.addItem(item)
                seen.add(name)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
