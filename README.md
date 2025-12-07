# Object Detector

A real-time object detection application built with PyQt6 and YOLOv8. This application uses your webcam to detect and identify objects in real-time, displaying bounding boxes, labels, and confidence scores.

## Features

- 🎥 **Real-time Detection**: Live object detection from webcam feed
- 🎯 **YOLOv8 Integration**: Powered by Ultralytics YOLOv8 model
- 📊 **Detection Panel**: Side panel showing all detected objects with confidence scores
- 🎨 **Modern UI**: Dark-themed interface with smooth visual feedback
- ⚡ **Performance**: Multi-threaded architecture for smooth video processing
- 📈 **FPS Display**: Real-time frames per second monitoring

## Requirements

- Python 3.8 or higher
- Webcam/camera device
- macOS, Linux, or Windows

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd object-detector
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

**On macOS/Linux:**
```bash
source venv/bin/activate
```

**On Windows:**
```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download YOLO model files

The application requires YOLO model files. The project includes:
- `yolov8m.pt` (medium model)
- `yolov8s.pt` (small model)

If these files are not present, YOLOv8 will automatically download them on first run. Alternatively, you can download them manually from the [Ultralytics repository](https://github.com/ultralytics/ultralytics).

## Usage

### Running the Application

```bash
python main.py
```

The application will:
1. Load the YOLOv8 model (default: `yolov8m.pt`)
2. Access your default webcam (camera index 0)
3. Display the live video feed with object detection overlays
4. Show detected objects in the side panel

### Application Interface

- **Main Video Area**: Displays the live camera feed with bounding boxes and labels
- **Side Panel**: Lists all currently detected objects with their confidence scores
- **FPS Counter**: Shows real-time frames per second in the top-left corner

### Changing the Model

To use a different YOLO model, modify the `DetectionWorker` initialization in `main.py`:

```python
self.detector = DetectionWorker("yolov8s.pt")  # Use small model
# or
self.detector = DetectionWorker("yolov8m.pt")  # Use medium model (default)
```

Available models:
- `yolov8n.pt` - Nano (fastest, least accurate)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium (default)
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (slowest, most accurate)

## Project Structure

```
object-detector/
├── main.py              # Main application file
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── yolov8m.pt          # YOLOv8 medium model (optional)
├── yolov8s.pt          # YOLOv8 small model (optional)
└── venv/               # Virtual environment (not included in repo)
```

## Dependencies

- **PyQt6** (6.6.0): GUI framework
- **ultralytics** (8.3.0): YOLOv8 model implementation
- **opencv-python** (4.8.1.78): Computer vision and video processing
- **numpy** (>=1.26.2): Numerical operations
- **torch** (>=2.4.1,<2.6.0): PyTorch deep learning framework
- **torchvision** (>=0.19.1): PyTorch vision utilities
- **Pillow**: Image processing (installed as dependency)

## Technical Details

### Architecture

- **Main Thread**: Handles UI updates and user interactions
- **VideoThread**: Captures frames from webcam and performs drawing operations
- **DetectionWorker**: Runs YOLO inference in a separate thread to avoid blocking

### Detection Configuration

- **Confidence Threshold**: 0.45 (45%)
- **Special Rule**: Cell phones require 0.70 (70%) confidence to be detected
- **Camera Settings**: 640x480 resolution, 60 FPS target

### Performance Notes

- Detection runs asynchronously to maintain smooth video playback
- FPS may vary based on your hardware and model size
- Larger models provide better accuracy but lower FPS

## Troubleshooting

### Camera Not Working

- Ensure your camera is not being used by another application
- On Linux, you may need to install `v4l-utils`:
  ```bash
  sudo apt-get install v4l-utils
  ```

### Font Issues

The application uses system fonts. If fonts fail to load (especially on non-macOS systems), it will fall back to default fonts automatically.

### Model Download Issues

If the model files don't download automatically:
1. Check your internet connection
2. Download manually from [Ultralytics releases](https://github.com/ultralytics/assets/releases)
3. Place the `.pt` file in the project root directory

### Performance Issues

- Use a smaller model (`yolov8s.pt` or `yolov8n.pt`) for better FPS
- Reduce camera resolution in `main.py` (lines 102-103)
- Close other applications to free up system resources

## License

This project is open source. Please ensure you comply with the licenses of all dependencies, especially:
- YOLOv8 models (check Ultralytics license)
- PyQt6 (GPL or commercial license available)
- Other dependencies (check respective licenses)

## Contributing

This is a personal project, but suggestions and improvements are welcome!

## Acknowledgments

- [Ultralytics](https://ultralytics.com/) for YOLOv8
- [PyQt](https://www.riverbankcomputing.com/software/pyqt/) for the GUI framework
- [OpenCV](https://opencv.org/) for computer vision capabilities

