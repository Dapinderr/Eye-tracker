# Eye Tracker - Attention Monitor

A real-time eye tracking application using MediaPipe and OpenCV to monitor attention and detect when the user looks away from the screen.

## Features

- **Real-time Eye Tracking**: Detects gaze direction (Left, Right, Center)
- **Look Away Detection**: Alerts user with a beep when looking away for more than 2 seconds
- **Calibration Mode**: Calibrate the center position for accurate tracking
- **Visual UI**: Real-time display of gaze direction, FPS, and look-away progress
- **Mute Toggle**: Option to mute/unmute the alert beep

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- MediaPipe (`mediapipe`)
- NumPy (`numpy`)

## Installation

```
bash
pip install opencv-python mediapipe numpy
```

## Usage

1. Connect a webcam
2. Run the application:
   
```
bash
   python main.py
   
```

### Controls

| Key | Action |
|-----|--------|
| S | Start tracking |
| P | Pause tracking |
| C | Start calibration |
| M | Toggle mute |
| ESC | Exit |

## How It Works

The application uses MediaPipe's Face Landmarker to detect facial landmarks, including eye corners and iris positions. It calculates the gaze ratio to determine:
- **Center**: Looking at the screen
- **Left/Right**: Looking away from the screen

When the user looks away for more than 2 seconds (configurable), a beep sound is played to alert them.

## License

MIT License
