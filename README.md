# Smart Interactive Whiteboard
Whiteboards are simple and widely used. However, they do not have the ability to interact with computers as information written on them remains static. Within this project we aimed to make a standard whiteboard interactive, using only a projector, a camera and computer vision. The projector projects an application onto the whiteboard and the camera tracks a users pointer allowing interaction to occur on the whiteboard.

## Features
- **Calibration:** pick the 4 board corners, a homography (DLT + Hartley normalisation + SVD) maps camera pixels to board coordinates.
- **Index-finger tracking:** MediaPipe Hands (landmark 8) (`hand_tracking.py`).
- **Colour / laser tracking:** color based detection of a bright marker or laser pointer (`detection.py`).
- **Interface:** menu includes Draw, Settings, Objects, and Quit (`interaction.py`).
- **Accuracy test:** Settings > Accuracy reports mean, RMS, and max error.

## Requirements
- Python 3.9+
- Webcam or phone camera (using droidcam) and a projector
- `opencv-python`, `numpy`, `mediapipe==0.10.21`

```bash
pip install opencv-python numpy mediapipe==0.10.21
```

## Usage
```bash
python main.py
```
1. Click c to open calibration window and click the 4 board corners.
2. Choose a tracking mode (finger or colour marker) by clicking d then m.
3. Use the menu to draw or move objects.

## Limitations
- Colour tracking is sensitive to lighting and background colours.
- Calibration must be redone if the camera or board moves.

## Group 
- BENTELIDJAN Souheil
- DJEFFAL Khaled Faiz
- HADJ AMEUR Ahmed
- KAMELI Moncef
- MIRI Mohamad Weeam