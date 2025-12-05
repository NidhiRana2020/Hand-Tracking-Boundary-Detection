🐱‍🏍Hand Tracking Boundary Detection – Real-Time Danger Warning (OpenCV)

This project is a prototype (POC) that tracks a user’s hand in real time using classical computer vision techniques (no MediaPipe / no OpenPose).
When the hand approaches or touches a virtual boundary on the screen, the system changes state from:

✅ SAFE → ⚠️ WARNING → 🔥 DANGER

In the DANGER state, the system flashes a bold "DANGER DANGER" alert on the screen.

📌 Features
🖐 Real-Time Hand Tracking

Uses skin-color segmentation (HSV)

Uses motion detection (MOG2 background subtractor)

Combined approach gives robust hand detection without pose estimation APIs.

🎯 Virtual Boundary Detection

A rectangle is drawn on the video feed.

Distance between the hand contour and the boundary is continuously calculated.

⚡ State Classification
State	Description
SAFE	Hand far away from boundary
WARNING	Hand approaching boundary
DANGER	Hand extremely close or touching
👁️ Visual Overlays

Live video feed

Contours + convex hull outline

Distance display

FPS counter

Flashing DANGER DANGER text

🎮 Controls
Key	Action
q	Quit
r	Reset background model
🛠️ Tech Stack

Python 3.8+

OpenCV

NumPy

Not allowed technologies (and not used):
❌ MediaPipe
❌ OpenPose
❌ Cloud AI APIs

📦 Installation
1️⃣ Clone the repository
git clone https://github.com/yourusername/hand-tracking-boundary-alert.git
cd hand-tracking-boundary-alert

2️⃣ Install dependencies
pip install opencv-python numpy

▶️ Run the Program
python hand_boundary_poc.py


If you run inside VS Code, you can simply click the Run ▶️ button on the top-right of the editor.

When the webcam window opens, move your hand toward the virtual boundary rectangle.

📁 Project Structure
📂 hand-tracking-boundary-alert
│── hand_boundary_poc.py      # Main project script
│── README.md                 # Documentation
│── .gitignore                # (Optional) Python ignore file

🤖 How It Works (Short Explanation)

Capture frame from webcam

Generate two masks:

Skin mask (HSV)

Motion mask (Background Subtraction)

Combine both masks → isolate moving skin region (hand)

Find largest contour → assume it's the hand

Compute shortest distance between hand contour and the boundary box

Convert distance into 3 states: SAFE / WARNING / DANGER

Overlay state + danger alert on video feed

📏 Adjustable Parameters

Inside hand_boundary_poc.py, you can modify:

Virtual boundary position
RECT = (x1, y1, x2, y2)

Sensitivity thresholds
WARNING_REL = 0.12
DANGER_REL = 0.04


Increase or decrease depending on your camera distance.

⭐ Demo (Optional Section)

You can add images/GIFs later if you record a demo.

[Add your demo GIF here]

🔮 Future Improvements (Optional)

Auto skin-color calibration

Fingertip-only tracking

Circular or custom-shaped virtual boundaries

Small ML model for better hand segmentation

Multi-hand support

📜 License

This project is open-source and free to use for learning or research.

🙌 Acknowledgements

This POC was developed for a real-time hand interaction detection system using classical computer vision techniques, meeting the requirement of no pose-detection libraries.
