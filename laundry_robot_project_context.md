# Laundry Robot Project - Complete Context

## Project Goal
Build an autonomous robot that picks up clothes from your bedroom, transports them to the laundry room, then returns with clean clothes. The robot learns to recognize rooms using machine learning and navigates using SLAM.

---

## Hardware Shopping List (Total: ~$140-188)

| Item | Price | Link |
|------|-------|------|
| 4WD Robot Chassis (XiaoR Geek) | $45-65 | amazon.com/dp/B07F759T89 |
| Raspberry Pi 4 Model B 2GB | $50-60 | amazon.com/Raspberry-Pi-Computer/dp/B0899VXM8F |
| Raspberry Pi Camera Module | $15-25 | amazon.com/Raspberry-Pi-Camera-Module/dp/B01ER2SKFS |
| HC-SR04 Ultrasonic Sensors (5-pack) | $10 | amazon.com/ELEGOO-HC-SR04-Ultrasonic/dp/B01COSN7O6 |
| Jumper Wires Kit (120pc) | $5-8 | amazon.com/120pcs-Multicolor-Jumper/dp/B01BAXKDN4 |
| Power Bank (10000mAh) | $15-20 | amazon.com/Portable-Charger-Battery/dp/B0BW4QHTS9 |

**Power Specs:** Raspberry Pi needs 5V @ 3A. Power bank provides this.

---

## Project Phases

### Phase 1: Machine Learning - Room Classification (Starting Now)
**Goal:** Train a model to recognize "bedroom" vs "laundry room"

**Data Collection:**
- Take 15-20 photos of bedroom from different angles/lighting
- Take 15-20 photos of laundry room from different angles/lighting
- OR extract frames from videos you already have

**Training Approach:**
- Use Transfer Learning with pre-trained MobileNet or ResNet
- Use Data Augmentation to multiply training data (rotation, brightness, flipping)
- Train on Google Colab (free, no GPU cost)
- Output: Trained model file (.h5 or .onnx)

**Tools:**
- Python 3.8+
- TensorFlow/Keras
- OpenCV
- Google Colab (colab.research.google.com)

### Phase 2: Navigation - Robot Movement (After Hardware Arrives)
**Goal:** Robot moves between rooms without crashing

**Approach:**
- Use SLAM (Simultaneous Localization and Mapping)
- Ultrasonic sensors + camera build a map
- ROS or open source SLAM libraries handle the heavy lifting
- Robot learns apartment layout naturally

### Phase 3: Integration (After Phase 1 & 2)
- Load trained model onto Raspberry Pi
- Integrate SLAM navigation
- Program logic: "If in bedroom with clothes → navigate to laundry room"

---

## Folder Structure

```
laundry_robot_data/
├── videos/
│   ├── bedroom_videos/
│   └── laundry_room_videos/
├── images/
│   ├── bedroom/
│   └── laundry_room/
├── augmented_images/
│   ├── bedroom/
│   └── laundry_room/
├── models/
│   └── trained_model.h5
└── code/
    ├── extract_frames.py
    ├── data_augmentation.py
    ├── train_model.py
    └── inference.py
```

---

## Key Concepts

**Transfer Learning:** Use a pre-trained model (trained on millions of images) and fine-tune it with YOUR room photos. Much faster and needs less data than training from scratch.

**Data Augmentation:** Take 20 photos, artificially create variations (rotate, flip, brightness changes) to get 200+ training images. Prevents overfitting.

**SLAM:** Robot uses sensors to build a map while figuring out where it is on that map. Enables autonomous navigation.

**Inference:** Running your trained model on new images (what the robot does in real time).

---

## Next Steps (Immediate)

1. ✅ Organize folder structure on your computer
2. ✅ Transfer laundry room videos to `videos/laundry_room_videos/` folder
3. ✅ Record bedroom videos if you don't have them
4. → Extract frames from videos using Python
5. → Create data augmentation pipeline
6. → Train model on Google Colab
7. → Test and iterate until accuracy is good

---

## Important Notes

- **Start with ML NOW** - You don't need hardware yet. Begin training while saving for parts.
- **Python Requirements:** Install TensorFlow, Keras, OpenCV, NumPy
- **Google Colab:** Free GPU for training. Upload your images, run training, download model.
- **No pre-built model required:** You build and train the model that works best for YOUR specific rooms.
- **Power Bank Specs:** 5V output, 10000mAh capacity runs Pi + sensors for several hours.
- **Raspberry Pi RAM:** 2GB is sufficient for SLAM + model inference. Don't overspend on higher specs.

---

## Quick Reference - What You'll Code

**Phase 1 (ML Training):**
- Frame extraction from video
- Data augmentation (rotation, brightness, flipping)
- Transfer learning with MobileNet/ResNet
- Model evaluation and testing

**Phase 2 (Navigation):**
- SLAM setup with ROS or alternative libraries
- Obstacle avoidance logic
- Path planning between rooms

**Phase 3 (Integration):**
- Load trained model on Pi
- Combine SLAM + ML recognition
- Program robot behavior logic

---

## Resources
- Google Colab: https://colab.research.google.com
- TensorFlow Docs: https://www.tensorflow.org
- ROS Navigation: https://wiki.ros.org/Navigation
- OpenCV Docs: https://docs.opencv.org
