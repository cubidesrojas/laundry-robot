# Live-testing with your iPhone

Do this after `train_model.py` has been run once and `models/trained_model.pt` exists.

1. On iPhone: install the app **"IP Camera Lite"**, open it, start streaming.
   It will show a URL like `http://192.168.1.23:8080/video`.
2. Make sure the phone and the PC are on the **same WiFi**.
3. Install the extra packages needed:
   ```
   pip install opencv-python pillow
   ```
4. Run:
   ```
   python live_test.py --url http://192.168.1.23:8080/video
   ```
5. A window opens showing the camera, with text like `bedroom (92%)` or `laundry_room (87%)`.
6. Press `q` to quit.
