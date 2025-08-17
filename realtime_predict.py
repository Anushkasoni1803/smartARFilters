import cv2
import numpy as np
import os
from PIL import Image

def convert_to_rgba_if_needed(image_path):
    """
    Convert a PNG filter image by setting near-white pixels to transparent.
    """
    if not image_path.lower().endswith(".png"):
        return
    img = Image.open(image_path).convert('RGBA')
    datas = img.getdata()
    new_data = []
    for item in datas:
        if item[0] > 245 and item[1] > 245 and item[2] > 245:
            new_data.append((255, 255, 255, 0))
        else:
            new_data.append(item)
    img.putdata(new_data)
    img.save(image_path)
    print(f"✅ Converted to transparent PNG: {image_path}")

def overlay_image(background, overlay, x, y):
    """
    Overlay 'overlay' image onto 'background' image at position (x, y) using alpha blending.
    Supports partial overlays.
    """
    h, w = overlay.shape[:2]
    x_end = min(x + w, background.shape[1])
    y_end = min(y + h, background.shape[0])
    x_start = max(x, 0)
    y_start = max(y, 0)
    
    overlay_x_start = max(0, -x)
    overlay_y_start = max(0, -y)
    overlay_x_end = overlay_x_start + (x_end - x_start)
    overlay_y_end = overlay_y_start + (y_end - y_start)
    
    if x_start >= x_end or y_start >= y_end:
        return background

    roi = background[y_start:y_end, x_start:x_end]
    overlay_part = overlay[overlay_y_start:overlay_y_end, overlay_x_start:overlay_x_end]

    if overlay_part.shape[2] < 4:
        background[y_start:y_end, x_start:x_end] = overlay_part
    else:
        overlay_rgb = overlay_part[:, :, :3]
        mask = overlay_part[:, :, 3][:, :, np.newaxis]
        roi[:] = roi * (1 - mask / 255.0) + overlay_rgb * (mask / 255.0)
    return background

def load_filters():
    """
    Loads filter images from the filters directory and returns a list of filter configurations.
    Each filter includes a name, mode, and loaded image.
    """
    filter_list = [
        {"name": "Glasses",     "file": "filters/glasses.png",    "mode": "glasses"},
        {"name": "Bunny Ears",  "file": "filters/bunnyears.png",   "mode": "bunnyears"},
        {"name": "Dog Face",    "file": "filters/dogface.png",     "mode": "dogface"},
        {"name": "Doddle Eye",  "file": "filters/doddleeye.png",     "mode": "doddleeye"},
        {"name": "Hearts",      "file": "filters/hearts.png",      "mode": "hearts"},
        {"name": "Mustache",    "file": "filters/mustache.png",    "mode": "mustache"},
        {"name": "Rainbow",     "file": "filters/rainbow.png",     "mode": "rainbow"}
    ]
    for f in filter_list:
        if os.path.exists(f["file"]):
            convert_to_rgba_if_needed(f["file"])
            img = cv2.imread(f["file"], cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"Error loading {f['file']}.")
            else:
                f["img"] = img
                print(f"Loaded filter: {f['name']}, shape: {img.shape}")
        else:
            print(f"File {f['file']} not found.")
            f["img"] = None
    filter_list = [f for f in filter_list if f.get("img") is not None]
    return filter_list

def tongue_visible(roi_color, threshold=0.1):
    """
    Determines if a tongue is visible in the given mouth region (color image).
    Converts the ROI to HSV and thresholds for red hues. If red pixel fraction exceeds 'threshold',
    returns True.
    """
    hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)
    red_pixels = cv2.countNonZero(mask)
    total_pixels = roi_color.shape[0] * roi_color.shape[1]
    red_ratio = red_pixels / total_pixels
    return red_ratio > threshold

def apply_filter(frame, face_box, active_filter):
    """
    Given a face bounding box and active filter configuration, compute the overlay position and scale.
    Returns the frame with the filter applied.
    """
    x, y, w, h = face_box
    mode = active_filter["mode"]
    filter_img = active_filter["img"]
    resized_overlay = None
    top_left = (0, 0)

    if mode in ["glasses", "doddleeye"]:
        left_eye = (int(x + 0.3 * w), int(y + 0.4 * h))
        right_eye = (int(x + 0.7 * w), int(y + 0.4 * h))
        eye_center = ((left_eye[0] + right_eye[0]) // 2,
                      (left_eye[1] + right_eye[1]) // 2)
        filter_width = int(w * 0.9)
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        top_left = (eye_center[0] - filter_width // 2, eye_center[1] - filter_height // 2)
    elif mode == "bunnyears":
        filter_width = int(w * 1.2)
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        face_center_x = x + w // 2
        top_left = (face_center_x - filter_width // 2, y - filter_height)
    elif mode == "dogface":
        filter_width = int(w * 1.2)        
        resized_overlay = cv2.resize(filter_img, (w, h), interpolation=cv2.INTER_AREA)
        top_left = (x, y)
    elif mode == "hearts":
        filter_width = int(w * 1)
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        top_left = (x + w//2 - filter_width//2, y - filter_height)
    elif mode == "mustache":
        # Mustache should cover the area just below the nose.
        filter_width = int(w * 0.5)
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        top_left = (x + w//2 - filter_width//2, y + int(0.65 * h))
    elif mode == "rainbow":
        # For rainbow, which is only shown when the mouth (or tongue) is open,
        # place the overlay so that its top aligns with the mouth center.
        filter_width = int(w * 0.6)
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        mouth_y = y + int(0.65 * h)
        top_left = (x + w//2 - filter_width//2, mouth_y)
    else:
        filter_width = w
        scale_val = filter_width / filter_img.shape[1]
        filter_height = int(filter_img.shape[0] * scale_val)
        resized_overlay = cv2.resize(filter_img, (filter_width, filter_height), interpolation=cv2.INTER_AREA)
        top_left = (x + w//2 - filter_width//2, y + h//2 - filter_height//2)
    
    print(f"[{active_filter['name']}] top_left: {top_left}, resized shape: {resized_overlay.shape}")
    return overlay_image(frame, resized_overlay, top_left[0], top_left[1])

def main():
    # Load face detector.
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("Error: Could not load Haar cascade.")
        return

    # Load mouth detector.
    mouth_cascade_path = cv2.data.haarcascades + "haarcascade_mcs_mouth.xml"
    mouth_cascade = cv2.CascadeClassifier(mouth_cascade_path)
    if mouth_cascade.empty():
        print("Warning: Could not load mouth cascade. Rainbow filter may not work correctly.")

    filters = load_filters()
    if not filters:
        print("No filters loaded. Check your filters folder.")
        return
    
    active_filter_index = 0
    active_filter = filters[active_filter_index]
    print("Active filter:", active_filter["name"])
    print("Press number keys 1-7 to switch filters, 'n' for next, 'p' for previous, 'q' to quit.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to read frame from webcam.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        if len(faces) > 0:
            faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
            face_box = faces[0]
            x, y, w, h = face_box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 1)
            
            # Check if mouth is open by detecting the mouth region.
            mouth_open = False
            if not mouth_cascade.empty():
                roi_mouth = gray[y + h//2: y + h, x: x+w]
                mouths = mouth_cascade.detectMultiScale(roi_mouth, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
                for (mx, my, mw, mh) in mouths:
                    if mh > int(0.05 * h):  # threshold: 15% of face height
                        mouth_open = True
                        break

            # Alternatively, you can add tongue detection using tongue_visible() if desired.
            # If mouth is open, and the current active filter is not 'rainbow', override to show rainbow.
            rainbow_filter = None
            for f in filters:
                if f["mode"] == "rainbow":
                    rainbow_filter = f
                    break
            if rainbow_filter is not None:
                if mouth_open:
                    used_filter = rainbow_filter
                else:
                    # If mouth is not open and the active filter is rainbow, override with transparent overlay.
                    if active_filter["mode"] == "rainbow":
                        transparent_overlay = np.zeros_like(rainbow_filter["img"])
                        used_filter = {"name": "Rainbow", "mode": "rainbow", "img": transparent_overlay}
                    else:
                        used_filter = active_filter
            else:
                used_filter = active_filter

            frame = apply_filter(frame, face_box, used_filter)
        
        cv2.putText(frame, f"Filter: {active_filter['name']}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.imshow("Smart AR Filter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7')]:
            new_index = key - ord('1')
            if new_index < len(filters):
                active_filter_index = new_index
                active_filter = filters[active_filter_index]
                print("Switched filter to:", active_filter["name"])
        elif key == ord('n'):
            active_filter_index = (active_filter_index + 1) % len(filters)
            active_filter = filters[active_filter_index]
            print("Switched filter to:", active_filter["name"])
        elif key == ord('p'):
            active_filter_index = (active_filter_index - 1) % len(filters)
            active_filter = filters[active_filter_index]
            print("Switched filter to:", active_filter["name"])

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
