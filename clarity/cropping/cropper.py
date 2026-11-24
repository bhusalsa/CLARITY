import cv2
import numpy as np

def detect_card(image_path):
    # 1. Load the image
    img = cv2.imread(image_path)
    orig = img.copy()
    
    # 2. Pre-process: Grayscale, Blur, and Edge Detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 150)
    
    # 3. Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by size and keep the largest ones
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    card_contour = None
    for c in contours:
        # Approximate the contour perimeter
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        # A card will have 4 corner points
        #if len(approx) == 4:
        if True:
            card_contour = approx
            break

    if card_contour is not None:
        # Draw a bounding box around the detected card
        cv2.drawContours(img, [card_contour], -1, (0, 255, 0), 3)
        print("Card successfully detected!")
        
        # Display the result
        cv2.imshow("Detected Card", edged)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No card detected. Try a higher contrast background.")



def find_card(image_bytes):
    
    if hasattr(image_bytes, "read"):
        image_bytes = image_bytes.read()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not decode image from the provided byte stream.")

    # background smoothing
    median = cv2.medianBlur(img, 21)
    thresh = cv2.inRange(median, (70, 70, 70), (200, 200, 200))

    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    
    best_contour = None
    max_area = 5000

    for c in contours:
        area = cv2.contourArea(c)
        if area > max_area:
            x, y, w, h = cv2.boundingRect(c)
            if (h / w) >= 1.0:  
                max_area = area
                best_contour = (x, y, w, h)

    if best_contour is None:
        print("No card detected.")
        return None

    x, y, w, h = best_contour
    cropped = img[y : y + h, x : x + w]
    cropped = cv2.resize(cropped, (600, 825), interpolation=cv2.INTER_AREA)

    return cropped
    
    



#find_card("test_photos/image2.png")
#cv2.imshow("Detected Card", find_card("test_photos/image3.png"))
#cv2.waitKey(0)
#cv2.destroyAllWindows()